#!/usr/bin/env python3
"""
Часть 2: параллельная явная схема, первый вариант лекции 8.

Все слои хранятся на процессе 0. На каждом шаге по времени он рассылает процессам текущий слой через Scatterv —
каждому его узлы и по одному соседнему узлу слева и справа, — а новые значения собирает через Gatherv.
Запуск: mpiexec -n 4 python src/explicit_scatter.py [--N 800] [--M 300000] [--kernel loop] [--store full|frames]
"""

import numpy as np
from mpi4py import MPI

try:
    from heat import (
        KERNELS,
        Timer,
        aux_bounds,
        block_sizes,
        frame_indices,
        parser,
        print_summary,
        problem_from_args,
        save_frames,
        u_init,
        u_left,
        u_right,
    )
except ImportError:
    from .heat import (
        KERNELS,
        Timer,
        aux_bounds,
        block_sizes,
        frame_indices,
        parser,
        print_summary,
        problem_from_args,
        save_frames,
        u_init,
        u_left,
        u_right,
    )

__all__ = ["solve", "main"]


def solve(comm, problem, kernel="loop", store="full", frames=None):
    """Слои с номерами frames (только на процессе 0), время цикла и время обменов на этом процессе."""
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    N, M, t = problem.N, problem.M, problem.t
    step = KERNELS[kernel]
    h, tau, eps = problem.h, problem.tau, problem.eps
    frames = frame_indices(M, 0) if frames is None else frames

    if rank == 0:
        rcounts, displs = block_sizes(N + 1, numprocs)
        displs_from_0, rcounts_from_0 = aux_bounds(rcounts, displs, N + 1)
    else:
        rcounts = displs = rcounts_from_0 = displs_from_0 = None
    N_part = np.array(0, dtype=np.int32)
    N_part_aux = np.array(0, dtype=np.int32)
    comm.Scatter([rcounts, 1, MPI.INT], [N_part, 1, MPI.INT], root=0)
    comm.Scatter([rcounts_from_0, 1, MPI.INT], [N_part_aux, 1, MPI.INT], root=0)
    N_part, N_part_aux = int(N_part), int(N_part_aux)
    own = 0 if rank == 0 else 1  # где в u_part_aux начинаются свои узлы
    own_end = own + N_part

    u = layers = cur = nxt = None
    if rank == 0:
        u0 = u_init(problem.x)
        u0[0], u0[N] = u_left(t[0]), u_right(t[0])
        if store == "full":
            u = np.empty((M + 1, N + 1), dtype=np.float64)
            u[0] = u0
        else:
            layers = np.empty((len(frames), N + 1), dtype=np.float64)
            cur, nxt = u0, np.empty_like(u0)
    position = {m: k for k, m in enumerate(frames)}
    if rank == 0 and store == "frames" and 0 in position:
        layers[position[0]] = cur

    u_part_aux = np.empty(N_part_aux, dtype=np.float64)
    new_aux = np.empty(N_part_aux, dtype=np.float64)
    timer = Timer(MPI.Wtime)
    comm.Barrier()
    t0 = MPI.Wtime()
    for m in range(M):
        if rank == 0:
            send, recv = (u[m], u[m + 1]) if store == "full" else (cur, nxt)
        else:
            send = recv = None
        timer(
            comm.Scatterv,
            [send, rcounts_from_0, displs_from_0, MPI.DOUBLE],
            [u_part_aux, N_part_aux, MPI.DOUBLE],
            root=0,
        )
        step(u_part_aux, new_aux, h, tau, eps)
        if rank == 0:
            new_aux[0] = u_left(t[m + 1])
        if rank == numprocs - 1:
            new_aux[-1] = u_right(t[m + 1])
        timer(
            comm.Gatherv,
            [new_aux[own:own_end], N_part, MPI.DOUBLE],
            [recv, rcounts, displs, MPI.DOUBLE],
            root=0,
        )
        if rank == 0 and store == "frames":
            cur, nxt = nxt, cur
            if m + 1 in position:
                layers[position[m + 1]] = cur
    loop = MPI.Wtime() - t0
    if rank == 0 and store == "full":
        layers = u[frames]
    return layers, loop, timer.total


def main():
    args = parser("Явная схема: Scatterv/Gatherv на каждом шаге").parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    start = MPI.Wtime()
    problem = problem_from_args(args) if rank == 0 else None
    problem = comm.bcast(problem, root=0)
    frames = frame_indices(args.M, args.frames)
    layers, loop, comm_time = solve(comm, problem, args.kernel, args.store, frames)
    loop = comm.allreduce(loop, op=MPI.MAX)
    comm_time = comm.allreduce(comm_time, op=MPI.MAX)
    if rank == 0:
        total = MPI.Wtime() - start
        save_frames(args.output, problem, frames, layers)
        times = {"total": total, "loop": loop, "comm": comm_time}
        print_summary(args, "scatter", comm.Get_size(), times, layers[-1])


if __name__ == "__main__":
    main()
