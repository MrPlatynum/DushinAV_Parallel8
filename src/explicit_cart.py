#!/usr/bin/env python3
"""
Часть 3: параллельная явная схема, второй вариант лекции 8.

Одномерная топология Create_cart без замыкания. Каждый процесс хранит свои узлы и по одному узлу соседей и после
каждого шага обменивается с соседями только граничными значениями (Sendrecv). Решение собирается на процессе 0
одним Gatherv на каждый записываемый слой в конце счёта.
С ключом --overlap обмен неблокирующий (Isend/Irecv) и идёт одновременно со счётом внутренних узлов.
Запуск: mpiexec -n 4 python src/explicit_cart.py [--N 800] [--M 300000] [--kernel loop] [--store full|frames]
        [--overlap]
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


def _exchange(comm_cart, new, left, right, timer):
    # Последний свой узел — правому соседу, в левый вспомогательный узел — от левого; затем наоборот.
    # У крайних процессов отсутствующий сосед — MPI.PROC_NULL, и соответствующая половина обмена пустая.
    timer(
        comm_cart.Sendrecv,
        [new[-2:-1], 1, MPI.DOUBLE],
        dest=right,
        sendtag=0,
        recvbuf=[new[0:1], 1, MPI.DOUBLE],
        source=left,
        recvtag=0,
    )
    timer(
        comm_cart.Sendrecv,
        [new[1:2], 1, MPI.DOUBLE],
        dest=left,
        sendtag=1,
        recvbuf=[new[-1:], 1, MPI.DOUBLE],
        source=right,
        recvtag=1,
    )


def _step_overlap(comm_cart, step, cur, new, left, right, timer, h, tau, eps):
    """Сначала крайние свои узлы, затем неблокирующий обмен ими и, пока он идёт, — внутренние узлы."""
    step(cur[:3], new[:3], h, tau, eps)
    step(cur[-3:], new[-3:], h, tau, eps)
    requests = [
        comm_cart.Isend([new[-2:-1], 1, MPI.DOUBLE], dest=right, tag=0),
        comm_cart.Irecv([new[0:1], 1, MPI.DOUBLE], source=left, tag=0),
        comm_cart.Isend([new[1:2], 1, MPI.DOUBLE], dest=left, tag=1),
        comm_cart.Irecv([new[-1:], 1, MPI.DOUBLE], source=right, tag=1),
    ]
    step(cur[1:-1], new[1:-1], h, tau, eps)
    timer(MPI.Request.Waitall, requests)


def solve(comm, problem, kernel="loop", store="full", frames=None, overlap=False):
    """Слои с номерами frames (только на процессе 0 топологии), время цикла и время обменов на этом процессе."""
    numprocs = comm.Get_size()
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank = comm_cart.Get_rank()
    left, right = comm_cart.Shift(direction=0, disp=1)
    N, M, t = problem.N, problem.M, problem.t
    step = KERNELS[kernel]
    h, tau, eps = problem.h, problem.tau, problem.eps
    frames = frame_indices(M, 0) if frames is None else frames

    rcounts, displs = block_sizes(N + 1, numprocs)
    displs_aux, rcounts_aux = aux_bounds(rcounts, displs, N + 1)
    N_part, N_part_aux = int(rcounts[rank]), int(rcounts_aux[rank])
    lo = int(displs_aux[rank])
    own = 0 if rank == 0 else 1
    own_end = own + N_part
    if overlap and N_part_aux < 4:
        raise ValueError("для --overlap нужно не меньше двух своих узлов на процесс")

    hi = lo + N_part_aux
    u0 = u_init(problem.x)[lo:hi]
    if rank == 0:
        u0[0] = u_left(t[0])
    if rank == numprocs - 1:
        u0[-1] = u_right(t[0])
    position = {m: k for k, m in enumerate(frames)}
    if store == "full":
        u_part_aux = np.empty((M + 1, N_part_aux), dtype=np.float64)
        u_part_aux[0] = u0
    else:
        kept = np.empty((len(frames), N_part_aux), dtype=np.float64)
        cur, new = u0, np.empty_like(u0)
        if 0 in position:
            kept[position[0]] = cur

    timer = Timer(MPI.Wtime)
    comm_cart.Barrier()
    t0 = MPI.Wtime()
    for m in range(M):
        if store == "full":
            cur, new = u_part_aux[m], u_part_aux[m + 1]
        if rank == 0:
            new[0] = u_left(t[m + 1])
        if rank == numprocs - 1:
            new[-1] = u_right(t[m + 1])
        if overlap:
            _step_overlap(comm_cart, step, cur, new, left, right, timer, h, tau, eps)
        else:
            step(cur, new, h, tau, eps)
            _exchange(comm_cart, new, left, right, timer)
        if store == "frames":
            cur, new = new, cur
            if m + 1 in position:
                kept[position[m + 1]] = cur
    loop = MPI.Wtime() - t0

    rows = u_part_aux[frames] if store == "full" else kept
    layers = np.empty((len(frames), N + 1), dtype=np.float64) if rank == 0 else None
    for k in range(len(frames)):
        # Не через timer: comm — только обмены внутри цикла по времени, как в explicit_scatter.
        comm_cart.Gatherv(
            [np.ascontiguousarray(rows[k, own:own_end]), N_part, MPI.DOUBLE],
            [None if layers is None else layers[k], rcounts, displs, MPI.DOUBLE],
            root=0,
        )
    is_root = rank == 0
    comm_cart.Free()
    return (layers if is_root else None), loop, timer.total


def main():
    p = parser("Явная схема: топология Create_cart и обмен граничными значениями")
    p.add_argument(
        "--overlap",
        action="store_true",
        help="неблокирующий обмен одновременно со счётом внутренних узлов",
    )
    args = p.parse_args()
    comm = MPI.COMM_WORLD
    start = MPI.Wtime()
    problem = problem_from_args(args) if comm.Get_rank() == 0 else None
    problem = comm.bcast(problem, root=0)
    frames = frame_indices(args.M, args.frames)
    layers, loop, comm_time = solve(
        comm, problem, args.kernel, args.store, frames, args.overlap
    )
    loop = comm.allreduce(loop, op=MPI.MAX)
    comm_time = comm.allreduce(comm_time, op=MPI.MAX)
    if layers is not None:
        total = MPI.Wtime() - start
        save_frames(args.output, problem, frames, layers)
        times = {"total": total, "loop": loop, "comm": comm_time}
        version = "cart_overlap" if args.overlap else "cart"
        print_summary(args, version, comm.Get_size(), times, layers[-1])


if __name__ == "__main__":
    main()
