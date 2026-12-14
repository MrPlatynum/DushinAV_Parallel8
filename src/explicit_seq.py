#!/usr/bin/env python3
"""
Часть 1: последовательная явная схема для задачи (8.1) (пример 8.1 лекции).
Запуск: python src/explicit_seq.py [--N 800] [--M 300000] [--kernel lecture|loop|numpy] [--store full|frames]
"""

import time

import numpy as np

try:
    from heat import (
        KERNELS,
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


def solve(problem, kernel="loop", store="full", frames=None):
    """Возвращает (слои с номерами frames, время цикла по времени)."""
    N, M, t = problem.N, problem.M, problem.t
    step = KERNELS[kernel]
    h, tau, eps = problem.h, problem.tau, problem.eps
    frames = frame_indices(M, 0) if frames is None else frames
    if store == "full":
        u = np.empty((M + 1, N + 1), dtype=np.float64)
        u[0] = u_init(problem.x)
        u[0, 0], u[0, N] = u_left(t[0]), u_right(t[0])
        t0 = time.perf_counter()
        for m in range(M):
            step(u[m], u[m + 1], h, tau, eps)
            u[m + 1, 0] = u_left(t[m + 1])
            u[m + 1, N] = u_right(t[m + 1])
        return u[frames], time.perf_counter() - t0

    # Хранятся только два слоя: памяти O(N) вместо O(N M).
    layers = np.empty((len(frames), N + 1), dtype=np.float64)
    position = {m: k for k, m in enumerate(frames)}
    cur = u_init(problem.x)
    cur[0], cur[N] = u_left(t[0]), u_right(t[0])
    new = np.empty_like(cur)
    if 0 in position:
        layers[position[0]] = cur
    t0 = time.perf_counter()
    for m in range(M):
        step(cur, new, h, tau, eps)
        new[0] = u_left(t[m + 1])
        new[N] = u_right(t[m + 1])
        cur, new = new, cur
        if m + 1 in position:
            layers[position[m + 1]] = cur
    return layers, time.perf_counter() - t0


def main():
    args = parser("Явная схема, последовательная версия").parse_args()
    start = time.perf_counter()
    problem = problem_from_args(args)
    frames = frame_indices(args.M, args.frames)
    layers, loop = solve(problem, args.kernel, args.store, frames)
    total = time.perf_counter() - start
    save_frames(args.output, problem, frames, layers)
    print_summary(
        args, "sequential", 1, {"total": total, "loop": loop, "comm": 0.0}, layers[-1]
    )


if __name__ == "__main__":
    main()
