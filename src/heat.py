#!/usr/bin/env python3
"""
Общая часть ЛР8: задача (8.1) из лекции 8, ядра шага явной схемы, разбиение узлов по процессам, аргументы и вывод.

eps u_xx - u_t = -u u_x - u^3 на (a, b) x (t_0, T], u(a, t) = u_left(t), u(b, t) = u_right(t), u(x, t_0) = u_init(x).
Явная схема: u_n^{m+1} = u_n^m + eps tau (u_{n+1} - 2 u_n + u_{n-1}) / h^2
                         + tau u_n (u_{n+1} - u_{n-1}) / (2h) + tau u_n^3.
"""

import argparse
import hashlib
import json
import time

import numpy as np

__all__ = [
    "KERNELS",
    "u_init",
    "u_left",
    "u_right",
    "Problem",
    "block_sizes",
    "aux_bounds",
    "frame_indices",
    "parser",
    "problem_from_args",
    "save_frames",
    "print_summary",
    "Timer",
]


def u_init(x):
    return np.sin(3 * np.pi * (x - 1 / 6))


def u_left(t):
    return -1.0


def u_right(t):
    return +1.0


class Problem:
    def __init__(
        self, N=800, M=300_000, a=0.0, b=1.0, t_0=0.0, T=6.0, eps=10 ** (-1.5)
    ):
        self.N, self.M, self.eps = N, M, eps
        self.x, self.h = np.linspace(a, b, N + 1, retstep=True)
        self.t, self.tau = np.linspace(t_0, T, M + 1, retstep=True)

    @property
    def stable(self):
        """Достаточное условие устойчивости диффузионной части явной схемы: tau <= h^2 / (2 eps)."""
        return self.tau <= self.h**2 / (2 * self.eps)


def _step_lecture(old, new, h, tau, eps):
    """Код лекции: индексация массива numpy в цикле Python."""
    for n in range(1, len(old) - 1):
        d2 = (old[n + 1] - 2 * old[n] + old[n - 1]) / h**2
        d1 = (old[n + 1] - old[n - 1]) / (2 * h)
        new[n] = old[n] + eps * tau * d2 + tau * old[n] * d1 + tau * old[n] ** 3


def _step_loop(old, new, h, tau, eps):
    """Та же формула и тот же порядок операций, но над списком Python: вдвое быстрее индексации numpy."""
    u = old.tolist()
    h2, h2x, et = h**2, 2 * h, eps * tau
    res = [0.0] * (len(u) - 2)
    for n in range(1, len(u) - 1):
        un, r, left = u[n], u[n + 1], u[n - 1]
        d2 = (r - 2 * un + left) / h2
        d1 = (r - left) / h2x
        res[n - 1] = un + et * d2 + tau * un * d1 + tau * un**3
    new[1:-1] = res


def _step_numpy(old, new, h, tau, eps):
    """Векторизованный шаг: та же формула над срезами массива."""
    un, r, left = old[1:-1], old[2:], old[:-2]
    d2 = (r - 2 * un + left) / h**2
    d1 = (r - left) / (2 * h)
    new[1:-1] = un + eps * tau * d2 + tau * un * d1 + tau * un**3


KERNELS = {"lecture": _step_lecture, "loop": _step_loop, "numpy": _step_numpy}


def block_sizes(total, numprocs):
    """Как в лекции: divmod(N + 1, numprocs), первые res процессов получают на узел больше."""
    ave, res = divmod(total, numprocs)
    rcounts = np.array(
        [ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32
    )
    displs = np.concatenate(([0], np.cumsum(rcounts)[:-1])).astype(np.int32)
    return rcounts, displs


def aux_bounds(rcounts, displs, total):
    """Узлы, нужные процессу для шага: свои и по одному соседнему слева и справа (у крайних — один)."""
    lo = np.maximum(displs - 1, 0)
    hi = np.minimum(displs + rcounts + 1, total)
    return lo.astype(np.int32), (hi - lo).astype(np.int32)


def frame_indices(M, frames):
    """Номера слоёв для файла результатов: frames штук равномерно, включая 0 и M; при frames = 0 — только M."""
    if frames <= 0:
        return np.array([M])
    return np.unique(np.linspace(0, M, min(frames, M + 1)).round().astype(int))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--N", type=int, default=800, help="число интервалов по x")
    p.add_argument("--M", type=int, default=300_000, help="число шагов по времени")
    p.add_argument("--T", type=float, default=6.0, help="конечный момент времени")
    p.add_argument("--kernel", choices=list(KERNELS), default="loop")
    p.add_argument(
        "--store",
        choices=("full", "frames"),
        default="full",
        help="full — все слои в памяти, как в лекции; frames — только текущие слои и кадры для файла",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=100,
        help="сколько слоёв записать в файл; 0 — только последний",
    )
    p.add_argument("--output", default="results_of_calculations.npz")
    p.add_argument(
        "--no-save", action="store_true", help="не записывать файл результатов"
    )
    p.add_argument(
        "--json", action="store_true", help="одна строка JSON (для benchmark.py)"
    )
    return p


def problem_from_args(args):
    if args.no_save:
        args.output = ""
    problem = Problem(N=args.N, M=args.M, T=args.T)
    if not problem.stable:
        limit = problem.h**2 / (2 * problem.eps)
        print(
            f"Warning: tau = {problem.tau:.3e} > h^2 / (2 eps) = {limit:.3e}, the scheme may blow up"
        )
    return problem


def save_frames(path, problem, frames, layers):
    if path:
        np.savez(path, x=problem.x, t=problem.t[frames], u=layers)


def print_summary(args, version, numprocs, times, final):
    if args.json:
        row = {
            "version": version,
            "p": numprocs,
            "N": args.N,
            "M": args.M,
            "kernel": args.kernel,
            "store": args.store,
            **times,
            # Решение антисимметрично относительно x = 1/2, сумма слоя всегда близка к 0 и для сравнения
            # версий не годится; все версии совпадают побитно, поэтому сравнивается хеш слоя.
            "hash": hashlib.sha1(final.tobytes()).hexdigest()[:16],
            "min": float(final.min()),
            "max": float(final.max()),
        }
        print(json.dumps(row))
        return
    print(
        f"{version}: N = {args.N}, M = {args.M}, kernel = {args.kernel}, store = {args.store}, "
        f"processes = {numprocs}"
    )
    print(
        f"Elapsed time is {times['total']:.4f} sec. "
        f"(time loop {times['loop']:.4f}, communication {times['comm']:.4f})"
    )
    print(
        f"u(x, T): min {final.min():.6f}, max {final.max():.6f}, sum {np.sum(final):.12f}"
    )
    if args.output:
        print(f"Result written to {args.output}")


class Timer:
    """Суммарное время вызовов: timer(func, *args, **kwargs)."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.total = 0.0

    def __call__(self, func, *args, **kwargs):
        t0 = self.clock()
        result = func(*args, **kwargs)
        self.total += self.clock() - t0
        return result
