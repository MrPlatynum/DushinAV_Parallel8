#!/usr/bin/env python3
"""
Проверка: mpiexec -n P python scripts/check.py

Явная схема не содержит сумм по процессам, каждый узел считается по одной и той же формуле из тех же чисел,
поэтому все параллельные версии при любом числе процессов обязаны совпасть с последовательной побитно.
Сравниваются все записываемые слои для всех ядер шага, обоих способов хранения и обмена с перекрытием.
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import explicit_cart  # noqa: E402
import explicit_scatter  # noqa: E402
import explicit_seq  # noqa: E402
from heat import KERNELS, Problem, frame_indices  # noqa: E402

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
FRAMES = 20
VERSIONS = ("sequential", "scatter", "cart", "cart_overlap")


def run(version, problem, kernel, store, frames):
    if version == "sequential":
        if RANK != 0:
            return None
        return explicit_seq.solve(problem, kernel, store, frames)[0]
    if version == "scatter":
        return explicit_scatter.solve(COMM, problem, kernel, store, frames)[0]
    overlap = version == "cart_overlap"
    return explicit_cart.solve(COMM, problem, kernel, store, frames, overlap)[0]


def check(N, M):
    # Шаг — не больше половины предельного по устойчивости, а T <= 0,2: на грубой сетке при больших T
    # решение задачи с членом u^3 уходит в бесконечность.
    tau = min(0.2 / M, 0.5 * (1.0 / N) ** 2 / (2 * 10 ** (-1.5)))
    problem = Problem(N=N, M=M, T=M * tau)
    frames = frame_indices(M, FRAMES)
    reference = explicit_seq.solve(problem, "loop", "full", frames)[0]
    ok = True
    for kernel in KERNELS:
        if kernel == "lecture" and N > 100:
            continue
        for store in ("full", "frames"):
            for version in VERSIONS:
                # Для перекрытия у крайних процессов должно быть не меньше трёх своих узлов.
                if version == "cart_overlap" and (N + 1) // SIZE < 3:
                    continue
                layers = run(version, problem, kernel, store, frames)
                if layers is None:
                    continue
                same = np.array_equal(layers, reference)
                diff = float(np.abs(layers - reference).max())
                ok &= same
                print(
                    f"{'OK      ' if same else 'MISMATCH'} N={N:<4d} M={M:<5d} {version:13s} "
                    f"{kernel:8s} {store:7s}: max diff {diff:.1e}",
                    flush=True,
                )
    return COMM.bcast(ok, root=0)


def main():
    ok = True
    for N, M in ((20, 300), (101, 400), (800, 1000)):
        if N + 1 >= SIZE:
            ok &= check(N, M)
    if RANK == 0:
        print(f"processes = {SIZE}: {'ALL OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
