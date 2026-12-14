#!/usr/bin/env python3
"""
Замеры ЛР8; сырые результаты — report/raw/<эксперимент>.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py              # все эксперименты (около 1,5 часа)
python scripts/benchmark.py lecture      # N = 800, M = 300 000, цикл Python, все слои в памяти (как в лекции)
python scripts/benchmark.py numpy        # то же с векторизованным шагом
python scripts/benchmark.py size         # векторизованный шаг, M = 2000, N = 800 ... 800 000
python scripts/benchmark.py kernels      # последовательная версия с тремя ядрами шага (код лекции — около 5 минут)

Переменные окружения: MPIEXEC — путь к mpiexec, LAB8_PROCS — список чисел процессов (по умолчанию 1,2,4,8,16).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
PROCS = [int(v) for v in os.environ.get("LAB8_PROCS", "1,2,4,8,16").split(",")]
PARALLEL: tuple[tuple[str, str, list[str]], ...] = (
    ("scatter", "explicit_scatter.py", []),
    ("cart", "explicit_cart.py", []),
    ("cart_overlap", "explicit_cart.py", ["--overlap"]),
)
EPS = 10 ** (-1.5)


def run(p, script, *args):
    if p == 0:
        cmd = [sys.executable, str(ROOT / "src" / script)]
    else:
        mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
        if mpiexec is None:
            sys.exit(
                "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
            )
        cmd = [mpiexec, "-n", str(p), sys.executable, str(ROOT / "src" / script)]
    cmd += [str(a) for a in args] + ["--json", "--no-save"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def sweep(name, common, launches, procs=None, file=None, previous=(), sentinel=False):
    """
    Последовательная версия и три параллельные на каждом числе процессов, каждая точка launches раз.
    Строки дописываются к previous и сохраняются в report/raw/<file или name>.json после каждого запуска.
    sentinel — ещё один запуск последовательной версии в конце, чтобы заметить дрейф скорости машины.
    """
    rows = list(previous)
    for launch in range(launches):
        points = [("sequential", 0, "explicit_seq.py", [])]
        for p in procs or PROCS:
            points += [(v, p, script, extra) for v, script, extra in PARALLEL]
        if sentinel and launch == launches - 1:
            points.append(("sequential", 0, "explicit_seq.py", []))
        for version, p, script, extra in points:
            row = run(p, script, *common, *extra)
            row["launch"] = launch
            row["sentinel"] = (
                sentinel and version == "sequential" and len(rows) > len(previous)
            )
            rows.append(row)
            print(
                f"{name} #{launch} {version:13s} p={row['p']:<2d} N={row['N']:<7d} total {row['total']:9.3f} s, "
                f"loop {row['loop']:9.3f} s, comm {row['comm']:8.3f} s",
                flush=True,
            )
            save(file or name, rows)
    return rows


def save(name, rows):
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def lecture():
    rows = sweep(
        "lecture", ["--N", 800, "--M", 300_000, "--kernel", "loop"], 1, sentinel=True
    )
    # Оптимизация хранения: только текущие слои вместо всех (M + 1) x (N + 1) чисел.
    common = ["--N", 800, "--M", 300_000, "--kernel", "loop", "--store", "frames"]
    procs = [p for p in PROCS if p in (1, 4)]
    sweep("lecture frames", common, 1, procs=procs, file="lecture", previous=rows)


def numpy_kernel():
    sweep("numpy", ["--N", 800, "--M", 300_000, "--kernel", "numpy"], 3)


def size():
    rows = []
    M = 2000
    for N in (800, 8000, 80_000, 800_000):
        # Шаг — 0,4 предельного по устойчивости, чтобы решение оставалось ограниченным при любом N.
        T = M * 0.4 * (1.0 / N) ** 2 / (2 * EPS)
        common = [
            "--N", N, "--M", M, "--T", T, "--kernel", "numpy", "--store", "frames", "--frames", 0,
        ]  # fmt: skip
        rows = sweep(f"size N={N}", common, 3, file="size", previous=rows)


def kernels():
    rows = []
    for kernel in ("lecture", "loop", "numpy"):
        row = run(0, "explicit_seq.py", "--N", 800, "--M", 300_000, "--kernel", kernel)
        rows.append(row)
        print(f"kernels {kernel:8s} total {row['total']:9.3f} s", flush=True)
        save("kernels", rows)


EXPERIMENTS = {
    "lecture": lecture,
    "numpy": numpy_kernel,
    "size": size,
    "kernels": kernels,
}


def main():
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
    print(f"Saved to {RAW}")


if __name__ == "__main__":
    main()
