#!/usr/bin/env python3
"""Графики и таблицы ЛР8 из report/raw/*.json: python scripts/analyze.py"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"
VERSIONS = (
    ("scatter", "вариант 1: Scatterv/Gatherv на каждом шаге", "tab:blue"),
    ("cart", "вариант 2: Create_cart + Sendrecv", "tab:red"),
    ("cart_overlap", "вариант 2 + Isend/Irecv с перекрытием", "tab:green"),
)


def load(name):
    path = RAW / f"{name}.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_hashes(rows):
    """Все версии считают побитно одинаково: у одной задачи (N, M) должен быть один хеш последнего слоя."""
    hashes: dict = {}
    for r in rows:
        hashes.setdefault((r["N"], r["M"]), set()).add(r["hash"])
    for key, values in sorted(hashes.items()):
        status = "OK" if len(values) == 1 else "MISMATCH"
        print(f"{status}: N = {key[0]}, M = {key[1]}: {len(values)} distinct result(s)")
    if any(len(v) != 1 for v in hashes.values()):
        raise SystemExit("results differ between versions")


def medians(rows, **where):
    """Медиана по запускам для каждой пары (версия, p) среди строк, подходящих под where."""
    groups: dict = {}
    for r in rows:
        if all(r.get(k) == v for k, v in where.items()) and not r.get("sentinel"):
            groups.setdefault((r["version"], r["p"]), []).append(r)
    return {
        key: {
            f: float(np.median([r[f] for r in group]))
            for f in ("total", "loop", "comm")
        }
        | {"launches": len(group), "M": group[0]["M"]}
        for key, group in groups.items()
    }


def strong_table(points):
    t_seq = points[("sequential", 1)]["total"]
    table = []
    for (version, p), pt in sorted(points.items()):
        table.append(
            {
                "version": version,
                "p": p,
                "total_s": round(pt["total"], 3),
                "loop_s": round(pt["loop"], 3),
                "comm_s": round(pt["comm"], 3),
                "comm_share": round(pt["comm"] / pt["loop"], 3) if p > 1 else 0.0,
                "comm_us_per_step": round(1e6 * pt["comm"] / pt["M"], 2),
                "speedup": round(t_seq / pt["total"], 3),
                "efficiency": round(t_seq / pt["total"] / p, 3),
                "launches": pt["launches"],
            }
        )
    return table


def plot_strong(table, name, title):
    seq = next(r for r in table if r["version"] == "sequential")
    procs = sorted({r["p"] for r in table if r["version"] != "sequential"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for version, label, color in VERSIONS:
        rows = [r for r in table if r["version"] == version]
        ps = [r["p"] for r in rows]
        axes[0].plot(ps, [r["total_s"] for r in rows], "o-", color=color, label=label)
        axes[1].plot(ps, [r["speedup"] for r in rows], "o-", color=color, label=label)
        axes[2].plot(
            ps, [r["comm_us_per_step"] for r in rows], "o-", color=color, label=label
        )
    axes[0].axhline(seq["total_s"], color="k", ls="--", lw=1, label="последовательная")
    axes[1].plot(procs, procs, "k:", lw=1, label="идеал p")
    axes[1].axhline(1.0, color="k", lw=0.8)
    axes[0].set_ylabel("время, с")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("ускорение S")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("обмены на один шаг, мкс")
    axes[2].set_yscale("log")
    for ax, sub in zip(axes, ("время выполнения", "ускорение", "время обменов на шаг")):
        ax.set_title(f"{title}: {sub}", fontsize=10)
        ax.set_xlabel("число процессов p")
        ax.set_xticks(procs)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / f"{name}.png", dpi=110)
    plt.close(fig)


def size_table(rows):
    table = []
    for N in sorted({r["N"] for r in rows}):
        points = medians(rows, N=N)
        t_seq = points[("sequential", 1)]["loop"]
        for (version, p), pt in sorted(points.items()):
            table.append(
                {
                    "N": N,
                    "version": version,
                    "p": p,
                    "loop_s": round(pt["loop"], 4),
                    "step_us": round(1e6 * pt["loop"] / pt["M"], 2),
                    "comm_us_per_step": round(1e6 * pt["comm"] / pt["M"], 2),
                    "speedup": round(t_seq / pt["loop"], 3),
                }
            )
    return table


def plot_size(table):
    sizes = sorted({r["N"] for r in table})
    procs = sorted({r["p"] for r in table if r["version"] != "sequential"})
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sizes)))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    for ax, (version, label, _) in zip(axes, VERSIONS):
        for N, color in zip(sizes, colors):
            rows = [r for r in table if r["N"] == N and r["version"] == version]
            ax.plot(
                [r["p"] for r in rows],
                [r["speedup"] for r in rows],
                "o-",
                color=color,
                label=f"N = {N}",
            )
        ax.plot(procs, procs, "k:", lw=1, label="идеал p")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_title(f"{label}\n(векторизованный шаг, M = 2000)", fontsize=10)
        ax.set_xlabel("число процессов p")
        ax.set_xticks(procs)
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("ускорение цикла по времени")
    fig.tight_layout()
    fig.savefig(REPORT / "size.png", dpi=110)
    plt.close(fig)


def write_csv(name, table):
    if not table:
        return
    with open(REPORT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def main():
    lecture, numpy_rows, size, kernels = (
        load(n) for n in ("lecture", "numpy", "size", "kernels")
    )
    check_hashes(lecture + numpy_rows + size + kernels)
    if lecture:
        table = strong_table(medians(lecture, store="full"))
        write_csv("lecture", table)
        plot_strong(table, "lecture", "цикл Python")
        frames = medians(lecture, store="frames")
        full = medians(lecture, store="full")
        write_csv(
            "store",
            [
                {
                    "version": v,
                    "p": p,
                    "full_s": round(full[(v, p)]["total"], 3),
                    "frames_s": round(pt["total"], 3),
                    "ratio": round(pt["total"] / full[(v, p)]["total"], 3),
                }
                for (v, p), pt in sorted(frames.items())
            ],
        )
        sentinel = [r["total"] for r in lecture if r.get("sentinel")]
        if sentinel:
            first = full[("sequential", 1)]["total"]
            print(
                f"sequential: {first:.1f} s at start, {sentinel[0]:.1f} s at end "
                f"({100 * (sentinel[0] / first - 1):+.1f} %)"
            )
    if numpy_rows:
        table = strong_table(medians(numpy_rows))
        write_csv("numpy", table)
        plot_strong(table, "numpy", "векторизованный шаг")
    if size:
        table = size_table(size)
        write_csv("size", table)
        plot_size(table)
    if kernels:
        write_csv(
            "kernels",
            [{"kernel": r["kernel"], "total_s": round(r["total"], 3)} for r in kernels],
        )
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
