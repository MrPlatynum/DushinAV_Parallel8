#!/usr/bin/env python3
"""
Визуализация решения (часть 1, п. 3): python scripts/plot.py [results_of_calculations.npz]
Пишет report/solution.png (решение в несколько моментов времени и карта u(x, t)) и report/animation.gif.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

REPORT = Path(__file__).resolve().parent.parent / "report"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results_of_calculations.npz"
    results = np.load(path)
    x, t, u = results["x"], results["t"], results["u"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    shown = np.searchsorted(t, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, t[-1]])
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(shown)))
    for k, color in zip(shown, colors):
        axes[0].plot(x, u[k], color=color, lw=1.2, label=f"t = {t[k]:.2f}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u(x, t)")
    axes[0].set_title("Решение в разные моменты времени")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    image = axes[1].pcolormesh(x, t, u, shading="auto", cmap="RdBu_r")
    fig.colorbar(image, ax=axes[1], label="u")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("t")
    axes[1].set_title("u(x, t)")
    fig.tight_layout()
    fig.savefig(REPORT / "solution.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))

    def animate(i):
        ax.clear()
        ax.set_ylim(-2, 2)
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
        ax.set_title(f"t = {t[i]:.2f}")
        (line,) = ax.plot(x, u[i], color="blue", lw=1)
        return (line,)

    animation = FuncAnimation(fig, animate, interval=80, frames=len(t))
    animation.save(REPORT / "animation.gif", writer=PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
