"""Draw the game-memory vs control figures from a results CSV (values printed by ptcg_exp.compare vs).

.venv/bin/python reports/history/make_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CYCLE = 30
MEMORY, CONTROL = "#257de0", "#8a8a8a"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
NAMES = {
    "dragapult_rule": "Dragapult, rule bot",
    "heldout_dragapult_gbdt": "Dragapult, GBDT (held out)",
    "lucario_rule": "Lucario, rule bot",
    "b0_gbdt": "Lucario, GBDT (B0)",
    "iono_rule": "Iono, rule bot",
    "heldout_iono_gbdt": "Iono, GBDT (held out)",
    "abomasnow_rule": "Abomasnow, rule bot",
    "heldout_abomasnow_gbdt": "Abomasnow, GBDT (held out)",
}
SEEDS = ("0", "1", "2")


def axes(title: str, subtitle: str, rows: int, xlabel: str) -> tuple[plt.Figure, plt.Axes]:
    """Horizontal chart frame with a left-aligned title and vertical grid lines only."""
    fig, ax = plt.subplots(figsize=(9, 1.9 + 0.42 * rows), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    top = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / top, title, fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.48 / top, subtitle, fontsize=9.5, color=MUTED, va="top")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=10, labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=9.5, color=MUTED)
    ax.set_ylim(rows - 0.4, -0.6)
    fig.subplots_adjust(left=0.28, right=0.95, top=1 - 1.05 / top, bottom=0.6 / top)
    return fig, ax


def main() -> None:
    """Write the three PNG files next to the CSV."""
    with (HERE / f"results_c{CYCLE}.csv").open() as f:
        data = {(r["seed"], r["opponent"]): r for r in csv.DictReader(f)}

    fig, ax = axes(
        f"Memory vs control after {CYCLE} PPO cycles: the interval touches zero",
        "Win-rate difference over 8 opponents, 95% intervals. Seeds: deal noise only; "
        "all seeds: the main result.",
        4,
        "memory minus control, percentage points",
    )
    for y, seed in enumerate((*SEEDS, "all")):
        r = data[(seed, "pooled")]
        d, lo, hi = (float(r[k]) for k in ("diff_pp", "ci95_lo", "ci95_hi"))
        main_row = seed == "all"
        ax.plot([lo, hi], [y, y], color=MEMORY, lw=4 if main_row else 2, solid_capstyle="round")
        ax.plot(d, y, "D" if main_row else "o", color=MEMORY, ms=11 if main_row else 9, mec=SURFACE)
        ax.annotate(f"{d:+.1f}", (d, y), (0, 9), textcoords="offset points", ha="center",
                    fontsize=10, color=INK, weight="bold" if main_row else "normal")  # fmt: skip
    ax.set_yticks(range(4), ["Seed 0", "Seed 1", "Seed 2", "All 3 seeds"])
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.set_xlim(-0.5, 2.5)
    fig.savefig(HERE / f"c{CYCLE}_overall.png", dpi=170)

    def mean(opponent: str, column: str) -> float:
        """Average one column over the three seeds."""
        return fmean(float(data[(s, opponent)][column]) for s in SEEDS)

    order = sorted(NAMES, key=lambda o: -mean(o, "diff_pp"))
    fig, ax = axes(
        f"Difference per opponent after {CYCLE} cycles: largest against Dragapult",
        "Exploratory. Bar: mean of 3 seeds; dots: single seeds (each has a deal-level "
        "interval of about ±2 pp).",
        8,
        "memory minus control, percentage points",
    )
    for y, o in enumerate(order):
        m = mean(o, "diff_pp")
        values = [float(data[(s, o)]["diff_pp"]) for s in SEEDS]
        ax.barh(y, m, height=0.5, color="#84b9f3")
        ax.plot(values, [y] * 3, "o", color=MEMORY, ms=8, mec=SURFACE, mew=1.5)
        ax.text(max(values) + 0.18, y, f"mean {m:+.1f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(8), [NAMES[o] for o in order])
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.set_xlim(-1.5, 5)
    fig.savefig(HERE / f"c{CYCLE}_by_opponent.png", dpi=170)

    order = sorted(NAMES, key=lambda o: -mean(o, "memory_win_rate"))
    fig, ax = axes(
        f"Win rate per opponent after {CYCLE} cycles",
        "Mean of 3 seeds, 6,000 games per opponent and agent. The axis starts at 50%.",
        8,
        "win rate, %",
    )
    for y, o in enumerate(order):
        new, old = 100 * mean(o, "memory_win_rate"), 100 * mean(o, "control_win_rate")
        ax.plot([old, new], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(old, y, "o", color=CONTROL, ms=9, mec=SURFACE, mew=1.5,
                label="Control, no memory" if y == 0 else None)  # fmt: skip
        ax.plot(new, y, "o", color=MEMORY, ms=9, mec=SURFACE, mew=1.5,
                label="With game memory" if y == 0 else None)  # fmt: skip
        ax.text(
            max(old, new) + 0.9, y, f"{new:.1f} vs {old:.1f}", va="center", fontsize=9.5, color=INK
        )
    ax.set_yticks(range(8), [NAMES[o] for o in order])
    ax.set_xlim(50, 95)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK)
    fig.savefig(HERE / f"c{CYCLE}_win_rates.png", dpi=170)


if __name__ == "__main__":
    main()
