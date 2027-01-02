"""Draw the paper figures of the game-memory experiment (PDF for LaTeX, PNG for preview).

    .venv/bin/python reports/history/make_figures.py

Reads results_c30.csv and results_c100.csv (printed by ptcg_exp.compare vs) and, when present, curves.csv
(collect_curves.py). Figures carry no titles: put the message in the caption.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MEMORY, CONTROL = "#257de0", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ARMS = {"control": ("Without history", CONTROL, "s"), "memory": ("With history", MEMORY, "o")}
NAMES = {
    "dragapult_rule": "Dragapult, rules",
    "heldout_dragapult_gbdt": "Dragapult, GBDT*",
    "lucario_rule": "Lucario, rules",
    "b0_gbdt": "Lucario, GBDT",
    "iono_rule": "Iono, rules",
    "heldout_iono_gbdt": "Iono, GBDT*",
    "abomasnow_rule": "Abomasnow, rules",
    "heldout_abomasnow_gbdt": "Abomasnow, GBDT*",
}
SEEDS = ("0", "1", "2")
COLUMN, PAGE = 3.35, 6.9  # inches: one and two columns of a two-column paper
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.titlesize": 8,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed TrueType fonts, as most venues require
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.dpi": 400,
}
Rows = list[dict[str, str]]


def save(fig: plt.Figure, out: Path, name: str) -> None:
    """Write one figure as PDF and PNG."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"Wrote {name}")


def trajectories(ax: plt.Axes, rows: Rows, markers: bool) -> None:
    """Both arms over cycles: thin lines are seeds, thick lines their mean."""
    for arm, (label, color, marker) in ARMS.items():
        seeds = {
            s: {int(r["cycle"]): 100 * float(r["value"]) for r in rows
                if r["arm"] == arm and r["seed"] == s}
            for s in SEEDS
        }  # fmt: skip
        for points in seeds.values():
            ax.plot(*zip(*sorted(points.items()), strict=True), color=color, lw=0.6, alpha=0.45)
        shared = sorted(set.intersection(*(set(p) for p in seeds.values())))
        mean = [fmean(p[c] for p in seeds.values()) for c in shared]
        ax.plot(shared, mean, color=color, lw=1.6, label=label, zorder=3,
                marker=marker if markers else None, ms=4.5, mec="white", mew=0.6)  # fmt: skip
    ax.grid(axis="y")
    ax.margins(x=0.03)


def curve_figures(rows: Rows, out: Path) -> None:
    """Strength over training, training win rate per cycle, and strength per opponent."""
    kinds = {k: [r for r in rows if r["kind"] == k] for k in ("train", "arena", "paired")}
    pooled = [r for r in kinds["arena"] if r["opponent"] == "pooled"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE, 2.35), layout="constrained")
    trajectories(left, pooled, markers=True)
    left.set(xlabel="PPO cycles", ylabel="Win rate, 8 opponents (%)")
    left.legend(loc="lower right")
    left.set_title("(a) Strength", loc="left")
    points = sorted(kinds["paired"], key=lambda r: int(r["cycle"]))
    x = [int(r["cycle"]) for r in points]
    y, lo, hi = ([float(r[k]) for r in points] for k in ("value", "ci95_lo", "ci95_hi"))
    errors = [
        [a - b for a, b in zip(y, lo, strict=True)],
        [b - a for a, b in zip(y, hi, strict=True)],
    ]
    right.axhline(0, color=MUTED, lw=0.8)
    right.errorbar(x, y, yerr=errors, color=MEMORY, marker="o", ms=4.5, mec="white", mew=0.6,
                   lw=1.6, elinewidth=0.9, capsize=2)  # fmt: skip
    right.set_xlim(left.get_xlim())
    right.grid(axis="y")
    right.set(xlabel="PPO cycles", ylabel="With minus without (pp)")
    right.set_title("(b) Paired difference, 95% CI over seeds", loc="left")
    save(fig, out, "strength_over_training")

    fig, ax = plt.subplots(figsize=(COLUMN, 2.3), layout="constrained")
    trajectories(ax, kinds["train"], markers=False)
    ax.set(xlabel="PPO cycles", ylabel="Win rate in training games (%)")
    ax.legend(loc="lower right")
    save(fig, out, "training_win_rate")

    fig, grid = plt.subplots(2, 4, figsize=(PAGE, 3.3), sharex=True, layout="constrained")
    decks = list(NAMES)
    for i, opponent in enumerate([*decks[0::2], *decks[1::2]]):
        ax = grid.flat[i]
        trajectories(ax, [r for r in kinds["arena"] if r["opponent"] == opponent], markers=False)
        ax.set_title(NAMES[opponent], loc="left")
    # Same span in every panel, so slopes can be compared.
    half = max(ax.get_ylim()[1] - ax.get_ylim()[0] for ax in grid.flat) / 2
    for ax in grid.flat:
        middle = sum(ax.get_ylim()) / 2
        ax.set_ylim(middle - half, middle + half)
    fig.supxlabel("PPO cycles", fontsize=8)
    fig.supylabel("Win rate (%)", fontsize=8)
    handles, labels = grid.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    save(fig, out, "strength_per_opponent")


def final_figures(rows: Rows, cycle: int, out: Path) -> None:
    """Differences at one checkpoint: per seed and in total, and per opponent."""
    data = {(r["seed"], r["opponent"]): r for r in rows}
    left = min(float(r["ci95_lo"]) for r in rows if r["opponent"] == "pooled")
    right = max(float(r["ci95_hi"]) for r in rows if r["opponent"] == "pooled")
    span = right - left
    fig, ax = plt.subplots(figsize=(COLUMN, 1.6), layout="constrained")
    for y, seed in enumerate((*SEEDS, "all")):
        d, lo, hi = (float(data[(seed, "pooled")][k]) for k in ("diff_pp", "ci95_lo", "ci95_hi"))
        total = seed == "all"
        color = MEMORY if total else CONTROL
        ax.plot([lo, hi], [y, y], color=color, lw=2 if total else 1.2)
        ax.plot(d, y, "D" if total else "o", color=color, ms=5.5, mec="white", mew=0.6)
        # White box: a grid line may run behind the number.
        ax.text(
            right + 0.08 * span,
            y,
            f"{d:+.1f}".replace("-", "\N{MINUS SIGN}"),
            va="center",
            weight="bold" if total else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    ax.set_yticks(range(4), ["Seed 0", "Seed 1", "Seed 2", "All seeds"])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(left - 0.16 * span, right + 0.21 * span)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x")
    ax.set_xlabel("Win rate, with minus without history (pp)")
    save(fig, out, f"c{cycle}_overall")

    def mean(opponent: str, column: str) -> float:
        """Average one column over the three seeds."""
        return fmean(float(data[(s, opponent)][column]) for s in SEEDS)

    order = sorted(NAMES, key=lambda o: -mean(o, "diff_pp"))
    fig, ax = plt.subplots(figsize=(COLUMN, 2.5), layout="constrained")
    for y, o in enumerate(order):
        ax.barh(y, mean(o, "diff_pp"), height=0.55, color="#84b9f3")
        values = [float(data[(s, o)]["diff_pp"]) for s in SEEDS]
        ax.plot(values, [y] * 3, "o", color=MEMORY, ms=4, mec="white", mew=0.6)
    ax.set_yticks(range(8), [NAMES[o] for o in order])
    ax.set_ylim(7.6, -0.6)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x")
    ax.set_xlabel("Win rate, with minus without history (pp)")
    save(fig, out, f"c{cycle}_per_opponent")


def main() -> None:
    """Draw every figure whose data is available."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curves", type=Path, default=HERE / "curves.csv")
    p.add_argument("--max-cycle", type=int, default=100, help="Last cycle all seeds have finished")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    a = p.parse_args()
    plt.rcParams.update(STYLE)
    for cycle in (30, 100):
        with (HERE / f"results_c{cycle}.csv").open() as f:
            final_figures(list(csv.DictReader(f)), cycle, a.out)
    if a.curves.exists():
        with a.curves.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["cycle"]) <= a.max_cycle]
        curve_figures(rows, a.out)
    else:
        print(f"No {a.curves}: trajectories skipped")


if __name__ == "__main__":
    main()
