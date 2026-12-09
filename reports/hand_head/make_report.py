"""Hand-head vs PPO control: charts and summary CSVs from all_results.csv (made by collect_results.py).

Every model was trained for 60 PPO cycles in total (two chained runs of 30); the checkpoint numbers are
cycles of that training. Differences are hand head minus control in win-rate percentage points, paired by
deal on arena_v1. Per-seed intervals are deal-level 95% CIs (training-seed noise excluded); the all-seeds
interval is a t-interval over the 3 per-seed differences.

    .venv/bin/python reports/hand_head/make_report.py [--csv reports/hand_head/all_results.csv] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SEED_COLORS = {"0": "#2a6f97", "1": "#c8553d", "2": "#6a994e", "all": "#222222"}
OPPONENT_ORDER = [
    "lucario_rule",
    "dragapult_rule",
    "iono_rule",
    "abomasnow_rule",
    "b0_gbdt",
    "heldout_dragapult_gbdt",
    "heldout_iono_gbdt",
    "heldout_abomasnow_gbdt",
]


def load(path: Path) -> list[dict[str, str]]:
    """Read the results CSV into a list of row dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))


def style(ax: plt.Axes) -> None:
    """Light grid, no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def chart_pooled(rows: list[dict[str, str]], out: Path) -> None:
    """Pooled difference per checkpoint: each seed and the all-seeds interval."""
    pooled = [r for r in rows if r["opponent"] == "pooled"]
    cycles = sorted({int(r["checkpoint_cycles"]) for r in pooled})
    fig, ax = plt.subplots(figsize=(10, 5.2))
    offsets = {"0": -1.2, "1": 0.0, "2": 1.2, "all": 2.4}
    for key in ("0", "1", "2", "all"):
        pts = sorted(
            (r for r in pooled if r["seed"] == key), key=lambda r: int(r["checkpoint_cycles"])
        )
        x = [int(r["checkpoint_cycles"]) + offsets[key] for r in pts]
        y = [float(r["diff_pp"]) for r in pts]
        lo = [float(r["ci95_lo"]) for r in pts]
        hi = [float(r["ci95_hi"]) for r in pts]
        is_all = key == "all"
        ax.errorbar(
            x,
            y,
            yerr=[[a - b for a, b in zip(y, lo)], [b - a for a, b in zip(y, hi)]],
            marker="D" if is_all else "o",
            ms=7 if is_all else 5,
            lw=2.2 if is_all else 1.3,
            capsize=3 if is_all else 2,
            color=SEED_COLORS[key],
            label="all 3 seeds (t-interval)" if is_all else f"seed {key} (deal-level CI)",
        )
    ax.axhline(0, color="#555", lw=1)
    ax.axvline(30.2, color="#bbb", lw=1, ls="--")
    ax.text(
        30.6,
        ax.get_ylim()[1] * 0.97,
        "end of first 30-cycle run",
        fontsize=8,
        color="#777",
        va="top",
    )
    ax.set_xticks(cycles)
    ax.set_xlabel("checkpoint: PPO cycle within the 60-cycle training (after B0 PPO)")
    ax.set_ylabel("hand head minus control (win-rate pp)")
    ax.set_title("Pooled over 8 opponents: no detectable difference at any checkpoint")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "pooled_by_cycles.png", dpi=170)
    plt.close(fig)


def chart_opponents(rows: list[dict[str, str]], cycles: int, out: Path) -> None:
    """Per-opponent difference of each seed at one checkpoint."""
    sel = [
        r
        for r in rows
        if int(r["checkpoint_cycles"]) == cycles
        and r["opponent"] != "pooled"
        and r["seed"] != "all"
    ]
    if not sel:
        return
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    width = 0.26
    for k, seed in enumerate(("0", "1", "2")):
        by_opp = {r["opponent"]: r for r in sel if r["seed"] == seed}
        names = [o for o in OPPONENT_ORDER if o in by_opp]
        pos = [i + (k - 1) * width for i in range(len(names))]
        y = [float(by_opp[o]["diff_pp"]) for o in names]
        lo = [float(by_opp[o]["ci95_lo"]) for o in names]
        hi = [float(by_opp[o]["ci95_hi"]) for o in names]
        ax.bar(pos, y, width=width * 0.92, color=SEED_COLORS[seed], label=f"seed {seed}")
        ax.errorbar(
            pos,
            y,
            yerr=[[a - b for a, b in zip(y, lo)], [b - a for a, b in zip(y, hi)]],
            fmt="none",
            ecolor="#333",
            elinewidth=0.9,
            capsize=1.8,
        )
    ax.axhline(0, color="#555", lw=1)
    ax.set_xticks(range(len(names)), [o.replace("_", "\n", 1) for o in names], fontsize=8)
    ax.set_ylabel("hand head minus control (win-rate pp)")
    ax.set_title(f"Checkpoint at cycle {cycles} of 60, per opponent and seed (deal-level 95% CI)")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / f"per_opponent_cycle{cycles}.png", dpi=170)
    plt.close(fig)


def write_summaries(rows: list[dict[str, str]], out: Path) -> None:
    """Write the pooled and per-opponent summary CSVs."""
    fields = ["checkpoint_cycles", "seed", "diff_pp", "ci95_lo", "ci95_hi", "ci_type"]
    with open(out / "pooled_by_cycles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r["opponent"] == "pooled")
    with open(out / "per_opponent.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r["opponent"] != "pooled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "all_results.csv")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = load(a.csv)
    write_summaries(data, a.out)
    chart_pooled(data, a.out)
    for c in (30, 60):
        chart_opponents(data, c, a.out)
    print(*sorted(p.name for p in a.out.iterdir()), sep="\n")
