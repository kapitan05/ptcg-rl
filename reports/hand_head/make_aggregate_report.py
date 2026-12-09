"""Aggregate hand-head-minus-control over the 3 seeds: overall, per deck and per opponent.

Reads all_results.csv (collect_results.py). For every checkpoint and unit (overall / deck / opponent) it takes
the 3 per-seed differences (win-rate pp, paired by deal) and reports their mean and a 95% t-interval over seeds
(t = 4.303 for 2 degrees of freedom), with the same floor `ptcg_exp.compare vs` applies: the seed spread cannot
be smaller than the deal-level noise (sd_eff = max(seed sd, deal se * sqrt(seeds))). Deal-level standard errors
are recovered from each per-seed 95% CI. A deck averages its two opponents (rule bot and GBDT) within each seed.

    .venv/bin/python reports/hand_head/make_aggregate_report.py [--csv ...] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
T2 = 4.302652729911275  # two-sided 95% t quantile, 2 degrees of freedom
SEEDS = ("0", "1", "2")
SEED_COLORS = {"0": "#2a6f97", "1": "#c8553d", "2": "#6a994e"}
DECKS = {
    "Lucario": ["lucario_rule", "b0_gbdt"],
    "Dragapult": ["dragapult_rule", "heldout_dragapult_gbdt"],
    "Iono": ["iono_rule", "heldout_iono_gbdt"],
    "Abomasnow": ["abomasnow_rule", "heldout_abomasnow_gbdt"],
}
OPPONENTS = [o for pair in DECKS.values() for o in pair]
DIVERGING = LinearSegmentedColormap.from_list("div", ["#b5532f", "#f4f4f4", "#2b6a99"])


Diff = dict[tuple[int, str, str], float]
Rates = dict[tuple[int, str, str], tuple[float, float]]
SE: Diff = {}  # deal-level standard error per (cycles, seed, unit), from the CI


def load(
    path: Path,
) -> tuple[
    list[int], dict[tuple[int, str, str], float], dict[tuple[int, str, str], tuple[float, float]]
]:
    """Return checkpoints, diff[(cycles, seed, unit)] and win rates[(cycles, seed, opponent)] = (cand, ctrl)."""
    diff: dict[tuple[int, str, str], float] = {}
    rates: dict[tuple[int, str, str], tuple[float, float]] = {}
    for r in csv.DictReader(open(path)):
        if r["seed"] == "all":
            continue
        key = (int(r["checkpoint_cycles"]), r["seed"], r["opponent"])
        diff[key] = float(r["diff_pp"])
        SE[key] = (float(r["ci95_hi"]) - float(r["ci95_lo"])) / (2 * 1.96)
        if r["opponent"] != "pooled":
            rates[key] = (float(r["candidate_win_rate"]), float(r["control_win_rate"]))
    return sorted({k[0] for k in diff}), diff, rates


def unit_values(
    diff: dict[tuple[int, str, str], float], cycles: int, level: str, name: str
) -> list[float]:
    """Per-seed values of one unit at one checkpoint."""
    out = []
    for s in SEEDS:
        if level == "overall":
            out.append(diff[(cycles, s, "pooled")])
        elif level == "deck":
            out.append(statistics.fmean(diff[(cycles, s, o)] for o in DECKS[name]))
        else:
            out.append(diff[(cycles, s, name)])
    return out


def unit_ses(cycles: int, level: str, name: str) -> list[float]:
    """Per-seed deal-level standard errors of one unit (a deck's two opponents are independent games)."""
    out = []
    for s in SEEDS:
        if level == "overall":
            out.append(SE[(cycles, s, "pooled")])
        elif level == "deck":
            out.append(
                (sum(SE[(cycles, s, o)] ** 2 for o in DECKS[name])) ** 0.5 / len(DECKS[name])
            )
        else:
            out.append(SE[(cycles, s, name)])
    return out


def agg(values: list[float], ses: list[float]) -> tuple[float, float, float, float]:
    """Mean, seed sd, and the compare.py interval: t * max(seed sd, deal se * sqrt(n)) / sqrt(n)."""
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    deal_se = (sum(x * x for x in ses) ** 0.5) / n
    half = T2 * max(sd, deal_se * n**0.5) / n**0.5
    return mean, sd, mean - half, mean + half


def unit_agg(cycles: int, diff: Diff, level: str, name: str) -> tuple[float, float, float, float]:
    """Return (mean, seed sd, ci low, ci high) of one unit at one checkpoint."""
    return agg(unit_values(diff, cycles, level, name), unit_ses(cycles, level, name))


def style(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Light grid, no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def write_csv(cps: list[int], diff: Diff, rates: Rates, out: Path) -> None:
    """Write all_seeds_aggregate.csv: every unit at every checkpoint."""
    units = (
        [("overall", "overall")]
        + [("deck", d) for d in DECKS]
        + [("opponent", o) for o in OPPONENTS]
    )
    with open(out / "all_seeds_aggregate.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "level",
                "name",
                "checkpoint_cycles",
                "mean_diff_pp",
                "sd_over_seeds",
                "ci95_lo",
                "ci95_hi",
                "excludes_zero",
                "seed0_pp",
                "seed1_pp",
                "seed2_pp",
                "mean_candidate_win_rate",
                "mean_control_win_rate",
            ]
        )
        for level, name in units:
            for c in cps:
                v = unit_values(diff, c, level, name)
                m, sd, lo, hi = unit_agg(c, diff, level, name)
                opps = DECKS.get(name, [name]) if level != "overall" else []
                cand = (
                    statistics.fmean(rates[(c, s, o)][0] for s in SEEDS for o in opps)
                    if opps
                    else ""
                )
                ctrl = (
                    statistics.fmean(rates[(c, s, o)][1] for s in SEEDS for o in opps)
                    if opps
                    else ""
                )
                w.writerow(
                    [
                        level,
                        name,
                        c,
                        round(m, 3),
                        round(sd, 3),
                        round(lo, 3),
                        round(hi, 3),
                        lo > 0 or hi < 0,
                        *[round(x, 2) for x in v],
                        round(cand, 4) if opps else "",
                        round(ctrl, 4) if opps else "",
                    ]
                )


def chart_decks(diff: Diff, cps: list[int], out: Path) -> None:
    """Overall and per-deck mean over seeds with its interval, at cycles 30 and 60."""
    show = [c for c in (30, 60) if c in cps]
    names = ["Overall"] + list(DECKS)
    fig, axes = plt.subplots(1, len(show), figsize=(5.6 * len(show), 4.2), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), show):
        for i, n in enumerate(names):
            level, key = ("overall", "overall") if n == "Overall" else ("deck", n)
            v = unit_values(diff, c, level, key)
            m, _, lo, hi = unit_agg(c, diff, level, key)
            y = len(names) - 1 - i
            ax.plot([lo, hi], [y, y], color="#222", lw=2.4, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "D", color="#222", ms=8, zorder=4)
            for s, x in zip(SEEDS, v):
                ax.plot(
                    x,
                    y + (int(s) - 1) * 0.14,
                    "o",
                    ms=5.5,
                    mfc=SEED_COLORS[s],
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
            ax.text(max(hi, max(v)) + 0.25, y, f"{m:+.1f}", va="center", fontsize=9, color="#222")
        ax.axvline(0, color="#555", lw=1)
        ax.set_yticks(range(len(names)), names[::-1])
        ax.set_xlabel("hand head minus control (win-rate pp)")
        ax.set_title(f"checkpoint at cycle {c} of 60")
        style(ax, "x")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="D",
            color="#222",
            lw=2.4,
            ms=8,
            label="mean of 3 seeds, 95% interval over seeds",
        )
    ]
    handles += [
        plt.Line2D(
            [], [], marker="o", ls="", mfc=SEED_COLORS[s], mec="white", ms=7, label=f"seed {s}"
        )
        for s in SEEDS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("All seeds per deck (rule bot and GBDT of each deck averaged)", y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out / "aggregate_by_deck.png", dpi=170)
    plt.close(fig)


def chart_heatmap(diff: Diff, cps: list[int], out: Path) -> None:
    """Heatmap of the all-seeds mean per unit and checkpoint."""
    rows = [("Overall", "overall", "overall")]
    for d, opps in DECKS.items():
        rows.append((d + " (deck)", "deck", d))
        rows += [(f"   {o}", "opponent", o) for o in opps]
    grid = np.array([[unit_agg(c, diff, lv, k)[0] for c in cps] for _, lv, k in rows])
    sig = np.array(
        [
            [(lambda a: a[2] > 0 or a[3] < 0)(unit_agg(c, diff, lv, k)) for c in cps]
            for _, lv, k in rows
        ]
    )
    lim = max(3.0, float(np.nanmax(np.abs(grid))))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    im = ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(
                j,
                i,
                f"{grid[i, j]:+.1f}" + ("*" if sig[i, j] else ""),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(grid[i, j]) > 0.62 * lim else "#222",
                fontweight="bold" if rows[i][1] != "opponent" else "normal",
            )
    ax.set_xticks(range(len(cps)), [str(c) for c in cps])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.set_xlabel("checkpoint: PPO cycle within the 60-cycle training")
    ax.set_title(
        "Mean of 3 seeds, hand head minus control (pp)    * = 95% interval over seeds excludes 0"
    )
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, label="pp (blue: hand head better, orange: control better)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "aggregate_heatmap.png", dpi=170)
    plt.close(fig)


def chart_multiples(diff: Diff, cps: list[int], out: Path) -> None:
    """One panel per deck: all-seeds mean, interval band and per-seed lines over training."""
    panels = [("Overall", "overall", "overall")] + [(d, "deck", d) for d in DECKS]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
    flat = list(axes.flat)
    ymin = min(min(unit_values(diff, c, lv, k)) for _, lv, k in panels for c in cps) - 0.5
    ymax = max(max(unit_values(diff, c, lv, k)) for _, lv, k in panels for c in cps) + 0.5
    for ax, (title, lv, k) in zip(flat, panels):
        stats = [unit_agg(c, diff, lv, k) for c in cps]
        ax.fill_between(
            cps, [s[2] for s in stats], [s[3] for s in stats], color="#222", alpha=0.12, lw=0
        )
        for s in SEEDS:
            ax.plot(
                cps,
                [unit_values(diff, c, lv, k)[int(s)] for c in cps],
                color=SEED_COLORS[s],
                lw=1.1,
                alpha=0.9,
            )
        ax.plot(cps, [s[0] for s in stats], color="#222", lw=2.4, marker="D", ms=5)
        ax.axhline(0, color="#555", lw=1)
        ax.axvline(30, color="#ccc", lw=1, ls="--")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(cps)
        style(ax)
    last = flat[-1]
    last.axis("off")
    handles = [
        plt.Line2D([], [], color="#222", lw=2.4, marker="D", ms=5, label="mean of 3 seeds"),
        plt.Rectangle((0, 0), 1, 1, color="#222", alpha=0.12, label="95% interval over seeds"),
    ]
    handles += [plt.Line2D([], [], color=SEED_COLORS[s], lw=1.4, label=f"seed {s}") for s in SEEDS]
    handles += [plt.Line2D([], [], color="#ccc", ls="--", label="end of first 30-cycle run")]
    last.legend(handles=handles, loc="center left", frameon=False, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("checkpoint cycle (of 60)")
    for ax in axes[:, 0]:
        ax.set_ylabel("hand head minus control (pp)")
    fig.suptitle("Difference over training, per deck: all seeds", y=0.995)
    fig.tight_layout()
    fig.savefig(out / "aggregate_by_deck_over_training.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "all_results.csv")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cps, diff, rates = load(a.csv)
    write_csv(cps, diff, rates, a.out)
    chart_decks(diff, cps, a.out)
    chart_heatmap(diff, cps, a.out)
    chart_multiples(diff, cps, a.out)
    print(*sorted(p.name for p in a.out.iterdir()), sep="\n")
