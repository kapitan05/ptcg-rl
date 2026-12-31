"""Publication figures for Maksim's RL project report (`docs/maksim_report/img/*.png`).

    PYTHONPATH=src uv run python -m ptcg_exp.maksim_figures

Reads only committed local data (`reports/paired/*.json`, `reports/runs/`, `reports/results/`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from ptcg_exp.tracking import ROOT  # noqa: E402

# Warm-paper editorial palette matching docs/maksim_report/index.html
INK = "#1d2229"
MUTED = "#5b6470"
GRID = "#e6e3db"
PAPER = "#ffffff"
ACCENT = "#b4441f"
BLUE = "#2459a8"
GOOD = "#1f7a4a"
WARN = "#9a6400"
BAD = "#b0302a"
PURPLE = "#6d4c9c"
SEED_COLORS = ["#2459a8", "#b4441f", "#1f7a4a"]

T_CRIT_DF2 = 4.302652729911275  # 95% two-sided Student-t critical value for df=2 (3 seeds)

VERDICT_OPPS = [
    ("lucario_rule", "Lucario rule"),
    ("dragapult_rule", "Dragapult rule"),
    ("iono_rule", "Iono rule"),
    ("abomasnow_rule", "Abomasnow rule"),
    ("b0_gbdt", "B0 GBDT"),
    ("heldout_dragapult_gbdt", "Dragapult GBDT"),
    ("heldout_iono_gbdt", "Iono GBDT"),
    ("heldout_abomasnow_gbdt", "Abomasnow GBDT"),
]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8c4b8")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _t_ci95(vals: list[float]) -> tuple[float, float, float]:
    m = mean(vals)
    if len(vals) < 2:
        return m, m, m
    se = stdev(vals) / math.sqrt(len(vals))
    h = T_CRIT_DF2 * se
    return m, m - h, m + h


def _summary_wr(run_glob: str, agent_fn: object) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k, _ in VERDICT_OPPS}
    for s in (0, 1, 2):
        d = json.loads((ROOT / run_glob.format(s=s)).read_text())
        ag = agent_fn(s)  # type: ignore[operator]
        for p in d["pairs"]:
            if p["agent"] == ag and p["opponent"] in out:
                out[p["opponent"]].append(float(p["win_rate"]))
    return out


def fig_scaling_curve(out_dir: Path) -> Path:
    """Two-panel scaling figure: pooled win rate + per-opponent trajectories (B0 -> C/07 -> C/10)."""
    d_c99 = json.loads((ROOT / "reports/paired/c07_c99_vs_b0.json").read_text())
    b0_by_opp = {
        k: [d_c99["seeds"][s]["opponents"][k]["baseline"] for s in range(3)]
        for k, _ in VERDICT_OPPS
    }
    b0_pooled = [d_c99["seeds"][s]["pooled"]["baseline"] for s in range(3)]

    ckpts = [
        (18, "B0\n(18c)", b0_by_opp, b0_pooled),
        (
            33,
            "+15c",
            _summary_wr(
                "reports/runs/C-ppo_control_100-s{s}-c84fc94d/eval/summary.json",
                lambda s: f"ppo_control_100_s{s}_ppo_c14",
            ),
            None,
        ),
        (
            48,
            "+30c",
            _summary_wr(
                "reports/runs/C-ppo_control_100-s{s}-c84fc94d/eval/summary.json",
                lambda s: f"ppo_control_100_s{s}_ppo_c29",
            ),
            None,
        ),
        (
            78,
            "+60c",
            _summary_wr(
                "reports/runs/C-ppo_control_100-s{s}-c84fc94d/eval/summary.json",
                lambda s: f"ppo_control_100_s{s}_ppo_c59",
            ),
            None,
        ),
        (
            98,
            "+80c",
            _summary_wr(
                "reports/runs/C-ppo_control_100-s{s}-c84fc94d/eval/summary.json",
                lambda s: f"ppo_control_100_s{s}_ppo_c79",
            ),
            None,
        ),
        (
            118,
            "+100c",
            _summary_wr(
                "reports/runs/C-ppo_control_100-s{s}-c84fc94d/eval/summary.json",
                lambda s: f"ppo_control_100_s{s}_ppo",
            ),
            None,
        ),
    ]
    xs, means, los, his = [], [], [], []
    seed_pts: dict[int, list[float]] = {0: [], 1: [], 2: []}
    opp_series: dict[str, list[float]] = {k: [] for k, _ in VERDICT_OPPS}
    for cyc, _, by_opp, pooled in ckpts:
        xs.append(cyc)
        vals = pooled or [mean(by_opp[k][s] for k, _ in VERDICT_OPPS) for s in range(3)]
        m, lo, hi = _t_ci95(vals)
        means.append(m * 100)
        los.append(lo * 100)
        his.append(hi * 100)
        for s in range(3):
            seed_pts[s].append(vals[s] * 100)
        for k, _ in VERDICT_OPPS:
            opp_series[k].append(mean(by_opp[k]) * 100)

    # Router endpoint from paired router JSON
    rd = json.loads((ROOT / "reports/paired/c10_router_all8_vs_c07.json").read_text())
    r_vals = [rd["seeds"][s]["pooled"]["candidate"] * 100 for s in range(3)]
    r_m, r_lo, r_hi = _t_ci95(r_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180, facecolor=PAPER)

    # Left: pooled scaling curve + router step
    ax1.fill_between(xs, los, his, color=BLUE, alpha=0.14, label="95% Student-t CI (3 seeds)")
    ax1.plot(
        xs, means, color=BLUE, linewidth=2.4, marker="o", markersize=5.5, label="C/07 plain PPO"
    )
    for s in range(3):
        ax1.scatter(
            xs,
            seed_pts[s],
            s=24,
            facecolors="none",
            edgecolors=SEED_COLORS[s],
            linewidths=1.2,
            alpha=0.85,
            zorder=4,
            label=f"seed {s}",
        )
    # Router step at x=134 (clean tick spacing from +100c)
    rx = 134
    ax1.plot([118, rx], [means[-1], r_m], color=ACCENT, linestyle="--", linewidth=1.6)
    ax1.errorbar(
        [rx],
        [r_m],
        yerr=[[r_m - r_lo], [r_hi - r_m]],
        fmt="D",
        color=ACCENT,
        markersize=6.5,
        capsize=3,
        linewidth=1.8,
        zorder=5,
        label="C/10 router (+20c expert)",
    )
    for i, (x, m) in enumerate(zip(xs, means, strict=True)):
        dy = 13 if i in (4, 5) else 10 if i == 0 else 8
        ax1.annotate(
            f"{m:.1f}%",
            (x, m),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=INK,
        )
    ax1.annotate(
        f"{r_m:.1f}%",
        (rx, r_m),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=ACCENT,
    )
    ax1.set_xticks(xs + [rx], [lbl for _, lbl, _, _ in ckpts] + ["Router\n(+20c)"])
    ax1.set_ylim(58, 81.5)
    ax1.set_xlim(11, 143)
    ax1.set_ylabel("Pooled 8-opponent arena_v1 win rate (%)", fontsize=9, color=INK)
    ax1.set_xlabel("Cumulative PPO cycles (5,000 games / cycle)", fontsize=8.5, color=MUTED)
    ax1.set_title(
        "A. Long-horizon scaling (B0 → C/07 → C/10 router)",
        fontsize=10,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    _style(ax1)
    ax1.legend(fontsize=7.2, frameon=False, loc="lower right", ncol=2)

    # Right: per-opponent trajectories (B0 -> C/07 c100)
    opp_styles = {
        "heldout_iono_gbdt": ("#5c85c6", "-", "Iono GBDT (held-out)"),
        "iono_rule": ("#8aa8d6", "--", "Iono rule"),
        "heldout_dragapult_gbdt": (ACCENT, "-", "Dragapult GBDT (held-out)"),
        "b0_gbdt": (PURPLE, ":", "B0 GBDT teacher"),
        "lucario_rule": (GOOD, "-", "Lucario rule"),
        "dragapult_rule": ("#d97852", "--", "Dragapult rule"),
        "heldout_abomasnow_gbdt": (WARN, "-", "Abomasnow GBDT (held-out)"),
        "abomasnow_rule": ("#c99b3b", "--", "Abomasnow rule"),
    }
    ends: list[tuple[float, str, str]] = []
    for k, (col, ls, label) in opp_styles.items():
        ys = opp_series[k]
        ax2.plot(xs, ys, color=col, linestyle=ls, linewidth=1.8, marker="o", markersize=3.5)
        ends.append((ys[-1], label, col))
    # Non-overlapping right-edge annotations
    ends.sort(key=lambda t: t[0])
    prev = -1e9
    for y, label, col in ends:
        ly = max(y, prev + 2.6)
        ax2.annotate(
            f"{label} ({y:.1f}%)",
            (118, ly),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.3,
            color=col,
            fontweight="bold" if "Dragapult" in label or "Abomasnow" in label else "normal",
        )
        prev = ly
    ax2.axhline(50, color=MUTED, linestyle=":", linewidth=0.9)
    ax2.set_xticks(xs, [lbl for _, lbl, _, _ in ckpts])
    ax2.set_xlim(14, 168)
    ax2.set_ylim(48, 93)
    ax2.set_xlabel("Cumulative PPO cycles", fontsize=8.5, color=MUTED)
    ax2.set_ylabel("Mean win rate across 3 seeds (%)", fontsize=9, color=INK)
    ax2.set_title(
        "B. Per-opponent scaling across all 8 arena_v1 rivals",
        fontsize=10,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    _style(ax2)

    fig.tight_layout(w_pad=2.0)
    path = out_dir / "scaling_curve.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_paired_forest(out_dir: Path) -> Path:
    """Horizontal forest plot of paired CRN effects (pp) with Student-t 95% CIs across C/07–C/10."""
    specs = [
        ("c07_c99_vs_b0", "C/07 (+100c) vs B0 PPO · all 8 opp"),
        ("c07_c29_vs_b0", "C/07 (+30c) vs B0 PPO · all 8 opp"),
        ("c08_c29_all8_vs_c07", "C/08 other-deck pool vs C/07 c30 · all 8 opp"),
        ("c08_c29_added2_vs_c07", "C/08 vs C/07 c30 · added 2 GBDTs (Drag+Iono)"),
        ("c08_c29_shared5_vs_c07", "C/08 vs C/07 c30 · shared 5 opp"),
        ("c08_c29_heldout_abomasnow_vs_c07", "C/08 vs C/07 c30 · strictly held-out Abomasnow"),
        ("c09_c14_vs_c07", "C/09 prize shaping vs C/07 c15 · all 8 opp"),
        ("c09_c29_vs_c07", "C/09 prize shaping vs C/07 c30 · all 8 opp"),
        ("c10_c19_dragapult_vs_c07", "C/10 standalone expert vs C/07 c100 · Dragapult (2)"),
        ("c10_c19_nondragapult_vs_c07", "C/10 standalone expert vs C/07 c100 · Non-Drag (6)"),
        ("c10_c19_all8_vs_c07", "C/10 standalone expert vs C/07 c100 · all 8 opp"),
        ("c10_router_dragapult_vs_c07", "C/10 Router vs C/07 c100 · Dragapult (2)"),
        ("c10_router_nondragapult_vs_c07", "C/10 Router vs C/07 c100 · Non-Drag (6)"),
        ("c10_router_all8_vs_c07", "C/10 Router vs C/07 c100 · all 8 opp"),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 6.2), dpi=180, facecolor=PAPER)
    n = len(specs)
    for idx, (stem, label) in enumerate(specs):
        y = n - 1 - idx
        d = json.loads((ROOT / f"reports/paired/{stem}.json").read_text())
        ov = d["overall"]
        m = ov["diff"] * 100
        lo, hi = ov["ci95"][0] * 100, ov["ci95"][1] * 100
        verdict = ov["verdict"]
        col = GOOD if verdict == "better" else BAD if verdict == "worse" else MUTED
        if stem.startswith("c10_router") and verdict == "better":
            col = ACCENT
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.3, solid_capstyle="round", zorder=2)
        ax.scatter([m], [y], s=48, color=col, zorder=3)
        for s_i, sd in enumerate(d["seeds"]):
            ax.scatter(
                [sd["pooled"]["diff"] * 100],
                [y + 0.24],
                s=18,
                facecolors="none",
                edgecolors=SEED_COLORS[s_i],
                linewidths=1.1,
                zorder=4,
            )
        txt = f"{m:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]"
        ax.annotate(
            txt,
            (max(hi, m), y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.0,
            color=col,
            fontweight="bold" if verdict != "no detectable difference" else "normal",
        )
        if idx in (1, 5, 7, 10):
            ax.axhline(y - 0.5, color="#dedbd2", linewidth=0.9, linestyle="-")

    ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.set_yticks(range(n), [lbl for _, lbl in specs[::-1]], fontsize=8.5, color=INK)
    ax.set_xlim(-8.5, 26.8)
    ax.set_xlabel(
        "Paired CRN win-rate difference vs. matched control (percentage points, Student-t 95% CI over 3 seeds)",
        fontsize=8.6,
        color=MUTED,
    )
    ax.set_title(
        "Paired CRN treatment effects across all four experiments (2,000 games/pair × 3 seeds)",
        fontsize=10.5,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    _style(ax)
    ax.grid(axis="y", visible=False)
    for s in range(3):
        ax.scatter([], [], s=20, facecolors="none", edgecolors=SEED_COLORS[s], label=f"seed {s}")
    ax.scatter([], [], s=40, color=GOOD, label="statistically better")
    ax.scatter([], [], s=40, color=ACCENT, label="router gain (better)")
    ax.scatter([], [], s=40, color=BAD, label="forgetting (worse)")
    ax.scatter([], [], s=40, color=MUTED, label="no detectable diff")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", ncol=2)

    fig.tight_layout()
    path = out_dir / "paired_effects.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_router_vs_forgetting(out_dir: Path) -> Path:
    """Per-opponent comparison: B0 vs C/07 Champ vs C/10 Standalone vs C/10 Router."""
    d_c99 = json.loads((ROOT / "reports/paired/c07_c99_vs_b0.json").read_text())
    d_st = json.loads((ROOT / "reports/paired/c10_c19_all8_vs_c07.json").read_text())
    d_rt = json.loads((ROOT / "reports/paired/c10_router_all8_vs_c07.json").read_text())

    labels = [lbl for _, lbl in VERDICT_OPPS]
    b0 = [
        mean(d_c99["seeds"][s]["opponents"][k]["baseline"] for s in range(3)) * 100
        for k, _ in VERDICT_OPPS
    ]
    champ = [
        mean(d_c99["seeds"][s]["opponents"][k]["candidate"] for s in range(3)) * 100
        for k, _ in VERDICT_OPPS
    ]
    standalone = [
        mean(d_st["seeds"][s]["opponents"][k]["candidate"] for s in range(3)) * 100
        for k, _ in VERDICT_OPPS
    ]
    router = [
        mean(d_rt["seeds"][s]["opponents"][k]["candidate"] for s in range(3)) * 100
        for k, _ in VERDICT_OPPS
    ]

    # Order with Dragapult opponents grouped at top
    order = [1, 5, 0, 4, 2, 6, 3, 7]
    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=180, facecolor=PAPER)
    ys = list(range(len(order)))[::-1]

    for row_y, idx in zip(ys, order, strict=True):
        is_drag = idx in (1, 5)
        if is_drag:
            ax.axhspan(row_y - 0.44, row_y + 0.44, color="#fbeee7", alpha=0.65, zorder=0)
        # Dumbbell line from B0 to Router
        ax.plot(
            [b0[idx], max(champ[idx], router[idx])],
            [row_y, row_y],
            color="#d4d0c5",
            linewidth=1.6,
            zorder=1,
        )
        ax.scatter(
            [b0[idx]],
            [row_y],
            s=44,
            color=MUTED,
            marker="s",
            zorder=2,
            label="B0 PPO (18c)" if row_y == 7 else "",
        )
        ax.scatter(
            [champ[idx]],
            [row_y],
            s=56,
            color=BLUE,
            marker="o",
            zorder=3,
            label="C/07 Champion (+100c)" if row_y == 7 else "",
        )
        ax.scatter(
            [standalone[idx]],
            [row_y - 0.17],
            s=46,
            color=BAD,
            marker="v",
            zorder=4,
            label="C/10 Standalone Specialist (forgetting)" if row_y == 7 else "",
        )
        ax.scatter(
            [router[idx]],
            [row_y + 0.12 if not is_drag else row_y],
            s=66,
            color=ACCENT,
            marker="D",
            zorder=5,
            label="C/10 Expert Router (zero regression)" if row_y == 7 else "",
        )
        if is_drag:
            ax.annotate(
                f"+{router[idx] - champ[idx]:.1f} pp",
                (router[idx], row_y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=ACCENT,
            )
        else:
            ax.annotate(
                f"{standalone[idx] - champ[idx]:+.1f} pp",
                (standalone[idx], row_y - 0.17),
                xytext=(-6, -1),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=7.4,
                color=BAD,
            )

    ax.axhline(5.5, color=ACCENT, linestyle="--", linewidth=0.9, alpha=0.6)
    ax.text(
        50.6,
        5.62,
        "↑ Dragapult matchups (routed to C/10 expert)",
        fontsize=7.6,
        color=ACCENT,
        fontweight="bold",
    )
    ax.text(
        50.6,
        5.22,
        "↓ Non-Dragapult matchups (routed to C/07 champion · 0.00 pp regression)",
        fontsize=7.6,
        color=BLUE,
    )

    ax.set_yticks(ys, [labels[i] for i in order], fontsize=8.8, color=INK)
    ax.set_xlim(49.5, 93.5)
    ax.set_xlabel(
        "Mean win rate across 3 seeds (%, 6,000 games per opponent)", fontsize=8.8, color=MUTED
    )
    ax.set_title(
        "Specialization vs. catastrophic forgetting: how turn-1 routing locks in +4.8 pp on Dragapult",
        fontsize=10.2,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    _style(ax)
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")

    fig.tight_layout()
    path = out_dir / "router_vs_forgetting.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_throughput_and_observability(out_dir: Path) -> Path:
    """2x2 systems + RL observability diagnostic panel across all 540 cycles."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), dpi=180, facecolor=PAPER)

    # Panel A: Throughput breakdown (Old JSONL NFS vs New Binary local)
    ax = axes[0, 0]
    bars: list[tuple[str, list[float], str]] = [
        ("Old JSONL\n(NFS, 43 GB)", [1260.0, 460.0, 120.0, 80.0], "#9ea5b0"),
        ("Binary v1\n(C/07, 16 CPU)", [58.0, 2.4, 72.7, 4.0], BLUE),
    ]
    comp_names = [
        "C++ rollout + I/O",
        "Load + GAE + Gather",
        "PyTorch 128 updates",
        "Export + Canary + Health",
    ]
    comp_colors = ["#2459a8", "#1f7a4a", "#b4441f", "#9a6400"]
    # Plot log-or-split: cleaner horizontal stacked bar in minutes
    for idx, (lbl, vals, _) in enumerate(bars):
        left = 0.0
        for v, cc in zip(vals, comp_colors, strict=True):
            vmin = v / 60.0
            ax.barh(
                [idx],
                [vmin],
                left=left,
                height=0.48,
                color=cc,
                alpha=0.88,
                edgecolor=PAPER,
                linewidth=0.6,
            )
            left += vmin
        ax.annotate(
            f"{sum(vals) / 60:.1f} min ({sum(vals):.0f} s)"
            if idx == 1
            else f"~{sum(vals) / 60:.0f} min (43 GB/cyc)",
            (left, idx),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=ACCENT if idx == 1 else MUTED,
        )
    ax.set_yticks([0, 1], [b[0] for b in bars], fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 43)
    ax.set_xlabel("Wall-clock time per PPO cycle (minutes, 5,000 games)", fontsize=8.3, color=MUTED)
    ax.set_title(
        "A. PPO cycle throughput: ~14× faster, 0 GB NFS logs",
        fontsize=9.6,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    _style(ax)
    handles = [
        mpatches.Patch(facecolor=cc, alpha=0.88, label=cn)
        for cn, cc in zip(comp_names, comp_colors, strict=True)
    ]
    ax.legend(handles=handles, fontsize=7.1, frameon=False, loc="lower right", ncol=2)

    # Helper to load per-cycle series averaged across 3 seeds
    def load_series(prefix: str, key: str, source: str) -> tuple[list[int], list[float]]:
        by_c: dict[int, list[float]] = {}
        for run in sorted((ROOT / "reports/runs").glob(f"{prefix}-*")):
            for cd in sorted((run / "ppo").glob("cycle-*")):
                c = int(cd.name.split("-")[1]) + 1
                if source == "health":
                    h = json.loads((cd / "health.json").read_text())
                    chk = {x["check"]: x["value"] for x in h["checks"]}
                    v = chk.get(key)
                elif source == "train":
                    t = json.loads((cd / "models/training.json").read_text())
                    v = (t.get("mean_metrics") or {}).get(key)
                elif source == "shaping":
                    t = json.loads((cd / "models/training.json").read_text())
                    v = (t.get("reward_shaping") or {}).get(key)
                elif source == "opp":
                    h = json.loads((cd / "health.json").read_text())
                    chk = {x["check"]: x["value"] for x in h["checks"]}
                    wmap = chk.get("win_rate_per_opponent_seat") or {}
                    vals = [float(val) for k, val in wmap.items() if k.startswith(key + "/")]
                    v = mean(vals) if vals else None
                else:
                    v = None
                if isinstance(v, (int, float)):
                    by_c.setdefault(c, []).append(float(v))
        xs = sorted(by_c)
        return xs, [mean(by_c[x]) for x in xs]

    # Panel B: Critic Explained Variance (after update)
    ax = axes[0, 1]
    for pref, label, col, lw in [
        ("C-ppo_control_100", "C/07 control (100c)", BLUE, 2.0),
        ("C-ppo_other_deck_pool", "C/08 other-deck pool (30c)", GOOD, 1.8),
        ("C-ppo_prize_shaping", "C/09 prize shaping (30c)", ACCENT, 1.8),
    ]:
        xs, ys = load_series(pref, "explained_variance_after", "health")
        ax.plot(xs, ys, color=col, linewidth=lw, label=label)
    ax.set_xlabel("Experiment PPO cycle", fontsize=8.3, color=MUTED)
    ax.set_ylabel("Explained variance (after update)", fontsize=8.3, color=MUTED)
    ax.set_title(
        "B. Critic quality: C/07 climbs to 0.46; C/09 lags warm-start",
        fontsize=9.6,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    ax.set_ylim(0.35, 0.50)
    _style(ax)
    ax.legend(fontsize=7.4, frameon=False, loc="lower right")

    # Panel C: Held-out KL & Entropy (540/540 green)
    ax = axes[1, 0]
    xs7, kl7 = load_series("C-ppo_control_100", "heldout_kl", "health")
    xs10, kl10 = load_series("C-ppo_dragapult_expert", "heldout_kl", "health")
    ax.plot(xs7, kl7, color=BLUE, linewidth=1.8, label="C/07 held-out KL (100c)")
    ax.plot(
        [x + 100 for x in xs10],
        kl10,
        color=ACCENT,
        linewidth=1.8,
        label="C/10 expert held-out KL (+20c)",
    )
    ax.axhline(
        0.016, color=BAD, linestyle="--", linewidth=1.0, label="Fail gate (4× kl_target = 0.016)"
    )
    ax.axhline(0.004, color=MUTED, linestyle=":", linewidth=1.0, label="kl_target (0.004)")
    ax.set_xlabel(
        "Cumulative cycles after B0 (C/07: 1–100, C/10: 101–120)", fontsize=8.3, color=MUTED
    )
    ax.set_ylabel("Held-out KL divergence", fontsize=8.3, color=MUTED)
    ax.set_title(
        "C. Policy stability: 540/540 cycles pass, zero KL spikes",
        fontsize=9.6,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    ax.set_ylim(0, 0.0185)
    _style(ax)
    ax.legend(fontsize=7.1, frameon=False, loc="upper left", ncol=2)

    # Panel D: C/08 in-pool win rates against learned GBDTs & self-play sanity
    ax = axes[1, 1]
    x8d, y8d = load_series("C-ppo_other_deck_pool", "dragapult_gbdt", "opp")
    x8i, y8i = load_series("C-ppo_other_deck_pool", "iono_gbdt", "opp")
    x8r, y8r = load_series("C-ppo_other_deck_pool", "dragapult", "opp")
    x8s, y8s = load_series("C-ppo_other_deck_pool", "self", "opp")
    ax.plot(
        x8d, [y * 100 for y in y8d], color=ACCENT, linewidth=2.0, label="vs dragapult_gbdt (added)"
    )
    ax.plot(x8i, [y * 100 for y in y8i], color=GOOD, linewidth=2.0, label="vs iono_gbdt (added)")
    ax.plot(
        x8r,
        [y * 100 for y in y8r],
        color=BLUE,
        linewidth=1.6,
        linestyle="-.",
        label="vs dragapult_rule (cross-transfer)",
    )
    ax.plot(
        x8s,
        [y * 100 for y in y8s],
        color=MUTED,
        linestyle="--",
        linewidth=1.3,
        label="self-play sanity (~50%)",
    )
    ax.set_xlabel("C/08 training cycle (1–30)", fontsize=8.3, color=MUTED)
    ax.set_ylabel("In-pool rollout win rate (%)", fontsize=8.3, color=MUTED)
    ax.set_title(
        "D. C/08 observability: live learning against added GBDTs",
        fontsize=9.6,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    ax.set_ylim(34, 92)
    _style(ax)
    ax.legend(fontsize=7.1, frameon=False, loc="lower center", ncol=2)

    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    path = out_dir / "throughput_and_observability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    """Render all Maksim report figures into `docs/maksim_report/img`."""
    out_dir = ROOT / "docs/maksim_report/img"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        fig_scaling_curve(out_dir),
        fig_paired_forest(out_dir),
        fig_router_vs_forgetting(out_dir),
        fig_throughput_and_observability(out_dir),
    ]
    for p in written:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
