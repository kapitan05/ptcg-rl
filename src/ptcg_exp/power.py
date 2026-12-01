"""Power analysis: how many games an arena comparison needs (docs/baseline.md).

A result counts only if its 95% CI excludes zero. With too few games a real gain is missed
(low power) and noise is read as a gain. Formulas (two-sided α = 0.05, power 80% by default):

- one win rate vs a fixed number (e.g. head-to-head vs B0 against 0.5):
      n = (z_α + z_β)² · p(1 − p) / Δ²
- two independent win rates (different deals, the rating_v1 situation), per arm:
      n = (z_α + z_β)² · (p₁q₁ + p₂q₂) / Δ²
- paired on shared deals (arena_v1), per arm:
      n = (z_α + z_β)² · sd_d² / Δ²,   sd_d = sd of per-deal differences (measured from B0)

    PYTHONPATH=src uv run python -m ptcg_exp.power                     # textbook table
    PYTHONPATH=src uv run python -m ptcg_exp.power \\
        --estimate reports/baseline/b0/ppo_s0.json reports/baseline/b0/ppo_s1.json
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import NormalDist

from ptcg_exp.compare import OPPONENTS, load_reference, paired

DELTAS = (0.01, 0.02, 0.03, 0.05, 0.10)


def _z(alpha: float, power: float) -> float:
    n = NormalDist()
    return n.inv_cdf(1 - alpha / 2) + n.inv_cdf(power)


def games_one_rate(delta: float, p: float = 0.5, alpha: float = 0.05, power: float = 0.8) -> int:
    """Games to tell a win rate p + delta from p."""
    return math.ceil(_z(alpha, power) ** 2 * p * (1 - p) / delta**2)


def games_two_rates(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Games per arm to tell two independently sampled win rates apart."""
    return math.ceil(_z(alpha, power) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2)


def games_paired(delta: float, sd_diff: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Games per arm when both arms play the same deals (arena_v1)."""
    return math.ceil((_z(alpha, power) * sd_diff / delta) ** 2)


def sd_diff_from(a: Path, b: Path) -> float:
    """Pooled sd of per-deal score differences between two references on shared deals."""
    ra, rb = load_reference(a), load_reference(b)
    sds = [paired(ra[o], rb[o])["sd_diff"] for o in OPPONENTS if o in ra and o in rb]
    if not sds:
        raise ValueError("No shared opponents")
    return math.sqrt(sum(s * s for s in sds) / len(sds))


def table(sd_diff: float | None = None, p: float = 0.55) -> list[dict[str, float | int]]:
    """Games needed per effect size Δ (win-rate points) for each design."""
    rows: list[dict[str, float | int]] = []
    for d in DELTAS:
        row: dict[str, float | int] = dict(
            delta=d,
            one_rate=games_one_rate(d),
            two_rates_per_arm=games_two_rates(p, p - d),
        )
        if sd_diff is not None:
            row["paired_per_arm"] = games_paired(d, sd_diff)
        rows.append(row)
    return rows


def main() -> None:
    """Print the games-needed table (paired column when --estimate is given)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--estimate", type=Path, nargs=2, metavar=("REF_A", "REF_B"))
    ap.add_argument("--sd-diff", type=float, help="Use this sd of per-deal differences")
    a = ap.parse_args()
    sd = a.sd_diff
    if a.estimate:
        sd = sd_diff_from(*a.estimate)
        rho = 1 - sd**2 / (2 * 0.25)
        print(f"sd of per-deal differences: {sd:.3f} (implied deal correlation ≈ {rho:.2f})")
    cols = "  Δ     1 rate   2 rates/arm" + ("   paired/arm" if sd is not None else "")
    print(cols)
    for r in table(sd):
        line = f"{100 * r['delta']:3.0f} pp {r['one_rate']:8d} {r['two_rates_per_arm']:12d}"
        if "paired_per_arm" in r:
            line += f" {r['paired_per_arm']:12d}"
        print(line)


if __name__ == "__main__":
    main()
