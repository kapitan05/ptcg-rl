"""Paired comparison of a candidate against a B0 stage under arena_v1 (docs/baseline.md).

arena_v1 plays every pair on the same deals (seat × deal seed), so a candidate's game vs an
opponent on deal d pairs with B0's game vs that opponent on the same deal, even when they come
from different runs. Differences are taken game by game, which removes the deal luck both share.

    # B0 reference outcomes (done once per B0 stage and seed; committed under reports/baseline)
    PYTHONPATH=src uv run python -m ptcg_exp.compare reference \\
        --games runs/B0-b0_arena_v1-s0-<hash>/eval/ratings/games.jsonl --agent b0_ppo \\
        --out reports/baseline/b0/ppo_s0.json
    # Candidate vs B0 (one --games per seed; {seed} is substituted)
    PYTHONPATH=src uv run python -m ptcg_exp.compare vs \\
        --games 'runs/C-my_arm-s{seed}-*/eval/ratings/games.jsonl' --candidate my_arm_s{seed}_ppo \\
        --reference 'reports/baseline/b0/ppo_s{seed}.json' --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

from ptcg_exp.evaluate import wilson
from ptcg_exp.seeds import eval_seed
from ptcg_exp.tracking import JSON

PROTOCOL = "arena_v1"
# Fixed opponents for the pooled verdict: every comparison averages over this same set.
OPPONENTS = (
    "lucario_rule",
    "dragapult_rule",
    "iono_rule",
    "abomasnow_rule",
    "b0_gbdt",
    "heldout_dragapult_gbdt",
    "heldout_iono_gbdt",
    "heldout_abomasnow_gbdt",
)
SCORE = {"W": 1.0, "D": 0.5, "L": 0.0}
Deal = tuple[int, int]  # (seat of the agent, game seed)
Outcomes = dict[str, dict[Deal, float]]  # opponent → deal → score of the agent


def outcomes(games: Path, agent: str) -> Outcomes:
    """Scores of `agent` per opponent and deal from an arena games.jsonl."""
    out: Outcomes = {}
    for line in games.read_text().splitlines():
        r = json.loads(line)
        if agent not in (r["a"], r["b"]):
            continue
        if r["agent_errors"] or r["engine_errors"]:
            raise ValueError(f"Arena error in evaluation game: {r}")
        seat = 0 if r["a"] == agent else 1
        opponent = r["b"] if seat == 0 else r["a"]
        score = 0.5 if r["result"] == 2 else float(r["result"] == seat)
        out.setdefault(opponent, {})[(seat, r["seed"])] = score
    if not out:
        raise ValueError(f"No games of {agent} in {games}")
    return out


def _check_protocol(games: Path) -> str | None:
    """Refuse corpora not played under arena_v1 (shared deals); return the arena binary hash.

    Deals come from the binary's RNG, and std::shuffle differs between C++ standard libraries,
    so references and candidates must be played by the same build (the Eden one).
    """
    manifest = json.loads((games.parent / "manifest.json").read_text())
    if manifest["seed"] != eval_seed(PROTOCOL) or "every pair" not in manifest["schedule"]:
        raise ValueError(f"{games} was not played under {PROTOCOL} (shared deals)")
    binary: str | None = manifest.get("binary_sha256")
    return binary


def reference(games: Path, agent: str) -> JSON:
    """Compact per-deal record of one agent: opponent → seat → first seed + result string."""
    binary = _check_protocol(games)
    record: JSON = dict(
        protocol=PROTOCOL, eval_seed=eval_seed(PROTOCOL), agent=agent, binary_sha256=binary
    )
    opponents: JSON = {}
    for opponent, deals in sorted(outcomes(games, agent).items()):
        entry: JSON = {}
        for seat in (0, 1):
            seeds = sorted(s for st, s in deals if st == seat)
            if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
                raise ValueError(f"Non-contiguous deals for {agent} vs {opponent}")
            letters = {1.0: "W", 0.5: "D", 0.0: "L"}
            entry[f"seat{seat}"] = dict(
                first_seed=seeds[0], results="".join(letters[deals[(seat, s)]] for s in seeds)
            )
        opponents[opponent] = entry
    record["opponents"] = opponents
    return record


def load_reference(path: Path) -> Outcomes:
    """Inverse of `reference`."""
    r = json.loads(path.read_text())
    if r["protocol"] != PROTOCOL or r["eval_seed"] != eval_seed(PROTOCOL):
        raise ValueError(f"{path} is not an {PROTOCOL} reference")
    out: Outcomes = {}
    for opponent, entry in r["opponents"].items():
        for seat in (0, 1):
            e = entry[f"seat{seat}"]
            for i, ch in enumerate(e["results"]):
                out.setdefault(opponent, {})[(seat, e["first_seed"] + i)] = SCORE[ch]
    return out


def paired(candidate: dict[Deal, float], baseline: dict[Deal, float]) -> JSON:
    """Mean difference over shared deals with its 95% CI; also the unpaired SE for reference."""
    deals = sorted(set(candidate) & set(baseline))
    n = len(deals)
    if n < 2:
        raise ValueError("Need at least two shared deals")
    c = [candidate[d] for d in deals]
    b = [baseline[d] for d in deals]
    d = [x - y for x, y in zip(c, b, strict=True)]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    pc, pb = sum(c) / n, sum(b) / n
    unpaired_se = math.sqrt((pc * (1 - pc) + pb * (1 - pb)) / n)
    return dict(
        games=n,
        candidate=pc,
        baseline=pb,
        diff=mean,
        ci95=[mean - 1.96 * se, mean + 1.96 * se],
        se=se,
        sd_diff=sd,
        unpaired_se=unpaired_se,
    )


def verdict(lo: float, hi: float) -> str:
    """Wording used everywhere: the CI decides, never the point estimate."""
    return "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"


def compare(
    candidate: Outcomes,
    baseline: Outcomes,
    candidate_label: str,
    opponents: tuple[str, ...] = OPPONENTS,
) -> JSON:
    """Per-opponent paired differences, the pooled (equal-weight) difference and regressions."""
    per = {
        o: paired(candidate[o], baseline[o]) for o in opponents if o in candidate and o in baseline
    }
    if missing := [o for o in opponents if o not in per]:
        raise ValueError(f"Opponents missing from candidate or baseline: {missing}")
    k = len(per)
    diff = sum(p["diff"] for p in per.values()) / k
    se = math.sqrt(sum(p["se"] ** 2 for p in per.values())) / k
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    return dict(
        candidate=candidate_label,
        pooled=dict(
            diff=diff,
            ci95=[lo, hi],
            se=se,
            candidate=sum(p["candidate"] for p in per.values()) / k,
            baseline=sum(p["baseline"] for p in per.values()) / k,
            verdict=verdict(lo, hi),
        ),
        regressions=[o for o, p in per.items() if p["ci95"][1] < 0],
        opponents=per,
    )


def head_to_head(candidate: Outcomes, baseline_label: str) -> JSON | None:
    """Candidate vs the B0 stage itself, when both were in the same roster."""
    games = candidate.get(baseline_label)
    if not games:
        return None
    score, n = sum(games.values()), len(games)
    return dict(opponent=baseline_label, games=n, win_rate=score / n, ci95=list(wilson(score, n)))


# Two-sided 97.5% Student-t quantiles by degrees of freedom (seeds − 1).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def combine_seeds(results: list[JSON]) -> JSON:
    """Across seeds: the verdict uses the spread of per-seed differences (Student t).

    B0's own PPO seeds differ by up to ~4 pp on the same deals, while one seed's deal-level
    CI is ~±0.8 pp, so seed variance dominates and a deal-only CI would overstate certainty.
    `ci95_deals` (seeds treated as fixed) is kept for reference only.
    """
    s = len(results)
    diffs = [r["pooled"]["diff"] for r in results]
    diff = sum(diffs) / s
    deal_se = math.sqrt(sum(r["pooled"]["se"] ** 2 for r in results)) / s
    deals = [diff - 1.96 * deal_se, diff + 1.96 * deal_se]
    if s < 2:
        return dict(
            seeds=s,
            diff=diff,
            ci95=None,
            ci95_deals=deals,
            seed_sd=None,
            verdict="need ≥2 seeds",
        )
    sd = math.sqrt(sum((d - diff) ** 2 for d in diffs) / (s - 1))
    half = T975.get(s - 1, 1.96) * max(sd, deal_se * math.sqrt(s)) / math.sqrt(s)
    lo, hi = diff - half, diff + half
    return dict(
        seeds=s, diff=diff, ci95=[lo, hi], ci95_deals=deals, seed_sd=sd, verdict=verdict(lo, hi)
    )


def _resolve(pattern: str, seed: int) -> Path:
    matches = sorted(glob.glob(pattern.format(seed=seed)))
    if len(matches) != 1:
        raise ValueError(f"{pattern} (seed {seed}) matched {len(matches)} files: {matches}")
    return Path(matches[0])


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}"


def main() -> None:
    """CLI: `reference` exports B0 outcomes; `vs` compares a candidate with them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="Export one agent's per-deal outcomes")
    r.add_argument("--games", type=Path, required=True)
    r.add_argument("--agent", required=True)
    r.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("vs", help="Candidate vs a B0 reference, per seed and pooled")
    v.add_argument("--games", required=True, help="games.jsonl path/glob, {seed} substituted")
    v.add_argument("--candidate", required=True, help="Candidate label, {seed} substituted")
    v.add_argument("--reference", required=True, help="B0 reference JSON, {seed} substituted")
    v.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    v.add_argument(
        "--opponents",
        nargs="+",
        help="Optional subset of arena_v1 verdict opponents (default: all 8)",
    )
    v.add_argument("--out", type=Path, help="Write the full result as JSON")
    a = p.parse_args()
    if a.cmd == "reference":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(reference(a.games, a.agent), indent=1) + "\n")
        print(f"Wrote {a.out}")
        return
    results = []
    for seed in a.seeds:
        games = _resolve(a.games, seed)
        binary = _check_protocol(games)
        label = a.candidate.format(seed=seed)
        ref_path = _resolve(a.reference, seed)
        ref = json.loads(ref_path.read_text())
        if binary != ref.get("binary_sha256"):
            raise SystemExit(
                f"Arena binary differs from the reference's ({ref_path}); deals don't match. "
                "Run the evaluation on Eden with the same build/arena_cpp."
            )
        cand = outcomes(games, label)
        base_opps = tuple(a.opponents) if a.opponents else OPPONENTS
        opponents = tuple(o for o in base_opps if o != ref["agent"])
        res = compare(cand, load_reference(ref_path), label, opponents)
        res["seed"] = seed
        res["head_to_head"] = head_to_head(cand, ref["agent"])
        results.append(res)
        print(f"\nseed {seed}: {label} vs {ref['agent']} (win-rate points, paired 95% CI)")
        for o, x in res["opponents"].items():
            print(
                f"  {o:>24}  {x['candidate']:.3f} vs {x['baseline']:.3f}  "
                f"{_pct(x['diff'])} [{_pct(x['ci95'][0])}, {_pct(x['ci95'][1])}]  n={x['games']}"
            )
        pooled = res["pooled"]
        print(
            f"  {'pooled':>24}  {_pct(pooled['diff'])} "
            f"[{_pct(pooled['ci95'][0])}, {_pct(pooled['ci95'][1])}] → {pooled['verdict']}"
        )
        if h := res["head_to_head"]:
            print(
                f"  {'head-to-head':>24}  {h['win_rate']:.3f} "
                f"[{h['ci95'][0]:.3f}, {h['ci95'][1]:.3f}]  n={h['games']}"
            )
    overall = combine_seeds(results)
    if overall["ci95"] is None:
        print(f"\nall seeds: {_pct(overall['diff'])} → {overall['verdict']}")
    else:
        print(
            f"\nall seeds: {_pct(overall['diff'])} [{_pct(overall['ci95'][0])}, "
            f"{_pct(overall['ci95'][1])}] (t over seeds), seed sd {100 * overall['seed_sd']:.1f}"
            f" → {overall['verdict']}"
        )
    if a.out:
        a.out.write_text(json.dumps(dict(seeds=results, overall=overall), indent=1) + "\n")


if __name__ == "__main__":
    main()
