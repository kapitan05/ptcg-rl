"""Collect the training trajectories of the game-memory agent and its control into one CSV.

    PYTHONPATH=src python reports/history/collect_curves.py --out results/history_compare/curves.csv

Run on the machine that holds `runs/`; run it again whenever more cycles have finished. "cycle" is the
number of PPO cycles after B0 PPO that the measured policy had. Rows by `kind`:
  train   win rate in the 5,000 training games of a cycle: sampled moves, training opponents without
          self-play, equal weight per opponent and seat; available for every cycle
  arena   win rate per arena_v1 opponent and "pooled": greedy moves, 2,000 games per opponent
  paired  memory minus control, pooled, percentage points with the 95% interval over seeds
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from ptcg_exp.compare import (
    OPPONENTS,
    Outcomes,
    _check_protocol,
    combine_seeds,
    compare,
    load_reference,
    outcomes,
)

SEEDS = (0, 1, 2)
# Arm -> chained runs: (cycles before the run, run, config hash, rated cycle index -> label suffix)
MIDDLE = {5: "_c5", 11: "_c11", 17: "_c17", 23: "_c23", 29: ""}
CONT = {9: "_c9", 19: "_c19", 29: ""}
LAST = {19: "_c19", 39: ""}
ARMS = {
    "memory": [
        (0, "K-history_30", "535e632a", MIDDLE),
        (30, "K-history_30_cont", "7b53898b", CONT),
        (60, "K-history_100", "28ffd4eb", LAST),
    ],
    "control": [
        (0, "B0-b0_ppo_control_30", "ac365c48", MIDDLE),
        (30, "B0-b0_ppo_control_30_cont", "3dc1acfe", CONT),
        (60, "B0-b0_ppo_control_100", "efa56806", LAST),
    ],
}
# Control evaluations replayed with the rebuilt arena (control_eval.sh and its first version).
REPLAYS = ("results/history_compare/{run}-s{s}", "results/history_compare/control_s{s}")
Row = list[object]


def ratings_dir(run: str, digest: str, seed: int) -> Path | None:
    """Finished arena_v1 evaluation of a run, preferring the replay with the current arena."""
    paths = [Path(REPLAYS[0].format(run=run, s=seed))]
    if run == "B0-b0_ppo_control_30":
        paths.append(Path(REPLAYS[1].format(s=seed)))
    paths.append(Path(f"runs/{run}-s{seed}-{digest}/eval/ratings"))
    return next((p for p in paths if (p / "ratings.json").exists()), None)


def training_rows(arm: str) -> list[Row]:
    """One row per seed and cycle from the health report of that cycle's rollout."""
    rows: list[Row] = []
    for before, run, digest, _ in ARMS[arm]:
        for seed in SEEDS:
            for path in sorted(
                Path(f"runs/{run}-s{seed}-{digest}/ppo").glob("cycle-*/health.json")
            ):
                checks = {c["check"]: c["value"] for c in json.loads(path.read_text())["checks"]}
                rates = checks["win_rate_per_opponent_seat"]
                mean = fmean(v for k, v in rates.items() if not k.startswith("self/"))
                # The rollout is played before the update, so cycle-000 measures the start.
                cycle = before + int(path.parent.name.split("-")[1])
                rows.append(["train", arm, seed, cycle, "training_mix", f"{mean:.5f}", "", ""])
    return rows


def arena(arm: str, binaries: set[str | None]) -> dict[int, dict[int, Outcomes]]:
    """Per-deal outcomes by cycle and seed for every finished evaluation."""
    found: dict[int, dict[int, Outcomes]] = {}
    for before, run, digest, rated in ARMS[arm]:
        for seed in SEEDS:
            directory = ratings_dir(run, digest, seed)
            if directory is None:
                continue
            binaries.add(_check_protocol(directory / "games.jsonl"))
            for index, suffix in rated.items():
                label = f"{run.split('-', 1)[1]}_s{seed}_ppo{suffix}"
                games = outcomes(directory / "games.jsonl", label)
                found.setdefault(before + index + 1, {})[seed] = games
    return found


def main() -> None:
    """Write all rows and print how many checkpoints were found."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows: list[Row] = []
    binaries: set[str | None] = set()
    results = {arm: arena(arm, binaries) for arm in ARMS}
    if len(binaries) > 1:
        raise SystemExit(f"Evaluations from different arena builds: {binaries}")
    start = {s: load_reference(Path(f"reports/baseline/b0/ppo_s{s}.json")) for s in SEEDS}
    for arm, by_cycle in results.items():
        rows += training_rows(arm)
        for cycle, by_seed in sorted({0: start, **by_cycle}.items()):
            for seed, games in sorted(by_seed.items()):
                rates = {o: fmean(games[o].values()) for o in OPPONENTS}
                rates["pooled"] = fmean(rates.values())
                rows += [
                    ["arena", arm, seed, cycle, o, f"{r:.5f}", "", ""] for o, r in rates.items()
                ]
    for cycle in sorted(set(results["memory"]) & set(results["control"])):
        new, old = results["memory"][cycle], results["control"][cycle]
        if set(new) == set(old) == set(SEEDS):
            total = combine_seeds([compare(new[s], old[s], f"s{s}") for s in SEEDS])
            values = [f"{100 * x:.3f}" for x in (total["diff"], *total["ci95"])]
            rows.append(["paired", "memory-control", "all", cycle, "pooled", *values])
            print(f"cycle {cycle:3d}: {values[0]} [{values[1]}, {values[2]}]")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "arm", "seed", "cycle", "opponent", "value", "ci95_lo", "ci95_hi"])
        writer.writerows(rows)
    for arm in ARMS:
        last = max((int(str(r[3])) for r in rows if r[0] == "train" and r[1] == arm), default=None)
        print(f"{arm}: training up to cycle {last}, rated cycles {sorted(results[arm])}")
    print(f"Wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
