"""Run `ptcg_exp.compare vs` for every checkpoint and seed and write ONE CSV (run on Eden, repo root).

    python3 reports/hand_head/collect_results.py [CYCLE ...]

With cycles given (for example `80 100`), only those checkpoints are compared again and every other row of
the existing CSV is kept. Needs the finished runs of the chosen checkpoints (K-hand_head_30,
B0-b0_ppo_control_30 and their *_cont and *_100 runs). Uses srun for the
numpy-based compare. Output: reports/hand_head/all_results.csv (checkpoint_cycles, seed, opponent, ...).
"""

from __future__ import annotations

import csv
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

OUT = Path("reports/hand_head")
# (checkpoint cycle, candidate run prefix, candidate agent stem+suffix, control run prefix, control agent stem+suffix)
K, B = "K-hand_head_30", "B0-b0_ppo_control_30"
KC, BC = "K-hand_head_30_cont", "B0-b0_ppo_control_30_cont"
KL, BL = "K-hand_head_100", "B0-b0_ppo_control_100"
CHECKPOINTS = [
    (6, K, "hand_head_30_s{s}_ppo_c5", B, "b0_ppo_control_30_s{s}_ppo_c5"),
    (12, K, "hand_head_30_s{s}_ppo_c11", B, "b0_ppo_control_30_s{s}_ppo_c11"),
    (18, K, "hand_head_30_s{s}_ppo_c17", B, "b0_ppo_control_30_s{s}_ppo_c17"),
    (24, K, "hand_head_30_s{s}_ppo_c23", B, "b0_ppo_control_30_s{s}_ppo_c23"),
    (30, K, "hand_head_30_s{s}_ppo", B, "b0_ppo_control_30_s{s}_ppo"),
    (40, KC, "hand_head_30_cont_s{s}_ppo_c9", BC, "b0_ppo_control_30_cont_s{s}_ppo_c9"),
    (50, KC, "hand_head_30_cont_s{s}_ppo_c19", BC, "b0_ppo_control_30_cont_s{s}_ppo_c19"),
    (60, KC, "hand_head_30_cont_s{s}_ppo", BC, "b0_ppo_control_30_cont_s{s}_ppo"),
    (80, KL, "hand_head_100_s{s}_ppo_c19", BL, "b0_ppo_control_100_s{s}_ppo_c19"),
    (100, KL, "hand_head_100_s{s}_ppo", BL, "b0_ppo_control_100_s{s}_ppo"),
]
ENV = {**os.environ, "PYTHONPATH": "src"}
CMD = ["srun", "-A", "mi2lab-normal", "-p", "short", ".venv/bin/python", "-m", "ptcg_exp.compare"]
NUM = r"([+-]?[0-9.]+)"
HEADER = re.compile(r"^seed (\d+):")
ROW = re.compile(rf"^\s*(\w+)\s+([0-9.]+) vs ([0-9.]+)\s+{NUM} \[{NUM}, {NUM}\]\s+n=(\d+)")
POOLED = re.compile(rf"^\s*pooled\s+{NUM} \[{NUM}, {NUM}\]")
ALL = re.compile(rf"^all seeds: {NUM} \[{NUM}, {NUM}\].*seed sd ([0-9.]+)")


def run(*args: str) -> str:
    """Run one `ptcg_exp.compare` subcommand under srun and return its stdout."""
    done = subprocess.run([*CMD, *args], env=ENV, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"FAILED: {' '.join(args)}\n{done.stderr[-800:]}")
    return done.stdout


wanted = {int(x) for x in sys.argv[1:]} or {c[0] for c in CHECKPOINTS}
if unknown := wanted - {c[0] for c in CHECKPOINTS}:
    raise SystemExit(f"Unknown checkpoints: {sorted(unknown)}")
rows: list[list[object]] = []
if (OUT / "all_results.csv").exists():
    with open(OUT / "all_results.csv") as f:
        rows = [[int(r[0]), *r[1:]] for r in list(csv.reader(f))[1:] if int(r[0]) not in wanted]
for cycles, cand_run, cand_agent, ctrl_run, ctrl_agent in CHECKPOINTS:
    if cycles not in wanted:
        continue
    for s in (0, 1, 2):
        games = glob.glob(f"runs/{ctrl_run}-s{s}-*/eval/ratings/games.jsonl")
        assert len(games) == 1, (ctrl_run, s, games)
        run(
            "reference",
            "--games",
            games[0],
            "--agent",
            ctrl_agent.format(s=s),
            "--out",
            str(OUT / f"ref_{cycles}_s{s}.json"),
        )
    text = run(
        "vs",
        "--games",
        f"runs/{cand_run}-s{{seed}}-*/eval/ratings/games.jsonl",
        "--candidate",
        cand_agent.replace("{s}", "{seed}"),
        "--reference",
        str(OUT / f"ref_{cycles}_s{{seed}}.json"),
        "--seeds",
        "0",
        "1",
        "2",
    )
    seed = None
    for line in text.splitlines():
        if m := HEADER.match(line):
            seed = int(m[1])
        elif m := ROW.match(line):
            rows.append([cycles, seed, m[1], m[2], m[3], m[4], m[5], m[6], "deal-level"])
        elif m := POOLED.match(line):
            rows.append([cycles, seed, "pooled", "", "", m[1], m[2], m[3], "deal-level"])
        elif m := ALL.match(line):
            rows.append(
                [
                    cycles,
                    "all",
                    "pooled",
                    "",
                    "",
                    m[1],
                    m[2],
                    m[3],
                    f"t over seeds (seed sd {m[4]})",
                ]
            )
    print(f"checkpoint {cycles}: done", flush=True)

rows.sort(key=lambda r: int(str(r[0])))  # stable: keeps the seed and opponent order
with open(OUT / "all_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "checkpoint_cycles",
            "seed",
            "opponent",
            "candidate_win_rate",
            "control_win_rate",
            "diff_pp",
            "ci95_lo",
            "ci95_hi",
            "ci_type",
        ]
    )
    w.writerows(rows)
print(f"{len(rows)} rows -> {OUT / 'all_results.csv'}")
print("checkpoint seed diff lo hi (pooled only)")
for r in rows:
    if r[2] == "pooled":
        print(*[r[0], r[1], r[5], r[6], r[7]])
