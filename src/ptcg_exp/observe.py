"""Live observability & summary CLI for PPO runs (`runs/` or `reports/runs/`).

    PYTHONPATH=src uv run python -m ptcg_exp.observe --runs-dir runs --prefix C-ppo_

Summarizes every matching run directory: cycles completed, pass/warn/fail counts, latest
health/critic metrics (KL, EV, ECE, entropy), shaping telemetry (`shaping/*`), per-opponent
rollout win rates (`opp_winrate/*`), mean cycle time, and `eval` BT / pooled status.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ptcg_exp.cycle_metrics import cycle_metrics
from ptcg_exp.tracking import ROOT


def summarize_run(run_dir: Path) -> dict[str, Any]:
    """Read manifest, per-cycle metrics/health, and optional eval summary for one run."""
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    ppo_dir = run_dir / "ppo"
    cycles = sorted(ppo_dir.glob("cycle-*")) if ppo_dir.is_dir() else []
    done_cycles = [c for c in cycles if (c / "health.json").exists()]
    statuses = {"pass": 0, "warn": 0, "fail": 0}
    latest: dict[str, float] = {}
    cycle_times: list[float] = []
    for c in done_cycles:
        h = json.loads((c / "health.json").read_text())
        s = str(h.get("status", ""))
        if s in statuses:
            statuses[s] += 1
        m = cycle_metrics(c)
        latest = m
    cycles_json = ppo_dir / "cycles.json"
    if cycles_json.exists():
        for entry in json.loads(cycles_json.read_text()):
            total = (entry.get("timings") or {}).get("total")
            if isinstance(total, int | float):
                cycle_times.append(float(total))
    eval_summary = run_dir / "eval/summary.json"
    eval_top: list[dict[str, Any]] = []
    if eval_summary.exists():
        ratings = json.loads(eval_summary.read_text()).get("ratings", [])
        eval_top = [
            dict(agent=r["agent"], mu=round(float(r["mu"]), 1), lcb=round(float(r["lcb"]), 1))
            for r in ratings[:5]
        ]
    opp_rates = {
        k.split("/", 1)[1]: round(v, 3)
        for k, v in sorted(latest.items())
        if k.startswith("opp_winrate/")
    }
    shaping = {
        k.split("/", 1)[1]: round(v, 4)
        for k, v in sorted(latest.items())
        if k.startswith("shaping/")
    }
    cfg = manifest.get("config") or {}
    target_cycles = ((cfg.get("stages") or {}).get("ppo") or {}).get("cycles")
    return dict(
        run=run_dir.name,
        git_sha=(manifest.get("git") or {}).get("sha", "")[:7],
        git_dirty=(manifest.get("git") or {}).get("dirty"),
        cycles_done=len(done_cycles),
        cycles_target=target_cycles,
        health=statuses,
        mean_cycle_sec=round(sum(cycle_times) / len(cycle_times), 1) if cycle_times else None,
        latest_kl=round(latest["heldout/heldout_global_approximate_kl"], 5)
        if "heldout/heldout_global_approximate_kl" in latest
        else None,
        latest_ev=round(latest["health/explained_variance_after"], 4)
        if "health/explained_variance_after" in latest
        else None,
        latest_ece=round(latest["health/value_calibration_ece"], 4)
        if "health/value_calibration_ece" in latest
        else None,
        latest_entropy=round(latest["train/entropy"], 4) if "train/entropy" in latest else None,
        opp_winrate=opp_rates,
        shaping=shaping,
        eval_done=eval_summary.exists(),
        eval_top=eval_top,
    )


def main() -> None:
    """Print compact observability summaries for matching runs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--prefix", default="")
    p.add_argument("--json", action="store_true", dest="as_json")
    a = p.parse_args()
    dirs = (
        sorted(d for d in a.runs_dir.iterdir() if d.is_dir() and d.name.startswith(a.prefix))
        if a.runs_dir.is_dir()
        else []
    )
    rows = [summarize_run(d) for d in dirs]
    if a.as_json:
        print(json.dumps(rows, indent=2))
        return
    if not rows:
        print(f"No runs matching prefix={a.prefix!r} under {a.runs_dir}")
        return
    for r in rows:
        h = r["health"]
        c_str = f"{r['cycles_done']}/{r['cycles_target'] or '?'}"
        t_str = f"{r['mean_cycle_sec']}s/c" if r["mean_cycle_sec"] is not None else "n/a"
        print(
            f"{r['run']:<38} cycles={c_str:<7} health={h['pass']}p/{h['warn']}w/{h['fail']}f "
            f"kl={r['latest_kl']} ev={r['latest_ev']} ece={r['latest_ece']} "
            f"H={r['latest_entropy']} {t_str} eval={'DONE' if r['eval_done'] else 'pending'}"
        )
        if r["opp_winrate"]:
            print("   opp_winrate:", " ".join(f"{k}={v:.3f}" for k, v in r["opp_winrate"].items()))
        if r["shaping"]:
            keys = (
                "mean_prizes_taken_win",
                "mean_prizes_taken_loss",
                "nonzero_intermediate_fraction",
            )
            parts = [f"{k}={r['shaping'][k]}" for k in keys if k in r["shaping"]]
            if parts:
                print("   shaping:    ", " ".join(parts))
        if r["eval_top"]:
            top = ", ".join(f"{e['agent']}={e['mu']}" for e in r["eval_top"][:3])
            print(f"   eval_top:    {top}")


if __name__ == "__main__":
    main()
