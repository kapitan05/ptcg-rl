"""Code-change gate: binary rollout == JSON replay extraction, and full behavior audit passes.

Run after changing PPO features, the Transformer, export or C++ inference (not every cycle):
plays a small seeded rollout writing BOTH the binary chunks and JSON replays, then checks
1. the JSON path (`extract.py`): Python re-tokenization matches the C++ features (2e-6) and
   the autoregressive prefix/options/target contract;
2. binary arrays == JSON-extracted arrays (scalars, targets, offsets exact; tokens 2e-6);
3. fp64 PyTorch recomputation of every decision's logp/value/entropy matches C++ (2e-5).
Exit status is nonzero on any mismatch; the report goes to <output>/parity.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
import time
from typing import TYPE_CHECKING

import numpy as np

from agents.mega_lucario.ppo.binrollout import gather
from agents.mega_lucario.ppo.extract import extract
from agents.mega_lucario.ppo.scripts.collect import DEFAULTS, collect
from agents.mega_lucario.replay import sha256
from agents.mega_lucario.transformer.formats import checkpoint_agent

if TYPE_CHECKING:
    from typing import Any

EXACT = (
    "sizes",
    "targets",
    "decision_offsets",
    "query_offsets",
    "old_logp",
    "old_value",
    "old_entropy",
    "reward",
    "done",
    "episode",
    "step",
)


def parity(
    checkpoint: Path,
    gbdt_model: Path,
    output: Path,
    binary: Path,
    games: int = 48,
    workers: int = 4,
    seed: int = 202690000,
    sample_seed: int = 202695000,
) -> dict[str, Any]:
    """Collect once with both outputs and compare the two decision pipelines."""
    started = time.monotonic()
    manifest = collect(
        checkpoint,
        output / "rollout",
        binary,
        gbdt_model,
        seed=seed,
        sample_seed=sample_seed,
        temperature=DEFAULTS["temperature"],
        workers=workers,
        games=games,
        extract_workers=workers,
        rollout_chunk_games=max(2, games // (2 * len(DEFAULTS["opponents"]))),
        audit_threads=workers,
        audit_decisions=0,
        json_replays=True,
    )
    with np.load(output / "rollout/index.npz", allow_pickle=False) as arrays:
        index = {k: arrays[k] for k in arrays.files}
    binary_data = gather(
        index,
        [Path(f["path"]) for f in manifest["bin_files"]],
        np.arange(manifest["decisions"]),
    )
    json_data, json_manifest = extract(
        output / "rollout/replays",
        output / "json_extract",
        sha256(checkpoint),
        DEFAULTS["temperature"],
        workers,
        checkpoint_agent(checkpoint),
    )
    checks: dict[str, Any] = {}
    for key in EXACT:
        a, b = json_data[key], binary_data[key]
        checks[key] = bool(a.shape == b.shape and np.array_equal(a, b))
    same_shape = json_data["x"].shape == binary_data["x"].shape
    diff = float(np.max(np.abs(json_data["x"] - binary_data["x"]))) if same_shape else None
    checks["x"] = bool(
        same_shape and np.allclose(json_data["x"], binary_data["x"], atol=2e-6, rtol=2e-6)
    )
    for key in ("decisions", "queries", "rows", "zero_query_decisions"):
        checks[f"manifest_{key}"] = manifest[key] == json_manifest[key]
    audit = manifest["audit"]
    checks["full_audit"] = bool(
        not audit["sampled"]
        and audit["decisions"] == manifest["decisions"]
        and max(audit["max_abs_errors"].values()) <= audit["atol"]
    )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        x_max_abs_diff=diff,
        decisions=manifest["decisions"],
        queries=manifest["queries"],
        games=games,
        audit=audit,
        checkpoint_sha256=sha256(checkpoint),
        binary_sha256=sha256(binary),
        seconds=time.monotonic() - started,
    )
    (output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gbdt-model", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--binary", type=Path, default=ROOT / "build/arena_cpp")
    p.add_argument("--games", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    result = parity(a.checkpoint, a.gbdt_model, a.output_dir, a.binary, a.games, a.workers)
    print(json.dumps(dict(passed=result["passed"], checks=result["checks"]), indent=2))
    sys.exit(0 if result["passed"] else 1)
