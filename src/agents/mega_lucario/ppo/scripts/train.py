"""One epoch of clipped PPO from the exact behavior checkpoint and complete rollouts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse

from agents.mega_lucario.ppo.scripts.collect import (
    CONTRACT_ID,
    DECK_COUNTS,
    DEFAULTS,
    NAMES,
    ROOT,
    load_checkpoint,
)
from agents.mega_lucario.ppo.train import train

if TYPE_CHECKING:
    from typing import Any


def add_training_args(p: argparse.ArgumentParser) -> None:
    """Register PPO optimization and device options on the command parser."""
    for name in (
        "learning_rate",
        "gamma",
        "gae_lambda",
        "clip",
        "value_clip",
        "value_coefficient",
        "entropy_coefficient",
        "weight_decay",
        "max_grad_norm",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=DEFAULTS[name])
    for name in ("batch_size", "updates", "holdout_decisions", "micro_batch_size"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=DEFAULTS[name])
    p.add_argument("--audit-threads", type=int, default=1)
    p.add_argument(
        "--hand-coefficient",
        type=float,
        default=0.0,
        help="Weight of the auxiliary opponent-hand loss (0=off; needs a rollout with hand labels)",
    )
    p.add_argument(
        "--hand-learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate of the auxiliary hand head (a fresh head, unlike the pretrained policy)",
    )
    p.add_argument(
        "--reaudit",
        action="store_true",
        help="Recompute the behavior audit on all decisions instead of reusing the rollout's",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--cpu-threads", type=int, default=1, help="Torch threads when --device cpu")
    p.add_argument("--kl-target", type=float, default=DEFAULTS["kl_target"])
    p.add_argument(
        "--kl-early-stop",
        type=float,
        default=0.0,
        help="Stop the epoch when an update's approx KL exceeds this multiple of kl_target (0=off)",
    )


def training_config(a: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Merge parsed optimization options with the fixed rollout training contract."""
    result = {
        k: getattr(a, k)
        for k in (
            "learning_rate",
            "gamma",
            "gae_lambda",
            "clip",
            "value_clip",
            "value_coefficient",
            "entropy_coefficient",
            "weight_decay",
            "max_grad_norm",
            "batch_size",
            "updates",
            "holdout_decisions",
            "micro_batch_size",
            "device",
            "cpu_threads",
            "audit_threads",
            "reaudit",
            "kl_target",
            "kl_early_stop",
        )
    }
    if a.hand_coefficient:  # absent when off, so existing run configs and hashes are unchanged
        result["hand_coefficient"] = a.hand_coefficient
        result["hand_learning_rate"] = a.hand_learning_rate
    result.update(
        seed=seed,
        epochs=1,
        advantage_normalization="training decisions only, population std",
        value_target="GAE return",
        value_loss="51-bin interpolated cross entropy + clipped expectation MSE",
        entropy="sum along sampled prefix path",
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "rollout-dir", "output-dir"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--seed", type=int, default=204)
    add_training_args(p)
    a = p.parse_args()
    model, payload = load_checkpoint(a.checkpoint, CONTRACT_ID, DECK_COUNTS, NAMES)
    train(model, payload, a.checkpoint, a.rollout_dir, a.output_dir, training_config(a, a.seed))
