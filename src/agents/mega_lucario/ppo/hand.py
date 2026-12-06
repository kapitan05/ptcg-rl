"""Auxiliary opponent-hand head for PPO: training-only, never used to choose moves or exported.

The head reads the policy's Global-token state (the output of ``model.norm`` at token 0 of a decision's
first query) and predicts, per card kind, whether the opponent holds at least one such card. Its targets are
the Part-1 labels stored in the rollout (``hand`` counts, ``hand_valid`` mask).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.mega_lucario.transformer.scripts.hidden_labels import KINDS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray

WIDTH = 128  # Global-token width of ObservationTransformer


class HandHead(nn.Module):
    """128 -> 64 -> one logit per card kind."""

    def __init__(self, kinds: int = len(KINDS)) -> None:
        """Create the two-layer head."""
        super().__init__()
        self.hidden = nn.Linear(WIDTH, 64)
        self.out = nn.Linear(64, kinds)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return kind logits for Global-token states of shape (n, 128)."""
        return self.out(F.gelu(self.hidden(state)))


class GlobalCapture:
    """Keep the Global-token state of every query of the latest forward pass (gradients preserved)."""

    def __init__(self, norm: nn.Module) -> None:
        """Hook the final LayerNorm of the model."""
        self.states: list[torch.Tensor] = []
        self.handle = norm.register_forward_hook(lambda _m, _i, out: self.states.append(out[:, 0]))

    def first(self, first_query: torch.Tensor) -> torch.Tensor:
        """Return one state per decision (its first query) from the latest forward pass."""
        if len(self.states) != 1:
            raise RuntimeError("Expected exactly one forward pass since clear()")
        return self.states[0][first_query]

    def clear(self) -> None:
        """Forget captured states before the next forward pass."""
        self.states.clear()

    def close(self) -> None:
        """Remove the hook."""
        self.handle.remove()


def hand_targets(
    data: dict[str, NDArray[Any]], rows: Sequence[int] | NDArray[np.integer[Any]], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (presence targets (n, kinds) in {0, 1}, validity mask (n,)) for the given decisions."""
    rows = np.asarray(rows)
    target = torch.as_tensor(data["hand"][rows] > 0, device=device, dtype=torch.float32)
    valid = torch.as_tensor(data["hand_valid"][rows], device=device, dtype=torch.float32)
    return target, valid


def hand_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy over valid decisions (zero when none is valid)."""
    per_decision = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(-1)
    return (per_decision * valid).sum() / valid.sum().clamp_min(1.0)


def init_output_bias(
    head: HandHead, data: dict[str, NDArray[Any]], rows: NDArray[np.integer[Any]]
) -> None:
    """Start the head at each kind's base rate so training only has to learn what beats the average."""
    valid = data["hand_valid"][rows]
    rate = (data["hand"][rows][valid] > 0).mean(0).clip(1e-3, 1 - 1e-3)
    with torch.no_grad():
        head.out.bias.copy_(torch.as_tensor(np.log(rate / (1 - rate)), dtype=torch.float32))


def check_hand_data(data: dict[str, NDArray[Any]], decisions: int) -> None:
    """Fail explicitly when a rollout lacks well-formed hand labels."""
    if "hand" not in data or "hand_valid" not in data:
        raise ValueError("hand_coefficient > 0 needs a rollout collected with hand labels")
    if data["hand"].shape != (decisions, len(KINDS)) or data["hand_valid"].shape != (decisions,):
        raise ValueError("Invalid hand label shapes")
    if data["hand_valid"].dtype != np.bool_ or np.any(data["hand"] < 0):
        raise ValueError("Invalid hand labels")
