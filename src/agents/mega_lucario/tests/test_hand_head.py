"""Auxiliary hand head: targets and masking, gradient path into the trunk, and rollout label contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from agents.mega_lucario.ppo.hand import (
    GlobalCapture,
    HandHead,
    check_hand_data,
    hand_loss,
    hand_targets,
    init_output_bias,
)
from agents.mega_lucario.transformer.model import ObservationTransformer
from agents.mega_lucario.transformer.scripts.hidden_labels import KINDS


def tokens(batch: int, width: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Return valid random tokens: row 0 is the Global token, the rest are Zone tokens."""
    x = torch.zeros(batch, width, 198)
    x[:, :, 0] = 1.0
    x[:, :, 1] = 2.0
    x[:, 0, 1] = 0.0
    x[:, :, 6:102] = torch.randn(batch, width, 96)
    return x, torch.ones(batch, width, dtype=torch.bool)


class HandHeadContracts(unittest.TestCase):
    """Validate the opponent-hand auxiliary head."""

    def test_targets_are_presence_and_loss_ignores_unlabelled_decisions(self) -> None:
        """Counts become 0/1 presence; a decision without a label contributes nothing."""
        hand = np.zeros((3, len(KINDS)), dtype=np.int8)
        hand[0, 0], hand[0, 4], hand[1, 2] = 3, 1, 2
        data = {"hand": hand, "hand_valid": np.array([True, True, False])}
        target, valid = hand_targets(data, [0, 1, 2], "cpu")
        self.assertEqual(target[0].tolist(), [1, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(valid.tolist(), [1.0, 1.0, 0.0])
        logits = torch.zeros(3, len(KINDS))
        self.assertAlmostEqual(float(hand_loss(logits, target, valid)), float(np.log(2)), places=5)
        self.assertEqual(float(hand_loss(logits, target, torch.zeros(3))), 0.0)

    def test_gradient_reaches_the_trunk_and_the_hook_is_removable(self) -> None:
        """The hand loss must change trunk weights (that is the point) and leave no hook behind."""
        torch.manual_seed(0)
        model = ObservationTransformer(198).train()
        head = HandHead()
        capture = GlobalCapture(model.norm)
        x, mask = tokens(4)
        model.forward_details(x, mask)
        states = capture.first(torch.tensor([0, 2]))
        self.assertEqual(states.shape, (2, 128))
        target = torch.ones(2, len(KINDS))
        hand_loss(head(states), target, torch.ones(2)).backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.blocks.parameters())
        )
        self.assertTrue(head.out.weight.grad.abs().sum() > 0)
        with self.assertRaises(RuntimeError):  # two forward passes without clear()
            model.forward_details(x, mask)
            capture.first(torch.tensor([0]))
        capture.clear()
        capture.close()
        self.assertEqual(len(model.norm._forward_hooks), 0)

    def test_head_starts_at_the_base_rate_of_each_kind(self) -> None:
        """A fresh head must output each kind's average presence before any training."""
        rng = np.random.default_rng(0)
        hand = (rng.random((4000, len(KINDS))) < np.linspace(0.1, 0.9, len(KINDS))).astype(np.int8)
        data = {"hand": hand, "hand_valid": rng.random(4000) < 0.9}
        head = HandHead()
        init_output_bias(head, data, np.arange(4000))
        with torch.no_grad():
            head.hidden.weight.zero_()
            head.hidden.bias.zero_()
            probability = torch.sigmoid(head(torch.randn(3, 128))).mean(0).numpy()
        expected = (hand[data["hand_valid"]] > 0).mean(0)
        np.testing.assert_allclose(probability, expected, atol=1e-3)

    def test_head_parameters_are_outside_the_exported_state_dict(self) -> None:
        """The head is a separate module, so the model checkpoint keeps its exact parameter count."""
        model = ObservationTransformer(198)
        total = sum(p.numel() for p in model.parameters())
        HandHead()
        self.assertEqual(total, sum(p.numel() for p in model.parameters()))
        self.assertFalse(any(k.startswith(("hidden", "out.")) for k in model.state_dict()))

    def test_rollout_without_or_with_malformed_labels_is_rejected(self) -> None:
        """hand_coefficient > 0 must fail explicitly on a rollout collected without labels."""
        good = {
            "hand": np.zeros((5, len(KINDS)), dtype=np.int8),
            "hand_valid": np.ones(5, dtype=bool),
        }
        check_hand_data(good, 5)
        with self.assertRaises(ValueError):
            check_hand_data({}, 5)
        with self.assertRaises(ValueError):
            check_hand_data(good, 6)
        with self.assertRaises(ValueError):
            check_hand_data({**good, "hand_valid": np.ones(5)}, 5)


if __name__ == "__main__":
    unittest.main()
