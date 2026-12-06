"""Hand-probe contracts: game numbering, label join, AUC, and that the probe finds signal but not noise."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from agents.mega_lucario.ppo.scripts.hand_probe import (
    auc,
    fit_probe,
    game_index,
    global_states,
    join_labels,
    replay_key,
)
from agents.mega_lucario.transformer.model import ObservationTransformer


class HandProbe(unittest.TestCase):
    """Validate probe helpers."""

    def test_games_are_numbered_by_digest_change_and_joined_in_path_order(self) -> None:
        """Self-play gives two episodes with one digest; the k-th game maps to the k-th sorted file."""
        meta = [
            {"game": "a", "seat": 0, "step": 2},
            {"game": "a", "seat": 1, "step": 3},  # second episode of the same game
            {"game": "b", "seat": 0, "step": 1},
        ]
        games = game_index(meta)
        self.assertEqual(games.tolist(), [0, 0, 1])
        files = [Path("r/x-seat0/chunk-0/game-0.jsonl"), Path("r/x-seat1/chunk-0/game-0.jsonl")]
        labels = {
            (replay_key(files[0]), 0, 2): ((1, 0), "iono"),
            (replay_key(files[0]), 1, 3): ((0, 2), "iono"),
            (replay_key(files[1]), 0, 9): ((5, 5), "dragapult"),  # no such decision: ignored
        }
        keep, counts, opponents = join_labels(meta, games, files, labels)
        self.assertEqual(keep.tolist(), [0, 1])
        self.assertEqual(counts.tolist(), [[1, 0], [0, 2]])
        self.assertEqual(opponents.tolist(), ["iono", "iono"])
        with self.assertRaises(ValueError):
            join_labels(meta, games, files[:1], labels)

    def test_auc(self) -> None:
        """Perfect ranking is 1, reversed is 0, and one-class input is NaN."""
        y = np.array([0, 0, 1, 1], dtype=bool)
        self.assertEqual(auc(np.array([0.1, 0.2, 0.8, 0.9]), y), 1.0)
        self.assertEqual(auc(np.array([0.9, 0.8, 0.2, 0.1]), y), 0.0)
        self.assertTrue(np.isnan(auc(np.array([0.1, 0.2]), np.array([True, True]))))

    def test_probe_finds_signal_and_not_noise(self) -> None:
        """Kind 0 depends on feature 0 (large gain, AUC>0.9); kind 1 is random (no gain)."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(6000, 16)).astype(np.float32)
        y = np.stack([x[:, 0] > 0.3, rng.random(6000) < 0.4], axis=1)
        report = fit_probe(
            x[:4000], y[:4000], x[4000:], y[4000:], epochs=100, names=("signal", "noise")
        )
        first, second = report["signal"], report["noise"]
        self.assertGreater(first["logloss_gain"], 0.2)
        self.assertGreater(first["auc"], 0.9)
        self.assertLess(abs(second["logloss_gain"]), 0.01)
        self.assertAlmostEqual(second["auc"], 0.5, delta=0.06)

    def test_group_baseline_absorbs_what_the_group_explains(self) -> None:
        """y depends only on the group: the probe beats the global rate but not the per-group rate."""
        rng = np.random.default_rng(0)
        group = rng.integers(0, 3, 6000)
        x = np.eye(3, dtype=np.float32)[group] + 0.01 * rng.normal(size=(6000, 3)).astype(
            np.float32
        )
        y = rng.random((6000, 1)) < np.array([0.1, 0.5, 0.9])[group][:, None]
        report = fit_probe(
            x[:4000],
            y[:4000],
            x[4000:],
            y[4000:],
            epochs=100,
            names=("k",),
            group_train=group[:4000],
            group_val=group[4000:],
        )["k"]
        self.assertGreater(report["logloss_gain"], 0.15)
        self.assertLess(abs(report["gain_over_group"]), 0.02)
        self.assertGreater(report["group_base_auc"], 0.75)

    def test_global_state_is_the_global_row_of_the_final_norm(self) -> None:
        """Hooked states match a manual forward on the same padded tokens; the model is left unhooked."""
        torch.manual_seed(0)
        model = ObservationTransformer(198).eval()
        rng = np.random.default_rng(1)
        sizes = np.array([25, 30])
        x = np.zeros((int(sizes.sum()), 198), dtype=np.float32)
        x[:, 0] = 1.0  # every token valid
        x[:, 1] = 2.0  # zone tokens (kind index 2) keep all stems defined
        x[:, 6:102] = rng.normal(size=(len(x), 96))
        x[0, 1] = x[25, 1] = 0.0  # Global rows
        data = {
            "x": x,
            "sizes": sizes,
            "query_offsets": np.r_[0, np.cumsum(sizes)],
            "decision_offsets": np.array([0, 1, 2]),
        }
        states = global_states(model, data, np.array([0, 1]), batch_size=2)
        self.assertEqual(states.shape, (2, 128))
        self.assertEqual(len(model.norm._forward_hooks), 0)
        # per-decision (unpadded) forward gives the same Global state as the padded batch
        for i, n in enumerate(sizes):
            single = {**data, "decision_offsets": np.array([i, i + 1])}
            one = global_states(model, single, np.array([0]), batch_size=1)
            np.testing.assert_allclose(one[0], states[i], atol=1e-5)
            self.assertEqual(n, data["sizes"][i])


if __name__ == "__main__":
    unittest.main()
