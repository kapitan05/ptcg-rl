"""Binary PPO rollouts: C++ record layout, JSON-path ordering, compact gather and batching."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from agents.mega_lucario.ppo.binrollout import LEARNER, WIDTH, BinFile, build_index, gather
from agents.mega_lucario.ppo.rollout import DeviceBatcher, batch, select_decisions


def _string(value: str) -> bytes:
    return struct.pack("<H", len(value)) + value.encode()


def write_chunk(
    path: Path, games: list[tuple[int, list[tuple[int, int, int]]]], seats: tuple[bool, bool]
) -> None:
    """Write a rollout_bin.h v1 file. games: (result, [(seat, step, queries)]) in play order."""
    out = bytearray(struct.pack("<4sIIQI", b"PPOB", 1, WIDTH, 1000, len(games)))
    for sampled in seats:
        out += struct.pack("<BdI", sampled, 1.0, 7) + _string(LEARNER if sampled else "rule")
        out += _string("behavior" if sampled else "")
    for game, (result, decisions) in enumerate(games):
        for seat, step, queries in decisions:
            out += b"D" + struct.pack("<IBIdddH", game, seat, step, -0.1 * step, 0.5, 0.2, queries)
            for q in range(queries):
                tokens = 20 + q
                out += struct.pack("<Hh", tokens, 19)
                out += np.full((tokens, WIDTH), game * 1000 + step * 10 + q, "<f4").tobytes()
        out += b"T" + struct.pack("<IbIHH", game, result, 99, 0, 0)
    path.write_bytes(bytes(out))


class BinRolloutContracts(unittest.TestCase):
    """Validate binary rollout parsing against the JSON extraction contract."""

    def test_index_order_rewards_and_gather(self) -> None:
        """Self-play seats split into episodes; zero-query decisions skipped; tokens exact."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.bin"
            games = [(1, [(0, 0, 1), (1, 1, 2), (0, 2, 0), (0, 3, 1), (1, 4, 1)])]
            write_chunk(path, games, (True, True))
            index, report = build_index(
                [BinFile(path, "self-seat0", "chunk-000000")], "behavior", 1.0
            )
            self.assertEqual(report["decisions"], 4)
            self.assertEqual(report["zero_query_decisions"], 1)
            np.testing.assert_array_equal(index["step"], [0, 3, 1, 4])  # seat 0 first, then seat 1
            np.testing.assert_array_equal(index["episode"], [0, 0, 1, 1])
            np.testing.assert_array_equal(index["reward"], [0, -1, 0, 1])
            np.testing.assert_array_equal(index["done"], [False, True, False, True])
            data = gather(index, [path], np.array([2, 0]))
            np.testing.assert_array_equal(data["decision_offsets"], [0, 2, 3])
            np.testing.assert_array_equal(data["sizes"], [20, 21, 20])
            self.assertEqual(float(data["x"][0, 0]), 10.0)  # step 1, query 0
            self.assertEqual(float(data["x"][20, 0]), 11.0)  # step 1, query 1
            self.assertEqual(float(data["x"][-1, 0]), 0.0)  # step 0, query 0
            np.testing.assert_array_equal(data["step"], [1, 0])

    def test_games_sort_like_replay_paths(self) -> None:
        """game-10 precedes game-2, as sorted(rglob('game-*.jsonl')) ordered JSON replays."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.bin"
            write_chunk(path, [(0, [(0, g, 1)]) for g in range(11)], (True, False))
            index, report = build_index(
                [BinFile(path, "iono-seat0", "chunk-000000")], "behavior", 1.0
            )
            self.assertEqual(
                [g["path"][-7:] for g in report["games"][:3]], ["/game-0", "/game-1", "game-10"]
            )
            np.testing.assert_array_equal(index["step"][:3], [0, 1, 10])

    def test_behavior_mismatch_rejected(self) -> None:
        """A chunk sampled from another model must not be trained on."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.bin"
            write_chunk(path, [(0, [(0, 0, 1)])], (True, False))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                build_index([BinFile(path, "g", "chunk-000000")], "other", 1.0)

    def test_device_batcher_and_subset_match_batch(self) -> None:
        """DeviceBatcher on a compact subset builds the same tensors as batch() on the full set."""
        rng = np.random.default_rng(0)
        counts = rng.integers(1, 4, 30)
        sizes = rng.integers(20, 40, int(counts.sum())).astype(np.int32)
        decision_offsets = np.r_[0, np.cumsum(counts)]
        query_offsets = np.r_[0, np.cumsum(sizes)]
        data = dict(
            x=rng.normal(size=(int(query_offsets[-1]), 5)).astype(np.float32),
            sizes=sizes,
            targets=rng.integers(0, 20, len(sizes)).astype(np.int32),
            decision_offsets=decision_offsets,
            query_offsets=query_offsets,
        )
        for key in ("old_logp", "old_value", "old_entropy", "reward", "done", "episode", "step"):
            data[key] = np.arange(30)
        needed = np.array([3, 7, 8, 15, 29])
        local = np.full(30, -1)
        local[needed] = np.arange(len(needed))
        rows = np.array([15, 3, 29])
        expected = batch(data, rows, "cpu")
        got = DeviceBatcher(select_decisions(data, needed), "cpu")(local[rows])
        for key in ("x", "mask", "targets", "owners", "first"):
            np.testing.assert_array_equal(got[key].numpy(), expected[key].numpy(), err_msg=key)
        self.assertEqual(got["count"], expected["count"])


if __name__ == "__main__":
    unittest.main()
