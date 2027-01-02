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
from agents.mega_lucario.ppo.binrollout import (
    LEARNER,
    MY_PRIZE_COLUMN,
    WIDTH,
    BinFile,
    build_index,
    decode_prizes,
    gather,
    shape_episode_rewards,
)
from agents.mega_lucario.ppo.rollout import DeviceBatcher, batch, compute_gae, select_decisions
from agents.mega_lucario.ppo.scripts.collect import deck_for_agent
from agents.mega_lucario.ppo.train import load_binary_rollout
from agents.mega_lucario.transformer.scripts.hidden_labels import KINDS


def _string(value: str) -> bytes:
    return struct.pack("<H", len(value)) + value.encode()


def write_chunk(
    path: Path,
    games: list[tuple[int, list[tuple[int, int, int]]]],
    seats: tuple[bool, bool],
    prizes: dict[tuple[int, int, int], int] | None = None,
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
                arr = np.full((tokens, WIDTH), game * 1000 + step * 10 + q, "<f4")
                if prizes is not None and (game, seat, step) in prizes:
                    arr[0, MY_PRIZE_COLUMN] = np.float32(np.log1p(prizes[(game, seat, step)]))
                out += arr.tobytes()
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

    def test_hand_labels_are_the_next_opponent_hand(self) -> None:
        """Label = opponent hand at its next decision; none after its last decision."""
        cards = [
            dict(cardId=1, cardType=0, evolutionType=1, ex=False, megaEx=False),
            dict(cardId=2, cardType=3, evolutionType=0, ex=False, megaEx=False),
        ]
        hands = [(0, 0, [1]), (1, 1, [2, 2, 1]), (0, 2, [1]), (1, 3, [2]), (0, 4, [1])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.bin"
            write_chunk(path, [(0, [(0, 0, 1), (0, 2, 2), (0, 4, 1)])], (True, False))
            files = [BinFile(path, "g", "chunk-000000")]
            with self.assertRaisesRegex(ValueError, "no hand records"):
                build_index(files, "behavior", 1.0, hand_cards=cards)
            with path.open("ab") as out:
                for seat, step, held in hands:
                    out.write(b"H" + struct.pack("<IBIB", 0, seat, step, len(held)))
                    out.write(struct.pack(f"<{len(held)}i", *held))
            index, _ = build_index(files, "behavior", 1.0, hand_cards=cards)
            self.assertNotIn("hand", build_index(files, "behavior", 1.0)[0])
        np.testing.assert_array_equal(index["hand_valid"], [True, True, False])
        basic, supporter = KINDS.index("pokemon_basic"), KINDS.index("supporter")
        np.testing.assert_array_equal(index["hand"][:, basic], [1, 0, 0])
        np.testing.assert_array_equal(index["hand"][:, supporter], [2, 1, 0])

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

    def test_prize_shaping_returns_bounded_and_exact(self) -> None:
        """Milestone-advance shaping keeps all returns in [-1, 1], win=1.0, loss credits prizes."""
        for p in range(7):
            self.assertEqual(decode_prizes(float(np.float32(np.log1p(p)))), p)
        # Win with leading setup zeros (prizes=0 before deal -> 6 -> 4 -> 3): G_0 == 1.0.
        win_r, win_s = shape_episode_rewards(
            [0, 0, 6, 6, 4, 4, 3], result=0, seat=0, prize_reward=0.05
        )
        np.testing.assert_allclose(win_r, [0.0, 0.0, 0.0, 0.10, 0.0, 0.05, 0.85])
        self.assertAlmostEqual(sum(win_r), 1.0)
        self.assertEqual(win_s["prizes_taken"], 3)
        # Bench-out win with 0 prizes taken before terminal: still G_0 == 1.0.
        fast_r, _ = shape_episode_rewards([6, 6], result=1, seat=1, prize_reward=0.05)
        np.testing.assert_allclose(fast_r, [0.0, 1.0])
        # Loss after taking 4 prizes (including a non-monotonic bump guarded by running min).
        loss_r, loss_s = shape_episode_rewards([6, 4, 5, 2, 2], result=1, seat=0, prize_reward=0.05)
        np.testing.assert_allclose(loss_r, [0.10, 0.0, 0.10, 0.0, -1.0])
        self.assertAlmostEqual(sum(loss_r), -0.80)
        self.assertEqual(loss_s["prizes_taken"], 4)
        # Draw after taking 2 prizes.
        draw_r, _ = shape_episode_rewards([6, 4, 4], result=2, seat=0, prize_reward=0.05)
        np.testing.assert_allclose(draw_r, [0.10, 0.0, 0.0])
        # Reject out-of-range coefficient.
        with self.assertRaises(ValueError):
            shape_episode_rewards([6, 4], result=0, seat=0, prize_reward=0.2)

    def test_build_index_and_load_with_prize_shaping(self) -> None:
        """End-to-end binary rollout indexing + load_binary_rollout + GAE with prize shaping."""
        import json

        from agents.mega_lucario.replay import sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunk = root / "c.bin"
            # Game 0: seat 0 wins (6 -> 4 -> 1); Game 1: seat 0 loses (6 -> 3 -> 3)
            games = [
                (0, [(0, 0, 1), (0, 1, 1), (0, 2, 1)]),
                (1, [(0, 0, 1), (0, 1, 1), (0, 2, 1)]),
            ]
            prizes = {
                (0, 0, 0): 6,
                (0, 0, 1): 4,
                (0, 0, 2): 1,
                (1, 0, 0): 6,
                (1, 0, 1): 3,
                (1, 0, 2): 3,
            }
            write_chunk(chunk, games, (True, False), prizes=prizes)
            index, report = build_index(
                [BinFile(chunk, "dragapult-seat0", "chunk-000000")],
                "behavior",
                1.0,
                prize_reward=0.05,
            )
            np.testing.assert_allclose(index["reward"], [0.10, 0.15, 0.75, 0.15, 0.0, -1.0])
            self.assertIn("reward_shaping", report)
            self.assertAlmostEqual(report["reward_shaping"]["mean_prizes_taken_win"], 5.0)
            self.assertAlmostEqual(report["reward_shaping"]["mean_prizes_taken_loss"], 3.0)
            _, returns = compute_gae(
                index["old_value"],
                index["reward"],
                index["done"],
                index["episode"],
                index["step"],
                gamma=1.0,
                lam=0.99,
            )
            self.assertTrue(np.all(returns >= -1.0 - 1e-6) and np.all(returns <= 1.0 + 1e-6))
            # Verify load_binary_rollout accepts shaped rollout when manifest declares prize_reward.
            rdir = root / "rollout"
            rdir.mkdir()
            np.savez(rdir / "index.npz", **index)
            report["contract_id"] = "cid"
            report["index_sha256"] = sha256(rdir / "index.npz")
            (rdir / "manifest.json").write_text(json.dumps(report))
            loaded, _, _ = load_binary_rollout(rdir, "cid", "behavior")
            np.testing.assert_allclose(loaded["reward"], index["reward"])

    def test_deck_for_agent_maps_all_other_deck_models(self) -> None:
        """Other-deck GBDT and Transformer agents map to their own deck directories."""
        self.assertEqual(deck_for_agent("dragapult_gbdt"), "dragapult")
        self.assertEqual(deck_for_agent("iono_gbdt"), "iono")
        self.assertEqual(deck_for_agent("mega_abomasnow_transformer"), "mega_abomasnow")
        self.assertEqual(deck_for_agent("mega_lucario_transformer"), "mega_lucario")
        self.assertEqual(deck_for_agent("dragapult"), "dragapult")


if __name__ == "__main__":
    unittest.main()
