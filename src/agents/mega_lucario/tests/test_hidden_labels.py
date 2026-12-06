"""Hidden-opponent-hand label contracts: next-decision answer, stable subset, card accounting."""

from __future__ import annotations

import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from agents.mega_lucario.transformer.scripts.hidden_labels import (
    KINDS,
    card_kinds,
    label_rows,
    replay_labels,
)

METADATA = [
    {"cardId": 1, "cardType": 0, "evolutionType": 1, "ex": False, "megaEx": False},  # basic Pokemon
    {"cardId": 2, "cardType": 0, "evolutionType": 2, "ex": True, "megaEx": False},  # evolved ex
    {"cardId": 3, "cardType": 1, "evolutionType": 0, "ex": False, "megaEx": False},  # item
    {"cardId": 4, "cardType": 5, "evolutionType": 0, "ex": False, "megaEx": False},  # basic energy
]
DECK = [1] * 30 + [2] * 10 + [3] * 10 + [4] * 10
# Real replays (e.g. a PPO collection's replays/ folder); the test is skipped when unset.
REAL = os.environ.get("PTCG_REAL_REPLAYS")


def card(card_id: int, serial: int, player: int) -> dict[str, int]:
    """Build a card as the replay stores it."""
    return {"id": card_id, "serial": serial, "playerIndex": player}


def decision(
    step: int, seat: int, hands: dict[int, list[dict[str, int]]], counts: dict[int, int]
) -> dict[str, Any]:
    """Build a decision where only ``seat``'s own hand is visible (the other is null)."""
    players = [
        {
            "active": [],
            "bench": [],
            "discard": [],
            "prize": [None] * 6,
            "deckCount": 40,
            "handCount": counts[p],
            "hand": hands[p] if p == seat else None,
        }
        for p in (0, 1)
    ]
    return {
        "step": step,
        "seat": seat,
        "observation": {"current": {"players": players, "stadium": []}},
    }


class HiddenLabels(unittest.TestCase):
    """Validate hidden-label extraction."""

    def test_label_is_next_opponent_hand_and_stable_is_overlap(self) -> None:
        """Seat 0 steps 1-2 are answered by seat 1's step 3 hand; stable keeps cards also held at step 0."""
        h_before = [card(3, 100, 1), card(4, 101, 1)]
        h_after = [card(3, 100, 1), card(1, 102, 1), card(1, 103, 1)]
        records = [
            decision(0, 1, {1: h_before}, {0: 7, 1: 2}),
            decision(1, 0, {0: []}, {0: 7, 1: 2}),
            decision(2, 0, {0: []}, {0: 7, 1: 2}),
            decision(3, 1, {1: h_after}, {0: 7, 1: 3}),
            decision(4, 0, {0: []}, {0: 7, 1: 3}),  # opponent never decides again: no label
        ]
        header = {"game": 0, "decks": [DECK, DECK], "agents": ["learner", "rival"]}
        kinds, ex = card_kinds(METADATA)
        rows = list(label_rows(records, header, kinds, ex))
        mine = [r for r in rows if r["seat"] == 0]
        self.assertEqual([r["step"] for r in mine], [1, 2])
        self.assertTrue(all(r["label_step"] == 3 and r["opponent"] == "rival" for r in mine))
        self.assertEqual(mine[0]["hand"], {1: 2, 3: 1})
        self.assertEqual(mine[0]["stable_hand"], {3: 1})
        self.assertEqual(mine[0]["hand_kinds"]["pokemon_basic"], 2)
        self.assertEqual(mine[0]["hand_kinds"]["item"], 1)
        self.assertEqual(mine[0]["unseen"], {1: 28, 2: 10, 3: 9, 4: 10})
        self.assertEqual(sum(mine[0]["unseen"].values()) + mine[0]["hand_count_label"], 60)
        self.assertEqual(mine[0]["conflict"], 0)
        # without a learner filter seat 1 is labelled too; with one, only that agent is
        self.assertEqual([r["step"] for r in rows if r["seat"] == 1], [0, 3])
        only = list(label_rows(records, header, kinds, ex, learner="learner"))
        self.assertEqual({r["seat"] for r in only}, {0})

    @unittest.skipUnless(REAL, "set PTCG_REAL_REPLAYS to a replays folder")
    def test_real_replays_account_for_every_card(self) -> None:
        """Real games: kinds sum to hand size, no conflicts, hand size grows by the draw (0 or 1 mostly)."""
        files = sorted(Path(REAL or "").rglob("game-*.jsonl"))[:200]
        rows = [r for f in files for r in replay_labels(f, "mega_lucario_transformer")]
        self.assertGreater(len(rows), 1000)
        for r in rows:
            self.assertEqual(r["conflict"], 0)
            self.assertEqual(sum(r["hand"].values()), r["hand_count_label"])
            self.assertEqual(sum(r["hand_kinds"][k] for k in KINDS), r["hand_count_label"])
            self.assertEqual(sum(r["unseen_kinds"][k] for k in KINDS), sum(r["unseen"].values()))
            self.assertLessEqual(sum(r["unseen"].values()), 60 - r["hand_count_label"])
            self.assertGreater(r["label_step"], r["step"])
        diff = Counter(r["hand_count_label"] - r["hand_count_now"] for r in rows)
        self.assertGreater((diff[0] + diff[1]) / len(rows), 0.8, dict(diff))


if __name__ == "__main__":
    unittest.main()
