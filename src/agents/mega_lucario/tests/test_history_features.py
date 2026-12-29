"""Tests for token format v3 (v2 tokens plus game memory)."""

from __future__ import annotations

import unittest

import numpy as np
from test_gbdt_contracts import TABLE, observation
from test_history import play, pokemon, table

from agents.mega_lucario.transformer import features as v2
from agents.mega_lucario.transformer import history_features as v3
from agents.mega_lucario.transformer.history import NAMES, History


class HistoryFeaturesTest(unittest.TestCase):
    """The memory lands in free columns and changes nothing else."""

    def setUp(self) -> None:
        """Put one damaged Pokémon on the shared minimal observation."""
        self.obs = observation()
        self.obs["current"]["players"][0]["active"] = [dict(pokemon(1, 80), id=677)]

    def test_empty_memory_equals_v2(self) -> None:
        """With an empty memory both formats give the same table."""
        old = v2.tokenize(self.obs, [], TABLE)
        np.testing.assert_array_equal(v3.tokenize(self.obs, [], TABLE, History()), old)

    def test_only_free_columns_change(self) -> None:
        """Memory is squashed into columns that are zero in v2."""
        history = play(table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)]))
        old = v2.tokenize(self.obs, [], TABLE)
        new = v3.tokenize(self.obs, [], TABLE, history)
        rows, columns = np.nonzero(new != old)
        self.assertTrue((old[rows, columns] == 0).all())
        end = v3.GLOBAL_START + len(NAMES)
        for row, column in zip(rows, columns, strict=True):
            in_global = row == 0 and v3.GLOBAL_START <= column < end
            self.assertTrue(in_global or (1 <= row <= 6 and column == v3.BOARD_COLUMN))
        for damage in (new[0, v3.GLOBAL_START], new[1, v3.BOARD_COLUMN]):
            self.assertAlmostEqual(float(damage), float(np.log1p(120)), places=5)

    def test_exact_layout(self) -> None:
        """Every number has a fixed column; written out literally as the C++ twin must match."""
        history = History()
        history.turn_damage = 120
        history.game_damage = 340
        history.attacked = 1
        history.game_attacks = 3
        history.opponent_prizes_taken = 2
        history.my_prizes_taken = 4
        history.hand_change = -5
        history.discarded = dict(item=6, supporter=7, energy=8, pokemon=9)
        history.hits = [({1}, 60)]
        x = v3.tokenize(self.obs, [], TABLE, history)
        raw = np.sign(x) * np.expm1(np.abs(x))
        expected = [120, 340, 1, 3, 2, 4, -5, 6, 7, 8, 9, 0]
        np.testing.assert_allclose(raw[0, 82:94], expected, rtol=1e-4)
        np.testing.assert_allclose(raw[1:13, 23], [60] + [0] * 11, rtol=1e-4)

    def test_free_space(self) -> None:
        """The memory fits before the card-count columns and has its own contract."""
        self.assertLessEqual(v3.GLOBAL_START + len(NAMES), 102)
        self.assertNotEqual(v3.CONTRACT_ID, v2.CONTRACT_ID)
        self.assertEqual(v3.CONTRACT["history"]["semantics"], "history-v1")


if __name__ == "__main__":
    unittest.main()
