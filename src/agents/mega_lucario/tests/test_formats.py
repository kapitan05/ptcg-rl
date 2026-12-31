"""Tests for reading the token format (and so the arena agent) from model files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agents.mega_lucario.transformer import formats
from agents.mega_lucario.transformer.features import DECK_COUNTS, NAMES
from agents.mega_lucario.transformer.model import ARCHITECTURE, ObservationTransformer
from agents.mega_lucario.transformer.scripts.audit import same_choice
from agents.mega_lucario.transformer.scripts.export import export


class FormatsTest(unittest.TestCase):
    """A model file alone decides which agent plays it."""

    def setUp(self) -> None:
        """Create a temporary directory for model files."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def save(self, contract_id: str) -> Path:
        """Write a randomly initialized checkpoint with the given contract."""
        path = self.directory / "model.pt"
        payload = dict(
            format="ptcg-transformer-checkpoint-v1",
            contract_id=contract_id,
            architecture=ARCHITECTURE,
            deck_counts={str(k): v for k, v in DECK_COUNTS.items()},
            feature_names=NAMES,
            state_dict=ObservationTransformer().state_dict(),
        )
        torch.save(payload, path)
        return path

    def test_checkpoint_and_export_keep_the_agent(self) -> None:
        """Both formats are recognized before and after export, also by the evaluation."""
        from ptcg_exp.evaluate import agent_for

        for agent, contract_id in formats.CONTRACT_IDS.items():
            checkpoint = self.save(contract_id)
            self.assertEqual(formats.checkpoint_agent(checkpoint), agent)
            self.assertEqual(formats.checkpoint_contract(checkpoint), contract_id)
            binary = self.directory / "model.bin"
            export(checkpoint, binary)
            self.assertEqual(formats.binary_agent(binary), agent)
            self.assertEqual(agent_for(str(binary)), agent)

    def test_unknown_files_fail(self) -> None:
        """An unknown contract or a foreign file is an error, never a silent default."""
        with self.assertRaises(ValueError):
            formats.checkpoint_contract(self.save("0" * 64))
        foreign = self.directory / "other.bin"
        foreign.write_bytes(b"something else")
        with self.assertRaises(ValueError):
            formats.binary_agent(foreign)


class SameChoiceTest(unittest.TestCase):
    """The audit accepts another copy of an equal option, not a worse one."""

    def test_only_ties_are_accepted(self) -> None:
        """Options 0 and 2 tie; 1 is far worse and 3 is slightly but clearly worse."""
        scores = np.array([-0.705, -5.968, -0.705, -0.7052])
        accepted = [same_choice(scores, i) for i in range(4)]
        self.assertEqual(accepted, [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
