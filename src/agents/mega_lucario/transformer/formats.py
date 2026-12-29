"""Token formats of the Lucario Transformer: which model file belongs to which arena agent.

Every checkpoint (.pt) and native model (.bin) stores the ID of its token contract, so tools
read the format from the model instead of taking an option.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from agents.mega_lucario.transformer import features, history_features

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import numpy as np
    from numpy.typing import NDArray

    from agents.mega_lucario.transformer.history import History


PLAIN_AGENT = "mega_lucario_transformer"
HISTORY_AGENT = "mega_lucario_transformer_h"
CONTRACT_IDS = {
    PLAIN_AGENT: features.CONTRACT_ID,
    HISTORY_AGENT: history_features.CONTRACT_ID,
}
BINARY_MAGIC = b"PTCG_TFM_V3\0\0\0\0\0"


def _agent(contract_id: str, path: Path | str) -> str:
    """Return the agent that owns a contract ID, or fail on an unknown one."""
    for agent, known in CONTRACT_IDS.items():
        if contract_id == known:
            return agent
    raise ValueError(f"Unknown token contract in {path}")


def checkpoint_agent(path: Path | str) -> str:
    """Return the arena agent of a .pt checkpoint."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    return _agent(payload.get("contract_id", ""), path)


def checkpoint_contract(path: Path | str) -> str:
    """Return the contract ID of a .pt checkpoint; it must be one of the known formats."""
    return CONTRACT_IDS[checkpoint_agent(path)]


def binary_agent(path: Path | str) -> str:
    """Return the arena agent of an exported .bin model."""
    with Path(path).open("rb") as stream:
        header = stream.read(len(BINARY_MAGIC) + 64)
    if not header.startswith(BINARY_MAGIC):
        raise ValueError(f"Not a Transformer model: {path}")
    return _agent(header[len(BINARY_MAGIC) :].decode("ascii", "replace"), path)


def tokenize(
    obs: dict[str, Any],
    prefix: Sequence[int],
    table: dict[int, dict[str, Any]],
    history: History | None,
) -> NDArray[np.float32]:
    """Build v3 tokens when a game memory is given, else v2 tokens."""
    if history is None:
        return features.tokenize(obs, prefix, table)
    return history_features.tokenize(obs, prefix, table, history)
