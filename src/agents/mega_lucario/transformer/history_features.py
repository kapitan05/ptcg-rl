"""Token format v3: the v2 table plus game memory in columns that v2 always leaves at zero.

The v2 tokenizer is reused unchanged, so every v2 number stays identical and existing models
keep their format. The table and the network keep their size.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from agents.mega_lucario.transformer import features as v2
from agents.mega_lucario.transformer.history import KINDS, NAMES, History

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import numpy as np
    from numpy.typing import NDArray


GLOBAL_START = 82  # v2 fills Global columns 6-81; 82-101 are free
BOARD_COLUMN = 23  # v2 fills the general Board columns 6-22; 23-101 are free
CONTRACT = v2.CONTRACT | dict(
    version="lucario-entity-transformer-v3",
    history=dict(
        # Counting rules of `History`; bump on any change so old and new models never mix.
        semantics="history-v1",
        global_start=GLOBAL_START,
        global_names=NAMES,
        discard_kinds=KINDS,
        board_column=BOARD_COLUMN,
        board_name="damage taken in the opponent's latest turn (own Pokémon)",
        normalization="sign-log1p float32",
    ),
)
CONTRACT_ID = hashlib.sha256(
    json.dumps(CONTRACT, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def tokenize(
    obs: dict[str, Any],
    prefix: Sequence[int],
    table: dict[int, dict[str, Any]],
    history: History,
    option_rows: dict[int, Sequence[float]] | None = None,
) -> NDArray[np.float32]:
    """Build v2 tokens and add the memory; `history` must already include this decision."""
    import numpy as np

    def squash(values: Sequence[float]) -> NDArray[np.float32]:
        """Apply the same scaling as the other general columns."""
        v = np.asarray(values, np.float32)
        return np.sign(v) * np.log1p(np.abs(v))

    x = v2.tokenize(obs, prefix, table, option_rows)
    x[0, GLOBAL_START : GLOBAL_START + len(NAMES)] = squash(history.values())
    x[1:7, BOARD_COLUMN] = squash(history.board_damage(obs))
    return x
