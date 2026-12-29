"""Check that Python and C++ compute the same v3 tokens at every decision of whole games.

Input: arena replays (`arena_cpp --replay-dir`) with `mega_lucario_transformer_h` in a seat.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from agents.mega_lucario.replay import decisions, inspect_replay
from agents.mega_lucario.transformer.features import with_prefix
from agents.mega_lucario.transformer.history import NAMES, History
from agents.mega_lucario.transformer.history_features import (
    BOARD_COLUMN,
    GLOBAL_START,
    tokenize,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

AGENT = "mega_lucario_transformer_h"
TOLERANCE = 2e-6  # float32 log1p may differ in the last bit; same limit as audit.py


def unsquash(values: NDArray[np.float64]) -> list[int]:
    """Recover the whole numbers behind sign-log1p values."""
    return [int(v) for v in np.rint(np.sign(values) * np.expm1(np.abs(values)))]


def check_game(path: Path) -> Counter[str]:
    """Replay one game through the Python memory; raise at the first difference."""
    header, _ = inspect_replay(path)
    if AGENT not in header["agents"]:
        raise ValueError(f"No {AGENT} in {path}")
    table = {c["cardId"]: c for c in json.loads((path.parent / "card_metadata.json").read_text())}
    memories = (History(), History())
    seen: Counter[str] = Counter(games=1)
    for record in decisions(path):
        if record["agent"] != AGENT:
            continue
        history, where = memories[record["seat"]], f"{path} step {record['step']}"
        # `view` is what the arena agent received; `observation` is what Kaggle sends.
        history.update(record["view"], table)
        tokens = tokenize(record["observation"], [], table, history)
        for query in record["transformer_queries"]:
            expected = with_prefix(tokens, record["observation"], query["prefix"])
            actual = np.asarray(query["features"])
            numbers = unsquash(actual[0, GLOBAL_START : GLOBAL_START + len(NAMES)])
            if numbers != history.values():
                raise ValueError(f"{where}: C++ memory {numbers}, Python {history.values()}")
            damage = unsquash(actual[1:7, BOARD_COLUMN])
            if damage != history.board_damage(record["observation"]):
                raise ValueError(f"{where}: C++ and Python Board damage differ")
            if expected.shape != actual.shape or not np.allclose(
                expected, actual, atol=TOLERANCE, rtol=TOLERANCE
            ):
                raise ValueError(f"{where}: C++ and Python tokens differ")
            seen["queries"] += 1
        seen["decisions"] += 1
        seen["forced"] += len(record["view"]["select"]["option"]) == 1
        for name, value in zip(NAMES, history.values(), strict=True):
            seen[f"nonzero_{name}"] += value != 0
        seen["nonzero_board_damage"] += any(damage)
    return seen


def check(replay_dir: Path, workers: int) -> Counter[str]:
    """Check every game below `replay_dir` and add up the coverage counts."""
    paths = sorted(replay_dir.rglob("game-*.jsonl"))
    if not paths:
        raise ValueError(f"No replays in {replay_dir}")
    total: Counter[str] = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for seen in pool.map(check_game, paths):
            total += seen
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(check(a.replay_dir, a.workers), indent=2))
    print("Python and C++ agree")
