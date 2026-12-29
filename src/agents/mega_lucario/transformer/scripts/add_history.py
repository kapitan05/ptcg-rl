"""Give a trained v2 Transformer the game memory (token format v3) without changing its play.

All weights are copied. The weights that read the new memory columns are set to zero, so the
model ignores the memory until further training. With --binary, both models then play the same
deals in the arena, and every action, score and Value must be equal.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import torch

from agents.mega_lucario.replay import decisions, inspect_replay, sha256
from agents.mega_lucario.transformer.checkpoint import load_checkpoint
from agents.mega_lucario.transformer.features import DECK_COUNTS, NAMES
from agents.mega_lucario.transformer.formats import (
    CONTRACT_IDS,
    HISTORY_AGENT,
    PLAIN_AGENT,
)
from agents.mega_lucario.transformer.history import NAMES as MEMORY_NAMES
from agents.mega_lucario.transformer.history_features import (
    BOARD_COLUMN,
    CONTRACT,
    GLOBAL_START,
)
from agents.mega_lucario.transformer.scripts.export import export

if TYPE_CHECKING:
    from typing import Any


FIRST_INPUT = NAMES.index("generic_0")  # the stems read table columns from here on
# Layer that reads each row type -> its inputs that carry the memory.
MEMORY_INPUTS = {
    "global_stem.linear1.weight": [
        GLOBAL_START - FIRST_INPUT + i for i in range(len(MEMORY_NAMES))
    ],
    "board_stem.linear1.weight": [BOARD_COLUMN - FIRST_INPUT],
}
OPPONENTS = ("mega_lucario", "dragapult", "iono", "mega_abomasnow")
TOLERANCE = 1e-6


def convert(checkpoint: Path, output: Path) -> None:
    """Write model.pt and model.bin with the v3 contract and zeroed memory weights."""
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    model, payload = load_checkpoint(checkpoint, CONTRACT_IDS[PLAIN_AGENT], DECK_COUNTS, NAMES)
    # The optimizer numbers its state by parameter order.
    order = {name: i for i, (name, _) in enumerate(model.named_parameters())}
    moments = payload.get("optimizer_state", {}).get("state", {})
    for name, inputs in MEMORY_INPUTS.items():
        weight = payload["state_dict"][name]
        weight[:, inputs] = 0
        for value in moments.get(order[name], {}).values():
            if isinstance(value, torch.Tensor) and value.shape == weight.shape:
                value[:, inputs] = 0
    payload.update(
        contract=CONTRACT,
        contract_id=CONTRACT_IDS[HISTORY_AGENT],
        history_added_to_sha256=sha256(checkpoint),
    )
    output.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output / "model.pt")
    export(output / "model.pt", output / "model.bin")


def play(
    binary: Path, model: Path, agent: str, job: tuple[str, int], games: int, out: Path
) -> Path:
    """Play one opponent and seat with fixed deals and no sampling; return the replay folder."""
    opponent, seat = job
    replays = out / f"{agent}-{opponent}-seat{seat}"
    command = [str(binary.resolve()), "--games", str(games), "--replay-dir", str(replays)]
    command += ["--seed", str(202680000 + 100000 * OPPONENTS.index(opponent) + 50000 * seat)]
    for side, name in zip("ab", (agent, opponent) if seat == 0 else (opponent, agent), strict=True):
        deck = "mega_lucario" if name == agent else name
        command += [f"--agent-{side}", name]
        command += [f"--deck-{side}", str(ROOT / f"src/agents/{deck}/deck.csv")]
        if name == agent:
            command += [f"--model-{side}", str(model.resolve())]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return replays


def compare(old: Path, new: Path) -> dict[str, float]:
    """Compare two replays of one deal; raise at the first difference in play."""
    if inspect_replay(old)[1] != inspect_replay(new)[1]:
        raise ValueError(f"Different game result: {new}")
    found = dict(decisions=0, decisions_with_memory=0, max_difference=0.0)
    for a, b in zip(decisions(old), decisions(new), strict=True):
        where = f"{new} step {b['step']}"
        if a["seat"] != b["seat"] or a["action"] != b["action"]:
            raise ValueError(f"{where}: different action")
        if b["agent"] != HISTORY_AGENT:
            continue
        found["decisions"] += 1
        for x, y in zip(a["transformer_queries"], b["transformer_queries"], strict=True):
            pairs = zip([*x["scores"], x["value"]], [*y["scores"], y["value"]], strict=True)
            difference = max(abs(p - q) for p, q in pairs)
            if difference > TOLERANCE:
                raise ValueError(f"{where}: scores differ by {difference}")
            found["max_difference"] = max(found["max_difference"], difference)
        end = GLOBAL_START + len(MEMORY_NAMES)
        found["decisions_with_memory"] += any(
            any(q["features"][0][GLOBAL_START:end]) for q in b["transformer_queries"]
        )
    return found


def verify(
    binary: Path, old_model: Path, new_model: Path, games: int, workers: int
) -> dict[str, Any]:
    """Play the same deals with both models against every rule bot from both seats."""
    total: dict[str, Any] = dict(games=0, decisions=0, decisions_with_memory=0, max_difference=0.0)

    def check(job: tuple[str, int]) -> list[dict[str, float]]:
        """Play and compare one opponent and seat, then drop its replays."""
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            old = play(binary, old_model, PLAIN_AGENT, job, games, out)
            new = play(binary, new_model, HISTORY_AGENT, job, games, out)
            return [compare(old / f"game-{i}.jsonl", new / f"game-{i}.jsonl") for i in range(games)]

    with ThreadPoolExecutor(workers) as pool:
        for results in pool.map(check, product(OPPONENTS, (0, 1))):
            for found in results:
                total["games"] += 1
                total["decisions"] += found["decisions"]
                total["decisions_with_memory"] += found["decisions_with_memory"]
                total["max_difference"] = max(total["max_difference"], found["max_difference"])
    if not total["decisions_with_memory"]:
        raise ValueError("The memory was never used, so this check proves nothing")
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="trained v2 model.pt")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--binary", type=Path, help="arena_cpp; also compare the play of both models")
    p.add_argument("--games", type=int, default=10, help="games per opponent and seat")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    convert(a.checkpoint, a.output_dir)
    if a.binary:
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory) / "before.bin"
            export(a.checkpoint, before)
            report = verify(a.binary, before, a.output_dir / "model.bin", a.games, a.workers)
        (a.output_dir / "same_play.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        print("Same play: every action, score and Value is equal")
