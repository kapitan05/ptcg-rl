"""Linear probe: does the policy's Global-row state already encode the opponent's hidden hand kinds?

Joins PPO rollout decisions (``rollout.npz`` + ``decisions.json``) with ``hidden_labels.py`` rows by
(replay file, seat, step), reads the final Global-token state ``h[:, 0]`` of the first query of every decision,
and fits one logistic probe per card kind ("opponent holds at least one"). Games are split whole; the probe is
compared with the base rate and, optionally, with the same probe on a randomly initialised network.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
from typing import TYPE_CHECKING

import numpy as np
import torch

from agents.mega_lucario.transformer.checkpoint import load_checkpoint
from agents.mega_lucario.transformer.features import CONTRACT_ID, DECK_COUNTS, NAMES
from agents.mega_lucario.transformer.model import ObservationTransformer
from agents.mega_lucario.transformer.scripts.hidden_labels import KINDS

if TYPE_CHECKING:
    from typing import Any

    from numpy.typing import NDArray

PathKey = tuple[str, ...]


def replay_key(path: Path | str) -> PathKey:
    """Identify a replay by its last three path parts (<opponent-seat>/<chunk>/game-N.jsonl)."""
    return Path(path).parts[-3:]


Label = tuple[tuple[int, ...], str]


def load_labels(path: Path) -> dict[tuple[PathKey, int, int], Label]:
    """Map (replay, seat, step) to (opponent's hand count per kind in ``KINDS``, opponent agent name)."""
    labels = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (replay_key(row["replay"]), row["seat"], row["step"])
            labels[key] = (tuple(row["hand_kinds"][k] for k in KINDS), row["opponent"])
    return labels


def game_index(metadata: list[dict[str, Any]]) -> NDArray[np.int64]:
    """Number games in rollout order: a new game starts whenever the replay digest changes."""
    out = np.zeros(len(metadata), dtype=np.int64)
    game, previous = -1, None
    for i, item in enumerate(metadata):
        if item["game"] != previous:
            game, previous = game + 1, item["game"]
        out[i] = game
    return out


def join_labels(
    metadata: list[dict[str, Any]],
    games: NDArray[np.int64],
    files: list[Path],
    labels: dict[tuple[PathKey, int, int], Label],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.str_]]:
    """Return (decision indices with a label, their hand counts per kind, opponent names).

    The k-th distinct game in ``decisions.json`` is the k-th replay in sorted path order, because extraction
    reads ``sorted(rglob)`` and rejects replays without learner decisions.
    """
    if games.max() + 1 != len(files):
        raise ValueError(f"{games.max() + 1} games in decisions.json but {len(files)} replay files")
    keep, counts, opponents = [], [], []
    for i, item in enumerate(metadata):
        found = labels.get((replay_key(files[games[i]]), item["seat"], item["step"]))
        if found is not None:
            keep.append(i)
            counts.append(found[0])
            opponents.append(found[1])
    return (
        np.asarray(keep, dtype=np.int64),
        np.asarray(counts, dtype=np.int64),
        np.asarray(opponents, dtype=str),
    )


@torch.no_grad()
def global_states(
    model: ObservationTransformer,
    data: dict[str, NDArray[Any]],
    indices: NDArray[np.int64],
    batch_size: int = 256,
    device: str = "cpu",
) -> NDArray[np.float32]:
    """Return the post-norm Global-token state of each decision's first query."""
    model = model.to(device).eval()
    captured: list[torch.Tensor] = []
    handle = model.norm.register_forward_hook(lambda _m, _i, out: captured.append(out[:, 0].cpu()))
    states = []
    try:
        for start in range(0, len(indices), batch_size):
            queries = data["decision_offsets"][indices[start : start + batch_size]]
            sizes = data["sizes"][queries]
            width = max(int(sizes.max()), 20)
            x = np.zeros((len(queries), width, data["x"].shape[1]), dtype=np.float32)
            mask = np.zeros((len(queries), width), dtype=bool)
            for row, q in enumerate(queries):
                begin, end = data["query_offsets"][q : q + 2]
                x[row, : end - begin] = data["x"][begin:end]
                mask[row, : end - begin] = True
            captured.clear()
            model.forward_details(
                torch.as_tensor(x, device=device), torch.as_tensor(mask, device=device)
            )
            states.append(captured[0].numpy())
    finally:
        handle.remove()
    return np.concatenate(states)


def auc(score: NDArray[np.floating[Any]], positive: NDArray[np.bool_]) -> float:
    """Rank-based ROC AUC (scores are continuous, ties are ignored)."""
    pos = int(positive.sum())
    neg = len(positive) - pos
    if not pos or not neg:
        return float("nan")
    ranks = np.empty(len(score))
    ranks[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    return float((ranks[positive].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_probe(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.bool_],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.bool_],
    epochs: int = 30,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 0,
    names: tuple[str, ...] = KINDS,
    group_train: NDArray[np.int64] | None = None,
    group_val: NDArray[np.int64] | None = None,
) -> dict[str, dict[str, float]]:
    """Fit one logistic output per column (named by ``names``); report validation log-loss vs the base rate, and AUC.

    With ``group_*`` (e.g. opponent ids) also report a stronger reference that predicts each group's own
    training rate: it captures "which deck is this", so the probe's gain over it is knowledge beyond the deck.
    """
    torch.manual_seed(seed)
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xt = torch.as_tensor((x_train - mean) / std)
    xv = torch.as_tensor((x_val - mean) / std)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    layer = torch.nn.Linear(xt.shape[1], yt.shape[1])
    optimizer = torch.optim.Adam(layer.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        order = torch.randperm(len(xt))
        for start in range(0, len(xt), 1024):
            rows = order[start : start + 1024]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(layer(xt[rows]), yt[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits = layer(xv)
    yv = torch.as_tensor(y_val, dtype=torch.float32)
    probe = torch.nn.functional.binary_cross_entropy_with_logits(logits, yv, reduction="none").mean(
        0
    )
    rate = torch.as_tensor(y_train.mean(0), dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
    base = -(yv * rate.log() + (1 - yv) * (1 - rate).log()).mean(0)
    scores = logits.numpy()
    report = {
        k: {
            "prevalence": float(y_val[:, i].mean()),
            "base_logloss": float(base[i]),
            "probe_logloss": float(probe[i]),
            "logloss_gain": float(base[i] - probe[i]),
            "auc": auc(scores[:, i], y_val[:, i]),
        }
        for i, k in enumerate(names)
    }
    if group_train is not None and group_val is not None:
        count = int(max(group_train.max(), group_val.max())) + 1
        rates = np.stack([y_train[group_train == g].mean(0) for g in range(count)]).clip(
            1e-6, 1 - 1e-6
        )
        by_group = rates[group_val]
        group_loss = -(y_val * np.log(by_group) + (~y_val) * np.log(1 - by_group)).mean(0)
        for i, k in enumerate(names):
            report[k]["group_base_logloss"] = float(group_loss[i])
            report[k]["gain_over_group"] = float(group_loss[i] - probe[i])
            report[k]["group_base_auc"] = auc(by_group[:, i], y_val[:, i])
    return report


def run(a: argparse.Namespace) -> dict[str, Any]:
    """Load data, join labels, extract states, fit probes and return the report."""
    torch.set_num_threads(a.threads)
    rollout = a.rollout_dir
    metadata = json.loads((rollout / "decisions.json").read_text())
    with np.load(rollout / "rollout.npz") as arrays:
        data = {k: arrays[k] for k in arrays.files}
    files = sorted((a.replay_dir or rollout / "replays").rglob("game-*.jsonl"))
    games = game_index(metadata)
    indices, counts, opponents = join_labels(metadata, games, files, load_labels(a.labels))
    print(
        f"decisions {len(metadata)}, labelled {len(indices)} ({100 * len(indices) / len(metadata):.1f}%)"
    )
    if a.max_decisions:
        indices, counts = indices[: a.max_decisions], counts[: a.max_decisions]
        opponents = opponents[: a.max_decisions]
    validation = games[indices] % 5 == 0  # whole games, ~20%
    y = counts > 0
    usable = [i for i in range(len(KINDS)) if 0 < y[~validation][:, i].mean() < 1]
    names = tuple(KINDS[i] for i in usable)
    y = y[:, usable]
    group = np.unique(opponents, return_inverse=True)[1]
    report: dict[str, Any] = {
        "decisions": len(metadata),
        "labelled": int(len(indices)),
        "train": int((~validation).sum()),
        "validation": int(validation.sum()),
        "validation_games": int(len(np.unique(games[indices][validation]))),
        "skipped_constant_kinds": [k for k in KINDS if k not in names],
    }
    model, _ = load_checkpoint(a.checkpoint, CONTRACT_ID, DECK_COUNTS, NAMES)
    models = {"trained": model}
    if a.random_control:
        torch.manual_seed(0)
        models["random_init"] = ObservationTransformer(len(NAMES))
    for name, net in models.items():
        states = global_states(net, data, indices, a.batch, a.device)
        report[name] = fit_probe(
            states[~validation],
            y[~validation],
            states[validation],
            y[validation],
            names=names,
            group_train=group[~validation],
            group_val=group[validation],
        )
        print(name, json.dumps(report[name], indent=1))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout-dir", type=Path, required=True, help="PPO collect output dir")
    p.add_argument("--replay-dir", type=Path, help="default: <rollout-dir>/replays")
    p.add_argument("--labels", type=Path, required=True, help="hidden_labels.py output")
    p.add_argument(
        "--checkpoint", type=Path, required=True, help="the policy that played the games"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--max-decisions", type=int, help="quick trial on the first N labelled decisions"
    )
    p.add_argument(
        "--random-control", action="store_true", help="also probe a randomly initialised network"
    )
    args = p.parse_args()
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
