"""Read binary C++ PPO rollouts (ptcg-ppo-bin-v1, agents/cpp/rollout_bin.h) without JSON.

The arena writes only learner decisions: behavior statistics, target token and float32
Transformer tokens per autoregressive query. `build_index` parses record headers once
(scalars + byte offsets, no feature copy); `gather` copies tokens only for the decisions a
PPO update or audit actually uses. Decision order equals the JSON path (`extract.py`):
replay path order, then seat, then step, so seeded runs give identical training batches.
"""

from __future__ import annotations

import bisect
import math
import mmap
import struct
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from agents.mega_lucario.transformer.scripts.hidden_labels import KINDS, card_kinds

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray

MAGIC = b"PPOB"
VERSION = 1
WIDTH = 198
LEARNER = "mega_lucario_transformer"
# Global token row 0 stores generic(0, base[:20] + ...): base[6] = len(me["prize"]) is at col 12.
MY_PRIZE_COLUMN = 12
MAX_PRIZE_REWARD = 1.0 / 6.0
_FILE_HEADER = struct.Struct("<4sIIQI")
_SEAT = struct.Struct("<BdI")
_DECISION = struct.Struct("<IBIdddH")
_QUERY = struct.Struct("<Hh")
_TERMINAL = struct.Struct("<IbIHH")
_HAND = struct.Struct("<IBIB")
_FLOAT32 = struct.Struct("<f")


@dataclass(frozen=True)
class BinFile:
    """One arena chunk file and the replay-path components that fix its decision order."""

    path: Path
    group: str  # "<opponent>-seat<seat>", as the JSON replay directory
    chunk: str  # "chunk-000000"


def _string(buffer: mmap.mmap, offset: int) -> tuple[str, int]:
    """Read a u16-length-prefixed UTF-8 string."""
    (length,) = struct.unpack_from("<H", buffer, offset)
    start = offset + 2
    return bytes(buffer[start : start + length]).decode(), start + length


def parse_file(path: Path) -> dict[str, Any]:
    """Parse one binary chunk: header, per-decision scalars, per-query byte offsets."""
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        magic, version, width, seed, games = _FILE_HEADER.unpack_from(buf, 0)
        if magic != MAGIC or version != VERSION or width != WIDTH:
            raise ValueError(f"Not a {MAGIC!r} v{VERSION} width-{WIDTH} rollout: {path}")
        offset = _FILE_HEADER.size
        seats = []
        for _ in range(2):
            sampled, temperature, sample_seed = _SEAT.unpack_from(buf, offset)
            agent, offset = _string(buf, offset + _SEAT.size)
            model, offset = _string(buf, offset)
            seats.append(
                dict(
                    sampled=bool(sampled),
                    temperature=temperature,
                    sample_seed=sample_seed,
                    agent=agent,
                    model=model,
                )
            )
        decisions: list[tuple[int, int, int, float, float, float, int, float]] = []
        q_offset: list[int] = []
        q_tokens: list[int] = []
        q_target: list[int] = []
        terminals: dict[int, tuple[int, int, int, int]] = {}
        hands: list[tuple[int, int, int]] = []
        hand_cards: list[tuple[int, ...]] = []
        size = len(buf)
        row_bytes = 4 * WIDTH
        prize_byte_offset = MY_PRIZE_COLUMN * 4
        while offset < size:
            tag = buf[offset]
            offset += 1
            if tag == ord("D"):
                game, seat, step, logp, value, entropy, queries = _DECISION.unpack_from(buf, offset)
                offset += _DECISION.size
                my_prize_raw = math.nan
                for q_idx in range(queries):
                    tokens, target = _QUERY.unpack_from(buf, offset)
                    offset += _QUERY.size
                    if q_idx == 0 and tokens > 0:
                        (my_prize_raw,) = _FLOAT32.unpack_from(buf, offset + prize_byte_offset)
                    q_offset.append(offset)
                    q_tokens.append(tokens)
                    q_target.append(target)
                    offset += tokens * row_bytes
                decisions.append((game, seat, step, logp, value, entropy, queries, my_prize_raw))
            elif tag == ord("T"):
                game, result, steps, agent_errors, engine_errors = _TERMINAL.unpack_from(
                    buf, offset
                )
                offset += _TERMINAL.size
                terminals[game] = (result, steps, agent_errors, engine_errors)
            elif tag == ord("H"):
                game, seat, step, count = _HAND.unpack_from(buf, offset)
                offset += _HAND.size
                hands.append((game, seat, step))
                hand_cards.append(struct.unpack_from(f"<{count}i", buf, offset))
                offset += 4 * count
            else:
                raise ValueError(f"Corrupt rollout record at byte {offset - 1}: {path}")
        if offset != size:
            raise ValueError(f"Truncated rollout: {path}")
    return dict(
        seed=seed,
        games=games,
        seats=seats,
        decisions=np.array(
            decisions,
            dtype=[
                ("game", "<u4"),
                ("seat", "u1"),
                ("step", "<u4"),
                ("logp", "<f8"),
                ("value", "<f8"),
                ("entropy", "<f8"),
                ("queries", "<u2"),
                ("my_prize_raw", "<f4"),
            ],
        ),
        q_offset=np.asarray(q_offset, dtype=np.int64),
        q_tokens=np.asarray(q_tokens, dtype=np.int32),
        q_target=np.asarray(q_target, dtype=np.int32),
        terminals=terminals,
        hands=hands,
        hand_cards=hand_cards,
        bytes=size,
    )


def decode_prizes(raw: float) -> int:
    """Invert sign-log1p encoding of Global token column 12 to an integer remaining prize count."""
    if not math.isfinite(raw) or raw < -1e-4:
        raise ValueError(f"Invalid encoded prize feature: {raw}")
    value = math.expm1(raw)
    count = int(round(value))
    if abs(value - count) > 1e-2 or not 0 <= count <= 6:
        raise ValueError(f"Decoded prize count out of [0, 6]: raw={raw}, decoded={value}")
    return count


def shape_episode_rewards(
    prizes: Sequence[int], result: int, seat: int, prize_reward: float
) -> tuple[list[float], dict[str, Any]]:
    """Milestone-advance prize shaping keeping every future return G_t strictly inside [-1, 1].

    Each observed drop in the learner's remaining prize count gives `+prize_reward * delta`
    immediately at the decision preceding the drop (tracking the running minimum so total
    observed prizes taken never exceeds 6). On a win (`result == seat`), the terminal step pays
    `1.0 - shaping_sum` so total episode return G_0 == +1.0 (fast bench-out wins are never
    penalized and the 51-bin [-1, 1] critic scale is preserved). On a loss, terminal pays -1.0
    so G_0 = -1.0 + shaping_sum rewards partial progress; on a draw, terminal pays 0.0.
    """
    if not prizes:
        raise ValueError("Empty episode")
    if not math.isfinite(prize_reward) or not 0.0 < prize_reward <= MAX_PRIZE_REWARD + 1e-12:
        raise ValueError(f"prize_reward must be in (0, 1/6], got {prize_reward}")
    if any(not 0 <= p <= 6 for p in prizes):
        raise ValueError(f"Prize counts must be in [0, 6]: {prizes}")
    rewards = [0.0] * len(prizes)
    # Leading zeros occur during pre-game setup (active/bench placement before 6 prizes are dealt).
    # Initialize the running minimum on the first positive prize count.
    initial: int | None = prizes[0] if prizes[0] > 0 else None
    best: int | None = initial
    shaping_sum = 0.0
    nonzero_steps = 0
    for k in range(len(prizes) - 1):
        nxt = prizes[k + 1]
        if best is None:
            if nxt > 0:
                initial = best = nxt
        elif nxt < best:
            delta = best - nxt
            best = nxt
            step_r = prize_reward * delta
            rewards[k] = step_r
            shaping_sum += step_r
            nonzero_steps += 1
    prizes_taken = (initial - best) if (initial is not None and best is not None) else 0
    if result == 2:
        rewards[-1] = 0.0
    elif result == seat:
        rewards[-1] = 1.0 - shaping_sum
    else:
        rewards[-1] = -1.0
    return rewards, dict(
        prizes_taken=int(prizes_taken),
        shaping_sum=float(shaping_sum),
        nonzero_steps=int(nonzero_steps),
    )


def hand_labels(
    part: dict[str, Any], kinds: dict[int, str]
) -> tuple[NDArray[np.int8], NDArray[np.bool_]]:
    """Count the opponent's hand by card kind at its next decision, for every learner decision.

    Same rule as `hidden_labels.label_rows`. A decision with no later opponent decision has no
    answer: zeros and a False mask.
    """
    column = {name: i for i, name in enumerate(KINDS)}
    steps: dict[tuple[int, int], list[int]] = {}
    cards: dict[tuple[int, int], list[tuple[int, ...]]] = {}
    for (game, seat, step), held in zip(part["hands"], part["hand_cards"], strict=True):
        steps.setdefault((game, seat), []).append(step)
        cards.setdefault((game, seat), []).append(held)
    dec = part["decisions"]
    counts = np.zeros((len(dec), len(KINDS)), dtype=np.int8)
    valid = np.zeros(len(dec), dtype=bool)
    for row, (game, seat, step) in enumerate(
        zip(dec["game"].tolist(), dec["seat"].tolist(), dec["step"].tolist(), strict=True)
    ):
        own = steps.get((game, seat), [])
        at = bisect.bisect_left(own, step)
        if at == len(own) or own[at] != step:
            raise ValueError("Rollout has no hand records: collect with --rollout-hands 1")
        later = steps.get((game, 1 - seat), [])
        after = bisect.bisect_right(later, step)
        if after == len(later):
            continue
        valid[row] = True
        for card in cards[game, 1 - seat][after]:
            counts[row, column[kinds[card]]] += 1
    return counts, valid


def build_index(
    files: Sequence[BinFile],
    behavior_id: str,
    temperature: float,
    workers: int = 1,
    *,
    prize_reward: float = 0.0,
    hand_cards: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Validate all chunks and return decision scalars + query offsets in JSON-path order.

    `hand_cards` (the arena's card metadata) also adds the opponent-hand labels `hand` and
    `hand_valid`: training targets only, never model input.
    """
    if not math.isfinite(prize_reward) or not 0.0 <= prize_reward <= MAX_PRIZE_REWARD + 1e-12:
        raise ValueError(f"prize_reward must be in [0, 1/6], got {prize_reward}")
    files = sorted(files, key=lambda f: (f.group, f.chunk))
    if workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(files))) as pool:
            parsed = list(pool.map(parse_file, [f.path for f in files]))
    else:
        parsed = [parse_file(f.path) for f in files]
    scalars: dict[str, list[Any]] = {
        k: [] for k in ("old_logp", "old_value", "old_entropy", "reward", "done", "episode", "step")
    }
    kinds = None if hand_cards is None else card_kinds(hand_cards)[0]
    hand: list[NDArray[Any]] = []
    hand_valid: list[bool] = []
    d_file: list[int] = []
    d_first: list[int] = []
    d_count: list[int] = []
    q_file: list[NDArray[Any]] = []
    q_offset: list[NDArray[Any]] = []
    q_tokens: list[NDArray[Any]] = []
    q_target: list[NDArray[Any]] = []
    games: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    seen: set[tuple[int, tuple[str, ...]]] = set()
    zero_queries = 0
    query_base = 0
    shaping_episodes: list[tuple[int, int, float, int]] = []  # (outcome, prizes, sum, nonzero)
    for file_id, (info, part) in enumerate(zip(files, parsed, strict=True)):
        sampled = [s for s in part["seats"] if s["sampled"]]
        if not sampled or any(
            s["agent"] != LEARNER or s["model"] != behavior_id or s["temperature"] != temperature
            for s in sampled
        ):
            raise ValueError("Rollout behavior/model/temperature mismatch")
        dec = part["decisions"]
        if kinds is not None:
            part_hand, part_valid = hand_labels(part, kinds)
        first_query = np.zeros(len(dec) + 1, dtype=np.int64)
        np.cumsum(dec["queries"], out=first_query[1:])
        if len(part["terminals"]) != part["games"] or set(part["terminals"]) != set(
            range(part["games"])
        ):
            raise ValueError(f"Missing game terminal records: {info.path}")
        q_file.append(np.full(len(part["q_offset"]), file_id, dtype=np.int32))
        q_offset.append(part["q_offset"])
        q_tokens.append(part["q_tokens"])
        q_target.append(part["q_target"])
        # Replay files sort as strings ("game-10" < "game-2"), as sorted(rglob()) did.
        for game in sorted(range(part["games"]), key=lambda g: f"game-{g}.jsonl"):
            result, steps, agent_errors, engine_errors = part["terminals"][game]
            if agent_errors or engine_errors:
                raise ValueError("PPO game errors")
            seed = part["seed"] + game
            agents = tuple(s["agent"] for s in part["seats"])
            game_key = (seed, agents)
            if game_key in seen:
                raise ValueError("Duplicate PPO game")
            seen.add(game_key)
            games.append(
                dict(
                    path=f"{info.group}/{info.chunk}/game-{game}",
                    seed=seed,
                    agents=list(agents),
                    sampling=[
                        dict(seed=s["sample_seed"] + game, temperature=s["temperature"])
                        if s["sampled"]
                        else None
                        for s in part["seats"]
                    ],
                    result=result,
                    steps=steps,
                )
            )
            in_game = np.flatnonzero(dec["game"] == game)
            for seat, meta in enumerate(part["seats"]):
                if not meta["sampled"]:
                    continue
                rows = in_game[dec["seat"][in_game] == seat]
                rows = rows[np.argsort(dec["step"][rows], kind="stable")]
                begin = len(scalars["old_logp"])
                episode = len(episodes)
                ep_prize_raw: list[float] = []
                for row in rows:
                    count = int(dec["queries"][row])
                    if count == 0:
                        zero_queries += 1
                        continue
                    scalars["old_logp"].append(dec["logp"][row])
                    scalars["old_value"].append(dec["value"][row])
                    scalars["old_entropy"].append(dec["entropy"][row])
                    scalars["reward"].append(0.0)
                    scalars["done"].append(False)
                    scalars["episode"].append(episode)
                    scalars["step"].append(int(dec["step"][row]))
                    ep_prize_raw.append(float(dec["my_prize_raw"][row]))
                    if kinds is not None:
                        hand.append(part_hand[row])
                        hand_valid.append(bool(part_valid[row]))
                    d_file.append(file_id)
                    d_first.append(query_base + int(first_query[row]))
                    d_count.append(count)
                if len(scalars["old_logp"]) == begin:
                    raise ValueError("No learner decisions in episode")
                terminal_reward = 0.0 if result == 2 else (1.0 if result == seat else -1.0)
                if prize_reward > 0.0:
                    prizes = [decode_prizes(v) for v in ep_prize_raw]
                    shaped, s_stats = shape_episode_rewards(prizes, result, seat, prize_reward)
                    scalars["reward"][begin:] = shaped
                    ep_return = float(sum(shaped))
                    outcome = 0 if result == 2 else (1 if result == seat else -1)
                    shaping_episodes.append(
                        (
                            outcome,
                            s_stats["prizes_taken"],
                            s_stats["shaping_sum"],
                            s_stats["nonzero_steps"],
                        )
                    )
                else:
                    scalars["reward"][-1] = terminal_reward
                    ep_return = terminal_reward
                scalars["done"][-1] = True
                ep_entry: dict[str, Any] = dict(
                    game=games[-1]["path"],
                    seat=seat,
                    begin=begin,
                    end=len(scalars["old_logp"]),
                    reward=ep_return,
                )
                if prize_reward > 0.0:
                    ep_entry.update(
                        terminal_reward=terminal_reward,
                        prizes_taken=shaping_episodes[-1][1],
                        shaping_sum=shaping_episodes[-1][2],
                    )
                episodes.append(ep_entry)
        query_base += len(part["q_offset"])
    if not d_file:
        raise ValueError("No PPO trajectories")
    index: dict[str, NDArray[Any]] = dict(
        d_file=np.asarray(d_file, dtype=np.int32),
        d_first=np.asarray(d_first, dtype=np.int64),
        d_count=np.asarray(d_count, dtype=np.int32),
        q_file=np.concatenate(q_file),
        q_offset=np.concatenate(q_offset),
        q_tokens=np.concatenate(q_tokens),
        q_target=np.concatenate(q_target),
    )
    for key, values in scalars.items():
        index[key] = np.asarray(
            values,
            dtype=bool if key == "done" else np.int64 if key in ("episode", "step") else np.float64,
        )
    if kinds is not None:
        index["hand"] = np.stack(hand)
        index["hand_valid"] = np.asarray(hand_valid, dtype=bool)
    used = np.concatenate(
        [np.arange(f, f + c) for f, c in zip(index["d_first"], index["d_count"], strict=True)]
    )
    if (
        np.any(index["q_tokens"][used] < 1)
        or np.any(index["q_target"][used] < 0)
        or np.any(index["q_target"][used] >= index["q_tokens"][used])
    ):
        raise ValueError("Invalid PPO action")
    report: dict[str, Any] = dict(
        format="ptcg-ppo-rollout-v2",
        temperature=temperature,
        behavior_sha256=behavior_id,
        bin_files=[
            dict(path=str(f.path), group=f.group, chunk=f.chunk, bytes=p["bytes"])
            for f, p in zip(files, parsed, strict=True)
        ],
        games=games,
        episodes=episodes,
        decisions=len(d_file),
        queries=int(index["d_count"].sum()),
        rows=int(index["q_tokens"][used].sum()),
        zero_query_decisions=zero_queries,
    )
    if prize_reward > 0.0:
        wins = [e for e in shaping_episodes if e[0] == 1]
        losses = [e for e in shaping_episodes if e[0] == -1]
        nonzero_dec = sum(e[3] for e in shaping_episodes)
        report["prize_reward"] = float(prize_reward)
        report["reward_shaping"] = dict(
            mode="milestone_advance",
            prize_reward=float(prize_reward),
            mean_prizes_taken_all=float(np.mean([e[1] for e in shaping_episodes])),
            mean_prizes_taken_win=float(np.mean([e[1] for e in wins])) if wins else 0.0,
            mean_prizes_taken_loss=float(np.mean([e[1] for e in losses])) if losses else 0.0,
            mean_shaping_sum_all=float(np.mean([e[2] for e in shaping_episodes])),
            mean_shaping_sum_win=float(np.mean([e[2] for e in wins])) if wins else 0.0,
            mean_shaping_sum_loss=float(np.mean([e[2] for e in losses])) if losses else 0.0,
            nonzero_intermediate_decisions=int(nonzero_dec),
            nonzero_intermediate_fraction=float(nonzero_dec / len(d_file)),
            terminal_win_rate=float(
                sum(1.0 if e[0] == 1 else (0.5 if e[0] == 0 else 0.0) for e in shaping_episodes)
                / len(shaping_episodes)
            ),
        )
    return index, report


def gather(
    index: dict[str, NDArray[Any]], paths: Sequence[Path], decisions: NDArray[np.integer[Any]]
) -> dict[str, NDArray[Any]]:
    """Copy tokens of `decisions` (in that order) into the compact rollout array layout.

    Returns x/sizes/targets/decision_offsets/query_offsets plus the decisions' scalars, so
    the result is a drop-in `data` dict for `rollout.batch` and `audit_behavior`.
    """
    decisions = np.asarray(decisions, dtype=np.int64)
    counts = index["d_count"][decisions].astype(np.int64)
    decision_offsets = np.zeros(len(decisions) + 1, dtype=np.int64)
    np.cumsum(counts, out=decision_offsets[1:])
    starts = np.repeat(index["d_first"][decisions] - decision_offsets[:-1], counts)
    queries = starts + np.arange(int(decision_offsets[-1]))
    sizes = index["q_tokens"][queries]
    query_offsets = np.zeros(len(queries) + 1, dtype=np.int64)
    np.cumsum(sizes, out=query_offsets[1:])
    x = np.empty((int(query_offsets[-1]), WIDTH), dtype=np.float32)
    handles = [p.open("rb") for p in paths]
    maps = [mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ) for h in handles]
    try:
        files = index["q_file"][queries]
        offsets = index["q_offset"][queries]
        for row, (f, offset, size) in enumerate(zip(files, offsets, sizes, strict=True)):
            begin = query_offsets[row]
            x[begin : begin + size] = np.frombuffer(
                maps[f], dtype="<f4", count=int(size) * WIDTH, offset=int(offset)
            ).reshape(int(size), WIDTH)
    finally:
        for m in maps:
            m.close()
        for h in handles:
            h.close()
    if not np.isfinite(x).all():
        raise ValueError("Non-finite PPO data")
    data: dict[str, NDArray[Any]] = dict(
        x=x,
        sizes=sizes.astype(np.int32),
        targets=index["q_target"][queries].astype(np.int32),
        decision_offsets=decision_offsets,
        query_offsets=query_offsets,
    )
    for key in ("old_logp", "old_value", "old_entropy", "reward", "done", "episode", "step"):
        data[key] = index[key][decisions]
    for key in ("hand", "hand_valid"):
        if key in index:
            data[key] = index[key][decisions]
    return data
