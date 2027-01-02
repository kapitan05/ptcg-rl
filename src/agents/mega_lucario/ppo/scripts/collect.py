"""Seeded C++ on-policy games written as binary learner decisions, plus a sampled audit."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np

from agents.mega_lucario.ppo.binrollout import BinFile, build_index, gather
from agents.mega_lucario.ppo.rollout import audit_behavior
from agents.mega_lucario.ppo.scripts.initialize import (
    CONTRACT_ID,
    DECK_COUNTS,
    NAMES,
    ROOT,
    load_checkpoint,
)
from agents.mega_lucario.replay import sha256
from agents.mega_lucario.transformer.scripts.export import export

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


DEFAULTS = json.loads((ROOT / "src/agents/mega_lucario/ppo/config.json").read_text())
KNOWN_AGENTS = frozenset(
    f"{deck}{suffix}"
    for deck in ("mega_lucario", "dragapult", "iono", "mega_abomasnow")
    for suffix in ("", "_gbdt", "_transformer")
)


def deck_for_agent(agent: str) -> str:
    """Return the bundled deck directory name for any registered C++ arena agent."""
    for suffix in ("_transformer", "_gbdt"):
        if agent.endswith(suffix):
            return agent[: -len(suffix)]
    return agent


@dataclass(frozen=True)
class RolloutJob:
    """One independently seeded C++ arena invocation within a seat batch."""

    opponent: str
    seat: int
    count: int
    offset: int
    batch_count: int
    batch_start: int

    def learner_sample_seed(self, sample_seed: int) -> int:
        """Return the original batch's learner seed advanced to this chunk."""
        batch_offset = self.offset - self.batch_start
        return sample_seed + batch_offset * 2 + self.seat * self.batch_count + self.batch_start


def allocate_games(
    opponents: Sequence[str], weights: dict[str, float], games: int
) -> dict[str, int]:
    """Allocate exact game count in seat-balanced pairs, including zero weights."""
    import math

    if games < 2 or games % 2:
        raise ValueError("Total games must be a positive even number")
    if (
        set(weights) != set(opponents)
        or any(not math.isfinite(v) or v < 0 for v in weights.values())
        or sum(weights.values()) <= 0
    ):
        raise ValueError("Finite nonnegative weights required for each opponent")
    exact = [games // 2 * weights[n] / sum(weights.values()) for n in opponents]
    pairs = [math.floor(v) for v in exact]
    for i in sorted(range(len(pairs)), key=lambda i: (-(exact[i] - pairs[i]), i))[
        : games // 2 - sum(pairs)
    ]:
        pairs[i] += 1
    return {n: 2 * p for n, p in zip(opponents, pairs)}


def split_rollout_jobs(batches: Sequence[RolloutJob], chunk_games: int) -> list[RolloutJob]:
    """Split seat batches into replay-directory-safe, deterministically seeded chunks."""
    if chunk_games < 1:
        raise ValueError("rollout chunk games must be positive")
    jobs = []
    for batch in batches:
        for start in range(0, batch.count, chunk_games):
            jobs.append(
                RolloutJob(
                    batch.opponent,
                    batch.seat,
                    min(chunk_games, batch.count - start),
                    batch.offset + start,
                    batch.count,
                    start,
                )
            )
    return jobs


def collect(
    checkpoint: Path,
    output: Path,
    binary: Path,
    gbdt_model: Path | None = None,
    opponents: Sequence[str] | None = None,
    games_per_opponent: int | None = None,
    seed: int = 202640000,
    sample_seed: int = 202650000,
    temperature: float = 1.0,
    workers: int = 2,
    *,
    games: int = 5000,
    extract_workers: int = 1,
    rollout_chunk_games: int = 64,
    audit_threads: int = 1,
    opponent_weights: dict[str, float] | None = None,
    opponent_models: dict[str, str] | None = None,
    hand_labels: bool = False,
    opponent_agents: dict[str, str] | None = None,
    scratch: Path | None = None,
    audit_decisions: int = 2048,
    json_replays: bool = False,
    prize_reward: float = 0.0,
) -> dict[str, Any]:
    """Freeze a policy, collect fresh sampled matches, and audit its behavior statistics.

    Learner decisions go to binary chunks under `scratch` (default `output/bin`; use
    node-local disk). The behavior audit recomputes `audit_decisions` evenly spaced decisions
    (0 = all); the full C++/Python parity gate is `ppo/scripts/parity.py`, run on code changes.
    `hand_labels` adds the opponent's hand at its next decision to the index (training targets
    only). `json_replays` also writes the JSON replays that parity.py compares against.
    """
    if DEFAULTS["reward"] != {"win": 1.0, "draw": 0.0, "loss": -1.0, "intermediate": 0.0}:
        raise ValueError("Only terminal win/draw/loss rewards are supported")
    opponents = DEFAULTS["opponents"] if opponents is None else opponents
    if (
        not opponents
        or len(set(opponents)) != len(opponents)
        or set(opponents) - set(DEFAULTS["opponents"]) - set(opponent_models or {})
    ):
        raise ValueError("Unknown/duplicate opponent")
    if any(not isinstance(n, str) or not n or not n.replace("_", "").isalnum() for n in opponents):
        raise ValueError("Opponent aliases must be identifiers")
    if workers < 1:
        raise ValueError("Use positive workers")
    if extract_workers < 1:
        raise ValueError("Use positive extract workers")
    if rollout_chunk_games < 1:
        raise ValueError("Use positive rollout chunk games")
    if audit_threads < 1:
        raise ValueError("Use positive audit threads")
    if audit_decisions < 0:
        raise ValueError("Use nonnegative audit decisions (0 = all)")
    if games_per_opponent is not None and (games_per_opponent < 2 or games_per_opponent % 2):
        raise ValueError("Use a positive even game count per opponent")
    if not 0 < temperature < 100 or not 0 <= seed <= 2**32 - 1 or not 0 <= sample_seed <= 2**32 - 1:
        raise ValueError("Invalid temperature/seeds")
    weights = (
        {n: DEFAULTS["opponent_weights"].get(n, 1.0) for n in opponents}
        if opponent_weights is None
        else opponent_weights
    )
    if games_per_opponent is not None and opponent_weights is not None:
        raise ValueError("Use total --games with weighted opponents")
    allocation = (
        allocate_games(opponents, weights, games)
        if games_per_opponent is None
        else {n: games_per_opponent for n in opponents}
    )
    total = sum(allocation.values())
    opponent_models = {} if opponent_models is None else opponent_models
    opponent_agents = {} if opponent_agents is None else opponent_agents
    if set(opponent_models) - set(opponents) or "self" in opponent_models:
        raise ValueError("Invalid fixed opponent models")
    if set(opponent_agents) - set(opponents) or "self" in opponent_agents:
        raise ValueError("Invalid opponent agent mapping")
    if any(agent not in KNOWN_AGENTS for agent in opponent_agents.values()):
        raise ValueError("Unknown opponent agent")
    if seed + total > 2**32 or sample_seed + 2 * total > 2**32:
        raise ValueError("Seed range overflow")
    if (
        allocation.get("mega_lucario_gbdt", 0) > 0
        and "mega_lucario_gbdt" not in opponent_models
        and gbdt_model is None
    ):
        raise ValueError("GBDT opponent requires --gbdt-model")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Rollout output must be empty")
    model, payload = load_checkpoint(checkpoint, CONTRACT_ID, DECK_COUNTS, NAMES)
    if model.value_head is None:
        raise ValueError("Run ppo/scripts/initialize.py first")
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / "bin" if scratch is None else scratch
    if scratch.exists() and any(scratch.iterdir()):
        raise ValueError("Rollout scratch must be empty")
    export(checkpoint, output / "behavior.bin")
    cards_file = scratch / "card_metadata.json"  # card kinds for the hand labels
    if hand_labels:
        scratch.mkdir(parents=True, exist_ok=True)
    batches = []
    offset = 0
    for opponent in opponents:
        for seat in (0, 1):
            count = allocation[opponent] // 2
            if count:
                batches.append(RolloutJob(opponent, seat, count, offset, count, 0))
            offset += count
    jobs = split_rollout_jobs(batches, rollout_chunk_games)
    print(
        f"PPO rollout collection start: {total} games across {len(jobs)} chunks "
        f"with {workers} workers",
        flush=True,
    )

    def run(job: RolloutJob) -> list[dict[str, Any]]:
        """Run and validate one sampled opponent/seat match batch."""
        opponent, seat, count, offset = job.opponent, job.seat, job.count, job.offset
        if opponent in opponent_agents:
            rival = opponent_agents[opponent]
        elif opponent == "self" or opponent in opponent_models:
            rival = "mega_lucario_transformer"
        else:
            rival = opponent
        names = (
            ["mega_lucario_transformer", rival]
            if seat == 0
            else [rival, "mega_lucario_transformer"]
        )
        group, chunk = f"{opponent}-seat{seat}", f"chunk-{job.batch_start:06d}"
        rollout_file = scratch / group / f"{chunk}.bin"
        command = [
            str(binary.resolve()),
            "--games",
            str(count),
            "--seed",
            str(seed + offset),
            "--temperature",
            str(temperature),
            "--rollout-bin",
            str(rollout_file),
        ]
        if hand_labels:
            command += ["--rollout-hands", "1"]
            if job is jobs[0]:
                command += ["--metadata", str(cards_file)]
        if json_replays:
            command += ["--replay-dir", str(output / "replays" / group / chunk)]
        for side, name in enumerate(names):
            letter = "a" if side == 0 else "b"
            deck = deck_for_agent(name)
            command += [
                f"--agent-{letter}",
                name,
                f"--deck-{letter}",
                str(ROOT / f"src/agents/{deck}/deck.csv"),
            ]
            if side != seat and opponent in opponent_models:
                command += [f"--model-{letter}", str(Path(opponent_models[opponent]).resolve())]
            elif name == "mega_lucario_transformer":
                command += [
                    f"--model-{letter}",
                    str((output / "behavior.bin").resolve()),
                    f"--sample-seed-{letter}",
                    str(job.learner_sample_seed(sample_seed)),
                ]
            elif name == "mega_lucario_gbdt":
                assert gbdt_model is not None
                command += [f"--model-{letter}", str(gbdt_model.resolve())]
        log_dir = output / "logs" / f"{opponent}-seat{seat}"
        log_dir.mkdir(parents=True, exist_ok=True)
        prefix = log_dir / f"chunk-{job.batch_start:06d}"
        stdout_path = prefix.with_suffix(".stdout.log")
        stderr_path = prefix.with_suffix(".stderr.log")
        # Increased the minimum from 300 to 600 seconds after rollout timeouts.
        timeout = max(600, count * 10)
        started = time.monotonic()
        with (
            prefix.with_suffix(".debug.jsonl").open("w") as debug,
            stdout_path.open("w") as stdout,
            stderr_path.open("w") as stderr,
        ):

            def log_event(event: str, **details: Any) -> None:
                """Flush per-job diagnostics so interrupted runs retain progress."""
                debug.write(
                    json.dumps(
                        dict(
                            event=event,
                            unix_time=time.time(),
                            elapsed_seconds=time.monotonic() - started,
                            **details,
                        )
                    )
                    + "\n"
                )
                debug.flush()

            log_event("start", command=command, timeout_seconds=timeout)
            with subprocess.Popen(command, stdout=stdout, stderr=stderr, text=True) as process:
                log_event("spawn", pid=process.pid)
                try:
                    while True:
                        remaining = timeout - (time.monotonic() - started)
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout)
                        try:
                            returncode = process.wait(timeout=min(30, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            log_event(
                                "progress",
                                pid=process.pid,
                                rollout_bytes=rollout_file.stat().st_size
                                if rollout_file.exists()
                                else 0,
                                stdout_bytes=stdout_path.stat().st_size,
                                stderr_bytes=stderr_path.stat().st_size,
                            )
                except BaseException as error:
                    process.kill()
                    process.wait()
                    log_event("aborted", error=repr(error), returncode=process.returncode)
                    raise
                log_event("exit", returncode=returncode)
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
        records = [json.loads(line) for line in stdout_path.read_text().splitlines()]
        if len(records) != count or any(r["agent_errors"] or r["engine_errors"] for r in records):
            raise ValueError("PPO game errors")
        print(f"Collected {opponent} seat {seat}: {count} games", flush=True)
        return records

    started = time.monotonic()
    timings: dict[str, float] = {}

    rows_by_job: list[list[dict[str, Any]] | None] = [None] * len(jobs)
    completed_games = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, job): i for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            index = futures[future]
            rows_by_job[index] = future.result()
            opponent, seat, count = jobs[index].opponent, jobs[index].seat, jobs[index].count
            completed_games += count
            percent = 100 * completed_games / total
            print(
                f"PPO rollout progress: {completed_games}/{total} games "
                f"({percent:.1f}%) after {opponent} seat {seat}",
                flush=True,
            )
    # Tag each game with its opponent and learner seat for per-opponent health checks.
    results = [
        dict(r, opponent=jobs[i].opponent, learner_seat=jobs[i].seat)
        for i, rows in enumerate(rows_by_job)
        if rows is not None
        for r in rows
    ]
    timings["games"] = time.monotonic() - started
    print("PPO rollout index start", flush=True)
    stage = time.monotonic()
    files = [
        BinFile(
            scratch / f"{j.opponent}-seat{j.seat}" / f"chunk-{j.batch_start:06d}.bin",
            f"{j.opponent}-seat{j.seat}",
            f"chunk-{j.batch_start:06d}",
        )
        for j in jobs
    ]
    rollout_index, manifest = build_index(
        files,
        sha256(checkpoint),
        temperature,
        extract_workers,
        prize_reward=prize_reward,
        hand_cards=json.loads(cards_file.read_text()) if hand_labels else None,
    )
    manifest["contract_id"] = CONTRACT_ID
    np.savez(output / "index.npz", **rollout_index)  # type: ignore[arg-type]
    manifest["index_sha256"] = sha256(output / "index.npz")
    timings["index"] = time.monotonic() - stage
    print("PPO rollout behavior audit start", flush=True)
    stage = time.monotonic()
    decisions = manifest["decisions"]
    audited = (
        np.arange(decisions)
        if audit_decisions == 0 or audit_decisions >= decisions
        else np.unique(np.linspace(0, decisions - 1, audit_decisions, dtype=np.int64))
    )
    sample = gather(rollout_index, [Path(f["path"]) for f in manifest["bin_files"]], audited)
    manifest["audit"] = dict(
        audit_behavior(model, sample, temperature, threads=audit_threads),
        sampled=len(audited) < decisions,
        selection="evenly spaced over decisions in rollout order",
    )
    timings["audit"] = time.monotonic() - stage
    manifest["behavior_bin_sha256"] = sha256(output / "behavior.bin")
    manifest["timings"] = timings
    manifest["collection"] = dict(
        opponents=opponents,
        games_per_opponent=games_per_opponent,
        total_games=total,
        opponent_weights=weights,
        opponent_agents=opponent_agents,
        allocated_games=allocation,
        fixed_model_sha256={n: sha256(p) for n, p in opponent_models.items()},
        game_fraction={n: allocation[n] / total for n in opponents},
        seed=seed,
        sample_seed=sample_seed,
        temperature=temperature,
        workers=workers,
        extract_workers=extract_workers,
        rollout_chunk_games=rollout_chunk_games,
        audit_threads=audit_threads,
        audit_decisions=audit_decisions,
        gbdt_model_sha256=sha256(gbdt_model) if gbdt_model else None,
        reward=DEFAULTS["reward"],
        prize_reward=prize_reward,
        timestep=(
            f"one learner decision, sum prefix logp; milestone prize shaping ({prize_reward})"
            if prize_reward > 0.0
            else "one learner decision, sum prefix logp; terminal-only reward"
        ),
    )
    manifest["arena_results"] = results
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                games=total,
                episodes=len(manifest["episodes"]),
                decisions=manifest["decisions"],
                audit=manifest["audit"],
            )
        ),
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--binary", type=Path, default=ROOT / "build/arena_cpp")
    p.add_argument("--gbdt-model", type=Path)
    p.add_argument("--opponents", nargs="+", default=DEFAULTS["opponents"])
    p.add_argument("--games-per-opponent", type=int)
    p.add_argument("--games", type=int, default=DEFAULTS["games_per_cycle"])
    p.add_argument(
        "--opponent-config",
        type=Path,
        help="JSON with weights and optional models (named fixed Transformer bins)",
    )
    p.add_argument("--seed", type=int, default=202640000)
    p.add_argument("--sample-seed", type=int, default=202650000)
    p.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--extract-workers", type=int, default=1)
    p.add_argument("--rollout-chunk-games", type=int, default=64)
    p.add_argument("--audit-threads", type=int, default=1)
    p.add_argument(
        "--hand-labels", action="store_true", help="store opponent-hand labels in index.npz"
    )
    p.add_argument("--audit-decisions", type=int, default=2048, help="0 = all decisions")
    p.add_argument("--scratch-dir", type=Path, help="Binary chunks (default: <output>/bin)")
    p.add_argument("--json-replays", action="store_true", help="Also write JSON replays")
    p.add_argument(
        "--prize-reward",
        type=float,
        default=0.0,
        help="Milestone-advance reward per prize card taken (0=off, max 1/6)",
    )
    a = p.parse_args()
    roster = json.loads(a.opponent_config.read_text()) if a.opponent_config else {}
    collect(
        a.checkpoint,
        a.output_dir,
        a.binary,
        a.gbdt_model,
        a.opponents,
        a.games_per_opponent,
        a.seed,
        a.sample_seed,
        a.temperature,
        a.workers,
        games=a.games,
        extract_workers=a.extract_workers,
        rollout_chunk_games=a.rollout_chunk_games,
        audit_threads=a.audit_threads,
        opponent_weights=roster.get("weights"),
        opponent_models=roster.get("models"),
        hand_labels=a.hand_labels,
        opponent_agents=roster.get("agents"),
        scratch=a.scratch_dir,
        audit_decisions=a.audit_decisions,
        json_replays=a.json_replays,
        prize_reward=a.prize_reward,
    )
