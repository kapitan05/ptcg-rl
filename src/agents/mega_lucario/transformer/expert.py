"""Matchup-expert deck detection, `.expert` config I/O, NumPy router, and C++ parity audit.

All four official decks have completely disjoint Pokemon and basic Energy card IDs
(verified by unit tests against `src/agents/*/deck.csv`). Inspecting only strictly public
opponent zones (`active`, `bench`, attached `energyCards`/`tools`/`preEvolution`, `discard`)
identifies the opponent's deck on turn 1 with zero hidden information, allowing a generalist
champion to route a known matchup (e.g. Dragapult) to a fine-tuned specialist checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from agents.mega_lucario.transformer.numpy_model import NumpyTransformer

DECKS = ("mega_lucario", "dragapult", "iono", "mega_abomasnow")
# Exclusive signature card IDs per official deck (identical to cpp/expert_policy.h).
EXCLUSIVE_CARDS: dict[str, frozenset[int]] = {
    "mega_lucario": frozenset(
        {6, 673, 674, 675, 676, 677, 678, 1102, 1123, 1141, 1142, 1159, 1252}
    ),
    "dragapult": frozenset(
        {2, 5, 119, 120, 121, 140, 184, 235, 1071, 1079, 1080, 1120, 1156, 1198, 1210, 1256}
    ),
    "iono": frozenset({4, 265, 268, 269, 270, 271, 1110, 1118, 1233, 1254}),
    "mega_abomasnow": frozenset({3, 721, 722, 723, 1126, 1262}),
}


def detect_opponent_deck(obs: Mapping[str, Any]) -> str | None:
    """Identify the opponent's official deck from strictly public cards, or None if unknown."""
    cur = obs["current"]
    opp = cur["players"][1 - cur["yourIndex"]]
    ids: list[int] = []
    for zone in ("active", "bench"):
        for card in opp.get(zone) or ():
            if not card:
                continue
            if "id" in card:
                ids.append(int(card["id"]))
            for sub in ("energyCards", "tools", "preEvolution"):
                for attached in card.get(sub) or ():
                    if attached and "id" in attached:
                        ids.append(int(attached["id"]))
    for card in opp.get("discard") or ():
        if card and "id" in card:
            ids.append(int(card["id"]))
    best: str | None = None
    best_count = 0
    tie = False
    for name in DECKS:
        sigs = EXCLUSIVE_CARDS[name]
        count = sum(1 for cid in ids if cid in sigs)
        if count > best_count:
            best = name
            best_count = count
            tie = False
        elif count > 0 and count == best_count:
            tie = True
    return best if best_count > 0 and not tie else None


def parse_expert_config(path: Path) -> tuple[Path, dict[str, Path]]:
    """Read a `key=path` `.expert` router file, resolving relative paths against its parent."""
    base = path.parent
    default: Path | None = None
    experts: dict[str, Path] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid expert config line: {line}")
        key, val = (part.strip() for part in line.split("=", 1))
        if not val:
            raise ValueError(f"Empty model path in expert config: {key}")
        target = Path(val)
        if not target.is_absolute():
            target = (base / target).resolve()
        if key == "default":
            default = target
        elif key in EXCLUSIVE_CARDS:
            experts[key] = target
        else:
            raise ValueError(f"Unknown deck key in expert config: {key}")
    if default is None:
        raise ValueError(f"Expert config missing default=...: {path}")
    return default, experts


def write_expert_config(output: Path, default: Path, experts: Mapping[str, Path]) -> Path:
    """Write a `.expert` router file mapping `default` and matchup-specific `.bin` models."""
    for deck in experts:
        if deck not in EXCLUSIVE_CARDS:
            raise ValueError(f"Unknown deck key: {deck}")
    lines = [
        "# Mega Lucario matchup expert router (ptcg-expert-v1)",
        f"default={default.resolve()}",
    ]
    for deck, model in sorted(experts.items()):
        lines.append(f"{deck}={model.resolve()}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    return output


class ExpertRouter:
    """Sticky per-game router over a default NumPyTransformer and matchup specialists."""

    def __init__(
        self, default: NumpyTransformer, experts: Mapping[str, NumpyTransformer] | None = None
    ) -> None:
        """Bind the default champion and optional per-deck specialists."""
        self.default = default
        self.experts = dict(experts or {})
        self.locked_deck: str | None = None
        self.first_detection_turn: int | None = None
        self.decisions_by_model: Counter[str] = Counter()

    def reset(self) -> None:
        """Reset sticky per-game detection state."""
        self.locked_deck = None
        self.first_detection_turn = None

    def active_model(self, obs: Mapping[str, Any]) -> tuple[str, NumpyTransformer]:
        """Return `(model_label, model)` for this observation, updating sticky game state."""
        cur = obs["current"]
        opp = cur["players"][1 - cur["yourIndex"]]
        if cur["turn"] == 0 and not any(opp.get(z) for z in ("active", "bench", "discard")):
            self.reset()
        if self.locked_deck is None:
            detected = detect_opponent_deck(obs)
            if detected is not None:
                self.locked_deck = detected
                self.first_detection_turn = int(cur["turn"])
        if self.locked_deck is not None and self.locked_deck in self.experts:
            label = f"expert:{self.locked_deck}"
            self.decisions_by_model[label] += 1
            return label, self.experts[self.locked_deck]
        self.decisions_by_model["default"] += 1
        return "default", self.default

    def decide(self, obs: dict[str, Any], table: dict[int, dict[str, Any]]) -> list[int]:
        """Route to the active model and return its greedy selection."""
        from agents.mega_lucario.transformer.numpy_model import decide as tfm_decide

        _, model = self.active_model(obs)
        return tfm_decide(model, obs, table)


def audit_router_replays(
    default: NumpyTransformer,
    experts: Mapping[str, NumpyTransformer],
    replay_dir: Path,
    agent_name: str = "mega_lucario_expert",
) -> dict[str, Any]:
    """Check C++ vs Python action parity and measure turn-of-detection observability per deck."""
    replays = sorted(replay_dir.rglob("game-*.jsonl"))
    if not replays:
        raise ValueError(f"No replays under {replay_dir}")
    total_decisions = mismatches = 0
    by_rival: dict[str, dict[str, Any]] = {}
    for path in replays:
        table = {
            c["cardId"]: c for c in json.loads((path.parent / "card_metadata.json").read_text())
        }
        router = ExpertRouter(default, experts)
        rival = "unknown"
        for line in path.open():
            rec = json.loads(line)
            if rec.get("type") == "header":
                agents = rec["agents"]
                rival = next((a for a in agents if a != agent_name), agents[0])
                continue
            if rec.get("type") != "decision" or rec.get("agent") != agent_name:
                continue
            got = router.decide(rec["observation"], table)
            total_decisions += 1
            if got != rec["action"]:
                mismatches += 1
        stats = by_rival.setdefault(
            rival, dict(games=0, detected=Counter(), turns=[], routed_decisions=Counter())
        )
        stats["games"] += 1
        stats["detected"][router.locked_deck or "none"] += 1
        if router.first_detection_turn is not None:
            stats["turns"].append(router.first_detection_turn)
        stats["routed_decisions"].update(router.decisions_by_model)
    summary: dict[str, Any] = {}
    for rival, s in sorted(by_rival.items()):
        turns = s["turns"]
        summary[rival] = dict(
            games=s["games"],
            detected=dict(s["detected"]),
            mean_first_turn=(sum(turns) / len(turns)) if turns else None,
            max_first_turn=max(turns) if turns else None,
            routed_decisions=dict(s["routed_decisions"]),
        )
    return dict(
        replays=len(replays),
        decisions=total_decisions,
        action_mismatches=mismatches,
        passed=mismatches == 0 and total_decisions > 0,
        by_rival=summary,
    )


def main() -> None:
    """CLI: write a `.expert` file or audit router parity against C++ replays."""
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "src"))
    from agents.mega_lucario.transformer.numpy_model import NumpyTransformer, export_npz

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="Write a .expert config file")
    w.add_argument("--default", type=Path, required=True)
    w.add_argument("--expert", action="append", default=[], help="deck=path.bin")
    w.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("audit", help="Verify C++ vs Python router parity on replays")
    a.add_argument("--default-checkpoint", type=Path, required=True)
    a.add_argument("--expert-checkpoint", action="append", default=[], help="deck=path.pt")
    a.add_argument("--replay-dir", type=Path, required=True)
    a.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.cmd == "write":
        mapping = dict(item.split("=", 1) for item in args.expert)
        path = write_expert_config(args.out, args.default, {k: Path(v) for k, v in mapping.items()})
        print(path)
        return
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        d_npz = Path(tmp) / "default.npz"
        export_npz(args.default_checkpoint, d_npz)
        default_m = NumpyTransformer.load(d_npz)
        expert_ms: dict[str, NumpyTransformer] = {}
        for item in args.expert_checkpoint:
            deck, ckpt = item.split("=", 1)
            e_npz = Path(tmp) / f"{deck}.npz"
            export_npz(Path(ckpt), e_npz)
            expert_ms[deck] = NumpyTransformer.load(e_npz)
        report = audit_router_replays(default_m, expert_ms, args.replay_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
