"""Extract hidden-opponent-hand labels from arena replays (training targets only, never model input).

For every decision of the learner seat, the opponent's hand is hidden (``hand`` is null). The same replay holds
the opponent's own decisions, where that hand is visible. The label for our decision is the opponent's hand at
their *next* decision. An extra "stable" label keeps the cards (matched by ``serial``) present in their hand at
both their previous and next decision.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import bisect
import json
from collections import Counter
from typing import TYPE_CHECKING

from agents.mega_lucario.replay import decisions, inspect_replay

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

KINDS = (
    "pokemon_basic",
    "pokemon_evolved",
    "item",
    "tool",
    "supporter",
    "stadium",
    "energy_basic",
    "energy_special",
)
CARD_TYPE_KIND = {
    1: "item",
    2: "tool",
    3: "supporter",
    4: "stadium",
    5: "energy_basic",
    6: "energy_special",
}


def card_kinds(metadata: list[dict[str, Any]]) -> tuple[dict[int, str], set[int]]:
    """Map card id to one kind in ``KINDS`` and return the set of ex Pokemon ids (an overlapping tag)."""
    kinds: dict[int, str] = {}
    for card in metadata:
        if card["cardType"] == 0:
            kinds[card["cardId"]] = (
                "pokemon_basic" if card["evolutionType"] == 1 else "pokemon_evolved"
            )
        else:
            kinds[card["cardId"]] = CARD_TYPE_KIND[card["cardType"]]
    return kinds, {c["cardId"] for c in metadata if c["ex"] or c["megaEx"]}


def visible_cards(current: dict[str, Any], player: int) -> Counter[int]:
    """Count the ``player`` cards everyone can see: Pokemon in play with everything under/on them, discard, stadium."""
    seen: Counter[int] = Counter()
    state = current["players"][player]
    for pokemon in [*state["active"], *state["bench"]]:
        if pokemon is None:  # face-down Pokemon during setup
            continue
        seen[pokemon["id"]] += 1
        for key in ("preEvolution", "energyCards", "tools"):
            seen.update(card["id"] for card in pokemon[key])
    seen.update(card["id"] for card in state["discard"])
    seen.update(card["id"] for card in current["stadium"] if card["playerIndex"] == player)
    return seen


def kind_counts(cards: Counter[int], kinds: dict[int, str], ex: set[int]) -> dict[str, int]:
    """Group per-card counts into ``KINDS`` plus the overlapping ``pokemon_ex`` tag."""
    out = dict.fromkeys((*KINDS, "pokemon_ex"), 0)
    for card_id, n in cards.items():
        out[kinds[card_id]] += n
        out["pokemon_ex"] += n * (card_id in ex)
    return out


def label_rows(
    records: list[dict[str, Any]],
    header: dict[str, Any],
    kinds: dict[int, str],
    ex: set[int],
    learner: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one label row per decision with a hidden opponent hand and a later opponent decision.

    ``learner`` keeps only decisions of seats whose agent has this name (None keeps both seats).
    """
    own: dict[int, tuple[list[int], list[list[dict[str, int]]]]] = {0: ([], []), 1: ([], [])}
    for record in records:
        seat = record["seat"]
        own[seat][0].append(record["step"])
        own[seat][1].append(record["observation"]["current"]["players"][seat]["hand"])
    for record in records:
        seat, opp = record["seat"], 1 - record["seat"]
        if learner is not None and header["agents"][seat] != learner:
            continue
        current = record["observation"]["current"]
        if current["players"][opp]["hand"] is not None:
            continue
        steps, hands = own[opp]
        after = bisect.bisect_right(steps, record["step"])
        if after == len(steps):
            continue  # opponent never decides again: no answer
        before = after - 1
        label_hand = hands[after]
        label = Counter(card["id"] for card in label_hand)
        stable = None
        if before >= 0:
            previous = {card["serial"] for card in hands[before]}
            stable = Counter(card["id"] for card in label_hand if card["serial"] in previous)
        raw = Counter(header["decks"][opp])
        raw.subtract(visible_cards(current, opp))
        raw.subtract(label)
        conflict = -sum(
            n for n in raw.values() if n < 0
        )  # cards seen now but also in the later hand
        unseen = +raw  # keeps only positive counts
        state = current["players"][opp]
        yield {
            "game": header["game"],
            "step": record["step"],
            "seat": seat,
            "opponent": header["agents"][opp],
            "label_step": steps[after],
            "hand_count_now": state["handCount"],
            "hand_count_label": len(label_hand),
            "deck_count": state["deckCount"],
            "prizes_left": len(state["prize"]),
            "conflict": conflict,
            "hand": dict(sorted(label.items())),
            "hand_kinds": kind_counts(label, kinds, ex),
            "stable_hand": None if stable is None else dict(sorted(stable.items())),
            "unseen": dict(sorted(unseen.items())),
            "unseen_kinds": kind_counts(unseen, kinds, ex),
        }


def replay_labels(path: Path, learner: str | None = None) -> Iterator[dict[str, Any]]:
    """Validate one replay and yield its label rows."""
    header, _ = inspect_replay(path)
    kinds, ex = card_kinds(json.loads((path.parent / "card_metadata.json").read_text()))
    yield from label_rows(list(decisions(path)), header, kinds, ex, learner)


def summarize(rows: list[dict[str, Any]]) -> str:
    """Return the sanity statistics that expose label bugs (conflicts, hand-size change, accounting)."""
    n = len(rows)
    if not n:
        return "no rows"
    hand_diff = Counter(r["hand_count_label"] - r["hand_count_now"] for r in rows)
    accounting = Counter(
        sum(r["unseen"].values())
        - (r["deck_count"] + r["prizes_left"])
        + (r["hand_count_label"] - r["hand_count_now"])
        for r in rows
    )
    by_opponent = Counter(r["opponent"] for r in rows)
    return "\n".join(
        [
            f"rows: {n}",
            f"rows per opponent: {dict(sorted(by_opponent.items()))}",
            f"rows with conflict>0: {sum(r['conflict'] > 0 for r in rows)}",
            f"hand size (label - now): {dict(sorted(hand_diff.items()))}",
            f"unseen - (deck+prizes) + hand change (0 = exact): {dict(sorted(accounting.items()))}",
        ]
    )


def main() -> None:
    """Write label rows (JSON lines) for every ``game-*.jsonl`` under the given replay folders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "replays", nargs="+", type=Path, help="replay files or folders searched recursively"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output .jsonl (keep it outside Git)"
    )
    parser.add_argument(
        "--learner",
        default="mega_lucario_transformer",
        help="label only this agent's decisions ('all' = both seats)",
    )
    args = parser.parse_args()
    learner = None if args.learner == "all" else args.learner
    files = sorted(
        f for p in args.replays for f in ([p] if p.is_file() else p.rglob("game-*.jsonl"))
    )
    rows: list[dict[str, Any]] = []
    skipped = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for file in files:
            try:
                for row in replay_labels(file, learner):
                    out.write(json.dumps({"replay": str(file), **row}) + "\n")
                    rows.append(row)
            except ValueError as error:
                skipped += 1
                print(f"skip: {error}", file=sys.stderr)
    print(f"{len(files) - skipped} replays ({skipped} skipped) -> {args.out}")
    print(summarize(rows))


if __name__ == "__main__":
    main()
