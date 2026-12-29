"""Memory of one player's game: what changed since that player's previous decisions.

The observation shows only the current table. `History` compares it with the table at the
previous decision and keeps a few counters about the opponent's latest turn. It reads only
fields that the C++ arena also exposes, so training and play can compute identical numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

LOG_TURN_START = 2
LOG_OPPONENT_DRAW = 5
LOG_ATTACK = 15
HAND = 2  # area code in card-move events
# Card kinds (`cardType` in the card metadata) counted in the opponent's discard pile.
KINDS = dict(item=(1,), supporter=(3,), energy=(5, 6), pokemon=(0,))
# Order of `History.values`; part of the token contract.
NAMES = (
    "turn_damage",
    "game_damage",
    "attacked",
    "game_attacks",
    "opponent_prizes_taken",
    "my_prizes_taken",
    "hand_change",
    *(f"discarded_{kind}" for kind in KINDS),
)


def opponent_turn(current: dict[str, Any]) -> int:
    """Number of the opponent's latest turn (running or finished); 0 if there was none."""
    turn = current["turn"]
    if turn <= 0:
        return 0
    mine = (turn % 2 == 1) == (current["firstPlayer"] == current["yourIndex"])
    return turn - 1 if mine else turn


def in_play(player: dict[str, Any]) -> list[dict[str, Any]]:
    """Visible Pokémon of one player: the active one first, then the bench."""
    return [c for c in [*player["active"][:1], *player["bench"]] if c]


def lineage(card: dict[str, Any]) -> set[int]:
    """Serials of a Pokémon and the cards under it: evolving changes the top serial."""
    return {card["serial"], *(c["serial"] for c in card.get("preEvolution", []) if c)}


def hand_change_before_turn(obs: dict[str, Any]) -> int:
    """Change of the opponent's hand after my last decision but before their turn started.

    Examples: they place Pokémon after my last setup decision, or draw because of my attack.
    """
    change = 0
    for log in obs["logs"]:
        if log["type"] == LOG_TURN_START:
            break
        if log["type"] == LOG_OPPONENT_DRAW:
            change += 1
        elif log.get("playerIndex") == 1 - obs["current"]["yourIndex"]:
            change += (log.get("toArea") == HAND) - (log.get("fromArea") == HAND)
    return change


class History:
    """Counters for one seat in one game. Call `update` exactly once per decision.

    My attack ends my turn, so its side effects (e.g. recoil on a surviving attacker) usually
    reach the next decision together with the opponent's turn and are counted with it.
    """

    def __init__(self) -> None:
        """Start with empty memory."""
        self.reset()

    def reset(self) -> None:
        """Forget everything; call at the start of every game."""
        self.seen = False
        self.opponent_turn = 0
        self.was_opponent_turn = False
        # My Pokémon at the previous decision: (serials, hp, damage on it).
        self.pokemon: list[tuple[set[int], int, int]] = []
        self.turn_damage = 0
        self.game_damage = 0
        self.hits: list[tuple[set[int], int]] = []  # (serials, damage) in the latest turn
        self.attacked = 0
        self.game_attacks = 0
        self.opponent_hand = 0
        self.hand_change = 0
        self.prizes_left = (0, 0)  # mine, opponent's
        self.opponent_prizes_taken = 0
        self.my_prizes_taken = 0
        self._my_prizes_pending = 0
        self.opponent_discard: set[int] = set()  # serials
        self.discarded = dict.fromkeys(KINDS, 0)

    def update(self, obs: dict[str, Any], cards: dict[int, dict[str, Any]]) -> None:
        """Compare this decision's table with the previous one, then remember it.

        `cards` is the card metadata by card id, the same table that `tokenize` uses.
        """
        cur = obs["current"]
        me, opponent = cur["players"][cur["yourIndex"]], cur["players"][1 - cur["yourIndex"]]
        latest = opponent_turn(cur)
        new_turn = latest != self.opponent_turn
        if new_turn:
            self.turn_damage = 0
            self.hits = []
            self.attacked = 0
            self.hand_change = 0
            self.opponent_prizes_taken = 0
            self.discarded = dict.fromkeys(KINDS, 0)
        prizes = (len(me["prize"]), len(opponent["prize"]))
        # Taking a prize shrinks your own pile; dealing prizes at setup grows it.
        taken = max(0, self.prizes_left[0] - prizes[0])
        if self.was_opponent_turn:  # e.g. their Pokémon knocked itself out
            self.my_prizes_taken += taken
        else:
            self._my_prizes_pending += taken
        if new_turn:  # my turn has ended, so its prize count is final
            self.my_prizes_taken, self._my_prizes_pending = self._my_prizes_pending, 0
        attacks = sum(
            log["type"] == LOG_ATTACK and log["playerIndex"] != cur["yourIndex"]
            for log in obs["logs"]
        )
        self.game_attacks += attacks
        self.attacked = int(self.attacked or attacks > 0)
        # A Pokémon that left play and is played again later starts without its old hits.
        alive = set().union(*(lineage(c) for c in in_play(me)))
        self.hits = [hit for hit in self.hits if hit[0] & alive]
        # Changes made during my own turn are not the opponent's doing.
        if self.seen and (new_turn or self.was_opponent_turn):
            self._add_damage(me)
            self.hand_change += opponent["handCount"] - self.opponent_hand
            if new_turn:
                self.hand_change -= hand_change_before_turn(obs)
            self.opponent_prizes_taken += max(0, self.prizes_left[1] - prizes[1])
            for card in opponent["discard"]:
                if card and card["serial"] not in self.opponent_discard:
                    for kind, types in KINDS.items():
                        self.discarded[kind] += cards[card["id"]]["cardType"] in types
        self.pokemon = [(lineage(c), c["hp"], max(0, c["maxHp"] - c["hp"])) for c in in_play(me)]
        self.opponent_discard = {c["serial"] for c in opponent["discard"] if c}
        self.opponent_hand = opponent["handCount"]
        self.prizes_left = prizes
        self.opponent_turn = latest
        self.was_opponent_turn = cur["turn"] > 0 and cur["turn"] == latest
        self.seen = True

    def _add_damage(self, me: dict[str, Any]) -> None:
        """Add damage to my Pokémon; a knocked-out one counts with the HP it had left."""
        alive: set[int] = set()
        for card in in_play(me):
            serials = lineage(card)
            alive |= serials
            before = sum(old for others, _, old in self.pokemon if others & serials)
            damage = max(0, max(0, card["maxHp"] - card["hp"]) - before)
            if damage:
                self.hits.append((serials, damage))
                self._count(damage)
        discarded = {c["serial"] for c in me["discard"] if c}
        for serials, hp, _ in self.pokemon:
            if not serials & alive and serials & discarded:
                self._count(hp)

    def _count(self, damage: int) -> None:
        """Add damage to the per-turn and per-game totals."""
        self.turn_damage += damage
        self.game_damage += damage

    def values(self) -> list[int]:
        """Raw numbers for the Global row, in the order of `NAMES`.

        `discarded_*` counts cards still in the pile: one that was discarded and taken back
        before my next decision, or taken back and discarded again, is not visible.
        """
        return [
            self.turn_damage,
            self.game_damage,
            self.attacked,
            self.game_attacks,
            self.opponent_prizes_taken,
            self.my_prizes_taken,
            self.hand_change,
            *self.discarded.values(),
        ]

    def board_damage(self, obs: dict[str, Any]) -> list[int]:
        """Damage taken in the opponent's latest turn, for each of my six Board rows."""
        cur = obs["current"]
        me = cur["players"][cur["yourIndex"]]
        board = [*(me["active"][:1] or [None]), *me["bench"]]
        damage = [
            sum(d for serials, d in self.hits if serials & lineage(c)) if c else 0 for c in board
        ]
        return damage + [0] * (6 - len(damage))
