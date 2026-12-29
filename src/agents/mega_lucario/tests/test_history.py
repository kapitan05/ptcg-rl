"""Tests for the game memory: each one plays a few hand-made decisions."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

from agents.mega_lucario.transformer.history import NAMES, History, opponent_turn

if TYPE_CHECKING:
    from typing import Any


CARDS = {
    678: dict(cardType=0),
    1121: dict(cardType=1),
    1198: dict(cardType=3),
    6: dict(cardType=5),
    12: dict(cardType=6),
    1256: dict(cardType=4),
}


def pokemon(serial: int, hp: int, max_hp: int = 200, under: tuple[int, ...] = ()) -> dict[str, Any]:
    """Create a Pokémon in play, optionally evolved from the cards `under` it."""
    return dict(
        id=678,
        serial=serial,
        playerIndex=0,
        hp=hp,
        maxHp=max_hp,
        preEvolution=[dict(id=677, serial=s, playerIndex=0) for s in under],
    )


def cards(*items: tuple[int, int]) -> list[dict[str, Any]]:
    """Create plain cards from (card id, serial) pairs."""
    return [dict(id=i, serial=s, playerIndex=0) for i, s in items]


def table(
    turn: int,
    mine: list[dict[str, Any]],
    *,
    first: int = 0,
    discard: tuple[int, ...] = (),
    hand: int = 0,
    prizes: tuple[int, int] = (6, 6),
    logs: tuple[dict[str, Any], ...] = (),
    dropped: tuple[tuple[int, int], ...] = (),
) -> dict[str, Any]:
    """Create an observation for seat 0; `mine[0]` is the active Pokémon."""
    me = dict(
        active=mine[:1],
        bench=mine[1:],
        discard=cards(*((678, s) for s in discard)),
        prize=[None] * prizes[0],
    )
    opponent = dict(
        active=[], bench=[], discard=cards(*dropped), handCount=hand, prize=[None] * prizes[1]
    )
    return dict(
        current=dict(turn=turn, yourIndex=0, firstPlayer=first, players=[me, opponent]),
        logs=list(logs),
    )


def other_seat(obs: dict[str, Any]) -> dict[str, Any]:
    """Create the same situation with me sitting in seat 1."""
    cur = obs["current"]
    logs = [
        dict(log, playerIndex=1 - log["playerIndex"]) if log["playerIndex"] >= 0 else log
        for log in obs["logs"]
    ]
    seats = dict(yourIndex=1, firstPlayer=1 - cur["firstPlayer"], players=cur["players"][::-1])
    return dict(current=dict(cur, **seats), logs=logs)


def play(*observations: dict[str, Any]) -> History:
    """Feed the observations to a new memory; seat 1 must give the same numbers."""
    history, other = History(), History()
    for obs in observations:
        history.update(obs, CARDS)
        mirrored = other_seat(obs)
        other.update(mirrored, CARDS)
        if (history.values(), history.board_damage(obs)) != (
            other.values(),
            other.board_damage(mirrored),
        ):
            raise AssertionError("Seats 0 and 1 disagree")
    return history


class DamageTest(unittest.TestCase):
    """Damage is measured over the opponent's latest turn and over the game."""

    def test_turn_owner(self) -> None:
        """Odd turns belong to the player who goes first."""
        self.assertEqual(
            [opponent_turn(table(t, [])["current"]) for t in range(5)], [0, 0, 2, 2, 4]
        )
        second = [opponent_turn(table(t, [], first=1)["current"]) for t in range(5)]
        self.assertEqual(second, [0, 1, 1, 3, 3])

    def test_hp_drop_in_opponent_turn(self) -> None:
        """HP 200 -> 80 on the active and 80 -> 20 on the bench."""
        after = table(3, [pokemon(1, 80), pokemon(2, 20, 80)])
        history = play(table(1, [pokemon(1, 200), pokemon(2, 80, 80)]), after)
        self.assertEqual(history.board_damage(after), [120, 60, 0, 0, 0, 0])
        self.assertEqual((history.turn_damage, history.game_damage), (180, 180))

    def test_kept_during_my_turn_then_replaced(self) -> None:
        """All my decisions see the damage; the next opponent turn starts from zero."""
        start = [table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)])]
        history = play(*start, table(3, [pokemon(1, 80)]))
        self.assertEqual((history.turn_damage, history.game_damage), (120, 120))
        history.update(table(5, [pokemon(1, 50)]), CARDS)
        self.assertEqual((history.turn_damage, history.game_damage), (30, 150))

    def test_own_turn_damage_ignored(self) -> None:
        """Damage appearing within my own turn is not the opponent's."""
        history = play(table(1, [pokemon(1, 200)]), table(1, [pokemon(1, 150)]))
        self.assertEqual(history.game_damage, 0)

    def test_evolution_keeps_damage(self) -> None:
        """An evolved Pokémon has a new serial but remembers the hit."""
        evolved = table(3, [pokemon(9, 220, 340, under=(1,))])
        history = play(table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)]), evolved)
        self.assertEqual(history.board_damage(evolved)[0], 120)
        self.assertEqual(history.game_damage, 120)

    def test_knockout_counts_remaining_hp(self) -> None:
        """A knocked-out Pokémon adds the HP it had; one returned to hand adds nothing."""
        before = table(1, [pokemon(1, 70), pokemon(2, 80, 80)])
        history = play(before, table(3, [pokemon(2, 80, 80)], discard=(1,)))
        self.assertEqual(history.turn_damage, 70)
        self.assertEqual(play(before, table(3, [pokemon(2, 80, 80)])).turn_damage, 0)

    def test_decision_inside_opponent_turn(self) -> None:
        """Replacing a knocked-out Pokémon mid-turn must not lose or double damage."""
        before = table(1, [pokemon(1, 70), pokemon(2, 80, 80)])
        middle = table(2, [pokemon(2, 80, 80)], discard=(1,))
        history = play(before, middle, table(3, [pokemon(2, 60, 80)], discard=(1,)))
        self.assertEqual(history.turn_damage, 90)

    def test_devolution_does_not_repeat_damage(self) -> None:
        """Removing the evolution card adds neither old damage nor a knockout."""
        evolved = table(1, [pokemon(9, 220, 340, under=(1,))])
        history = play(evolved, table(3, [pokemon(1, 10, 130)], discard=(9,)))
        self.assertEqual(history.game_damage, 0)

    def test_replayed_pokemon_starts_clean(self) -> None:
        """Hit, returned to hand, played again in my turn: no damage on its row."""
        again = table(3, [pokemon(2, 80, 80), pokemon(1, 200)])
        history = play(
            table(1, [pokemon(1, 200)]),
            table(3, [pokemon(1, 80), pokemon(2, 80, 80)]),
            table(3, [pokemon(2, 80, 80)]),
            again,
        )
        self.assertEqual(history.board_damage(again), [0] * 6)
        self.assertEqual(history.turn_damage, 120)

    def test_two_hits_around_a_mid_turn_decision(self) -> None:
        """Hits before and after a decision in the opponent's turn add up."""
        last = table(3, [pokemon(1, 120)])
        history = play(table(1, [pokemon(1, 200)]), table(2, [pokemon(1, 150)]), last)
        self.assertEqual((history.turn_damage, history.board_damage(last)[0]), (80, 80))

    def test_empty_active_keeps_rows(self) -> None:
        """With no active Pokémon the first Board row is empty and the bench keeps its rows."""
        after = table(2, [pokemon(1, 1), pokemon(2, 20, 80)])
        after["current"]["players"][0]["active"] = []
        history = play(table(1, [pokemon(1, 200), pokemon(2, 80, 80)]), after)
        self.assertEqual(history.board_damage(after), [0, 60, 0, 0, 0, 0])

    def test_missing_active_card(self) -> None:
        """During setup the active slot can hold None instead of a card."""
        setup = table(0, [])
        setup["current"]["players"][0]["active"] = [None]
        history = play(setup, table(3, [pokemon(1, 200)]))
        self.assertEqual(history.board_damage(setup), [0] * 6)

    def test_devolved_and_knocked_out(self) -> None:
        """The evolution card returns to hand and the basic under it is knocked out."""
        before = table(1, [pokemon(9, 60, 150, under=(1,))])
        self.assertEqual(play(before, table(3, [], discard=(1,))).turn_damage, 60)

    def test_board_damage_replaced_next_turn(self) -> None:
        """Hits of an older opponent turn leave the Board row."""
        last = table(5, [pokemon(1, 50)])
        history = play(table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)]), last)
        self.assertEqual(history.board_damage(last)[0], 30)

    def test_healing_is_not_negative_damage(self) -> None:
        """Losing damage during the opponent's turn counts as zero."""
        history = play(table(1, [pokemon(1, 80)]), table(3, [pokemon(1, 200)]))
        self.assertEqual(history.values(), [0] * 11)

    def test_reset(self) -> None:
        """A new game starts from zero."""
        history = play(table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)]))
        history.reset()
        first = table(3, [pokemon(1, 10)])
        history.update(first, CARDS)
        self.assertEqual((history.game_damage, history.board_damage(first)), (0, [0] * 6))


class EventTest(unittest.TestCase):
    """Attacks, prizes and the opponent's hand size."""

    def test_attacks(self) -> None:
        """Only the opponent's attacks count; the flag clears after a turn without one."""
        mine = dict(type=15, playerIndex=0, attackId=982)
        theirs = dict(type=15, playerIndex=1, attackId=154)
        history = play(table(1, []), table(3, [], logs=(mine, theirs)), table(3, []))
        self.assertEqual((history.attacked, history.game_attacks), (1, 1))
        history.update(table(5, [], logs=(mine,)), CARDS)
        self.assertEqual((history.attacked, history.game_attacks), (0, 1))

    def test_several_attacks_and_mid_turn_decision(self) -> None:
        """Two attacks in one gap are two; the flag survives a later decision of that turn."""
        hit = dict(type=15, playerIndex=1, attackId=154)
        history = play(table(1, []), table(2, [], logs=(hit, hit)), table(2, []))
        self.assertEqual((history.attacked, history.game_attacks), (1, 2))
        history.reset()
        self.assertEqual(history.values(), [0] * 11)

    def test_counts_continue_after_mid_turn_decision(self) -> None:
        """Prizes and hand cards after a mid-turn decision still belong to that turn."""
        history = play(
            table(1, [], hand=5), table(2, [], hand=4), table(3, [], hand=2, prizes=(6, 4))
        )
        self.assertEqual((history.hand_change, history.opponent_prizes_taken), (-3, 2))
        history.update(table(5, [], hand=3, prizes=(6, 4)), CARDS)
        self.assertEqual((history.hand_change, history.opponent_prizes_taken), (1, 0))

    def test_hand_change(self) -> None:
        """Hand size 7 -> 4 over the opponent's turn; changes in my turn do not count."""
        history = play(table(1, [], hand=5), table(1, [], hand=7), table(3, [], hand=4))
        self.assertEqual(history.hand_change, -3)

    def test_draw_caused_by_my_attack(self) -> None:
        """Cards the opponent draws from my attack are not part of their turn."""
        draw = dict(type=5, playerIndex=-1, attackId=-1, fromArea=-1, toArea=-1)
        logs = (dict(draw, type=15, playerIndex=0), draw, draw, dict(draw, type=2), draw)
        history = play(table(1, [], hand=4), table(3, [], hand=7, logs=logs))
        self.assertEqual(history.hand_change, 1)

    def test_setup_moves_by_side_and_direction(self) -> None:
        """Before turn 1 only the opponent's cards count: one back to hand, one to the bench."""
        move = dict(type=7, playerIndex=1, attackId=-1, fromArea=2, toArea=5)
        logs = (
            move,
            dict(move, fromArea=1, toArea=2),
            dict(move, playerIndex=0),
            dict(move, type=2),
        )
        history = play(table(0, [], first=1, hand=7), table(2, [], first=1, hand=7, logs=logs))
        self.assertEqual(history.hand_change, 0)

    def test_setup_ignored_when_going_first(self) -> None:
        """Between setup and my own turn 1 nothing is counted."""
        history = play(table(0, [], hand=7), table(1, [], hand=5))
        self.assertEqual(history.hand_change, 0)

    def test_draw_after_mid_turn_decision(self) -> None:
        """After a decision inside their turn, their draws still count until it ends."""
        draw = dict(type=5, playerIndex=-1, attackId=-1, fromArea=-1, toArea=-1)
        logs = (draw, dict(draw, type=2))
        history = play(table(1, [], hand=4), table(2, [], hand=4), table(3, [], hand=5, logs=logs))
        self.assertEqual(history.hand_change, 1)

    def test_prizes(self) -> None:
        """I take 2 by attacking at the end of turn 1, the opponent takes 1 in turn 2."""
        history = play(table(0, [], prizes=(0, 0)), table(1, []), table(3, [], prizes=(4, 5)))
        self.assertEqual((history.my_prizes_taken, history.opponent_prizes_taken), (2, 1))
        history.update(table(3, [], prizes=(3, 5)), CARDS)  # taken now: reported next turn
        self.assertEqual(history.my_prizes_taken, 2)
        history.update(table(5, [], prizes=(3, 5)), CARDS)
        self.assertEqual((history.my_prizes_taken, history.opponent_prizes_taken), (1, 0))

    def test_prize_taken_in_opponents_turn(self) -> None:
        """Their Pokémon knocks itself out: my prize shows in my very next turn."""
        history = play(table(1, []), table(2, []), table(3, [], prizes=(5, 6)))
        self.assertEqual(history.my_prizes_taken, 1)

    def test_prizes_reset_and_growing_pile(self) -> None:
        """A prize waiting to be reported is forgotten at reset; a growing pile adds nothing."""
        history = play(table(1, []), table(1, [], prizes=(5, 6)))
        history.reset()
        for obs in (table(1, [], prizes=(6, 5)), table(3, [], prizes=(6, 6))):
            history.update(obs, CARDS)
        self.assertEqual(history.values(), [0] * 11)

    def test_discard_kinds(self) -> None:
        """Only cards new since the opponent's turn began are counted, by kind."""
        old = ((1121, 60),)
        new = (*old, (1121, 61), (1198, 62), (6, 63), (12, 66), (678, 64), (1256, 65))
        history = play(table(1, [], dropped=old), table(3, [], dropped=new))
        self.assertEqual(
            history.discarded, dict(item=1, supporter=1, energy=2, pokemon=1)
        )  # the Stadium (1256) is in no counted kind
        history.update(table(5, [], dropped=new), CARDS)
        self.assertEqual(sum(history.discarded.values()), 0)

    def test_setup_is_not_the_opponents_turn(self) -> None:
        """Going second: 3 cards benched and 1 drawn in setup, then 1 drawn in turn 1."""
        bench = dict(type=7, playerIndex=1, attackId=-1, fromArea=2, toArea=5)
        draw = dict(type=5, playerIndex=-1, attackId=-1, fromArea=-1, toArea=-1)
        logs = (bench, bench, bench, draw, dict(draw, type=2), draw)
        history = play(table(0, [], first=1, hand=7), table(2, [], first=1, hand=6, logs=logs))
        self.assertEqual(history.hand_change, 1)

    def test_card_discarded_again(self) -> None:
        """A card taken back from the pile counts again when it returns there."""
        pile = ((1121, 61),)
        history = play(table(1, [], dropped=pile), table(3, []), table(5, [], dropped=pile))
        self.assertEqual(history.discarded["item"], 1)

    def test_values_order(self) -> None:
        """`values` follows NAMES: 11 numbers, all zero in a new game."""
        self.assertEqual(History().values(), [0] * 11)
        history = play(table(1, [pokemon(1, 200)]), table(3, [pokemon(1, 80)], hand=2))
        named = dict(zip(NAMES, history.values(), strict=True))
        self.assertEqual((named["turn_damage"], named["hand_change"]), (120, 2))


if __name__ == "__main__":
    unittest.main()
