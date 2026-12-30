"""Unit tests for matchup-expert deck detection, .expert config I/O, and ExpertRouter."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.mega_lucario.transformer.expert import (  # noqa: E402
    DECKS,
    EXCLUSIVE_CARDS,
    ExpertRouter,
    detect_opponent_deck,
    parse_expert_config,
    write_expert_config,
)
from ptcg_exp.evaluate import agent_for  # noqa: E402


def _obs(
    turn: int = 1,
    your_index: int = 0,
    opp_active: list[dict[str, Any]] | None = None,
    opp_bench: list[dict[str, Any]] | None = None,
    opp_discard: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a minimal public observation dict for deck-detection tests."""
    empty: dict[str, Any] = dict(active=[], bench=[], discard=[])
    opp = dict(active=opp_active or [], bench=opp_bench or [], discard=opp_discard or [])
    players = [empty, opp] if your_index == 0 else [opp, empty]
    return dict(current=dict(turn=turn, yourIndex=your_index, players=players))


def test_exclusive_card_table_matches_bundled_decklists() -> None:
    """EXCLUSIVE_CARDS must equal the exact set-difference of the four bundled deck.csv files."""
    decks = {
        d: {int(x) for x in (ROOT / f"src/agents/{d}/deck.csv").read_text().split()} for d in DECKS
    }
    for d, cards in decks.items():
        others = set().union(*(c for k, c in decks.items() if k != d))
        assert EXCLUSIVE_CARDS[d] == frozenset(cards - others), f"Mismatch for {d}"


def test_detect_opponent_deck_public_zones_and_ties() -> None:
    """Detects each official deck from active, bench attachments, or discard; None on empty/tie."""
    assert detect_opponent_deck(_obs()) is None
    assert detect_opponent_deck(_obs(opp_active=[dict(id=119)])) == "dragapult"
    assert (
        detect_opponent_deck(
            _obs(your_index=1, opp_bench=[dict(id=99999, energyCards=[dict(id=4)])])
        )
        == "iono"
    )
    assert detect_opponent_deck(_obs(opp_discard=[dict(id=721)])) == "mega_abomasnow"
    assert detect_opponent_deck(_obs(opp_active=[dict(id=673)])) == "mega_lucario"
    # Equal hits for two decks → ambiguous → None (stay on default champion).
    assert detect_opponent_deck(_obs(opp_active=[dict(id=119)], opp_discard=[dict(id=4)])) is None


def test_expert_config_round_trip_and_agent_for(tmp_path: Path) -> None:
    """write_expert_config / parse_expert_config preserve paths and reject unknown keys."""
    default = tmp_path / "champ.bin"
    drag = tmp_path / "drag.bin"
    cfg = write_expert_config(tmp_path / "router.expert", default, {"dragapult": drag})
    got_default, got_experts = parse_expert_config(cfg)
    assert got_default == default.resolve()
    assert got_experts == {"dragapult": drag.resolve()}
    assert agent_for(str(cfg)) == "mega_lucario_expert"
    bad = tmp_path / "bad.expert"
    bad.write_text("default=a.bin\npikachu=b.bin\n")
    with pytest.raises(ValueError, match="Unknown deck"):
        parse_expert_config(bad)


def test_expert_router_sticky_and_new_game_reset() -> None:
    """ExpertRouter locks onto detected deck until a new game (turn 0, empty board/discard)."""
    default_sentinel: Any = object()
    drag_sentinel: Any = object()
    router = ExpertRouter(default_sentinel, {"dragapult": drag_sentinel})
    # Setup turn 0 (no opponent cards yet) → default
    label, model = router.active_model(_obs(turn=0))
    assert label == "default" and model is default_sentinel
    # Turn 1: opponent reveals Dreepy (119) → switches to dragapult expert
    label, model = router.active_model(_obs(turn=1, opp_active=[dict(id=119)]))
    assert label == "expert:dragapult" and model is drag_sentinel
    assert router.first_detection_turn == 1
    # Turn 2: even if board temporarily empty, sticky state keeps dragapult expert
    label, model = router.active_model(_obs(turn=2))
    assert label == "expert:dragapult" and model is drag_sentinel
    # New game (turn 0, empty board/discard) → resets back to default
    label, model = router.active_model(_obs(turn=0))
    assert label == "default" and model is default_sentinel
    assert router.locked_deck is None
    # Non-Dragapult opponent (Iono card 265) → locks iono, stays on default (no iono expert)
    label, model = router.active_model(_obs(turn=1, opp_active=[dict(id=265)]))
    assert label == "default" and model is default_sentinel
    assert router.locked_deck == "iono"


def test_observe_summarizes_run_with_shaping_and_opp_winrates(tmp_path: Path) -> None:
    """ptcg_exp.observe summarizes cycle health, critic metrics, shaping, and opp_winrate."""
    import json

    from ptcg_exp.observe import summarize_run

    run = tmp_path / "C-ppo_prize_shaping-s0-deadbeef"
    c0 = run / "ppo/cycle-000"
    (c0 / "models").mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps(
            dict(
                git=dict(sha="abcdef1234", dirty=False),
                config=dict(stages=dict(ppo=dict(cycles=30))),
            )
        )
    )
    (c0 / "models/training.json").write_text(
        json.dumps(
            dict(
                mean_metrics=dict(entropy=0.61),
                heldout_global_approximate_kl=0.0025,
                reward_shaping=dict(mean_prizes_taken_win=4.5, mean_prizes_taken_loss=1.8),
            )
        )
    )
    (c0 / "health.json").write_text(
        json.dumps(
            dict(
                status="pass",
                checks=[
                    dict(check="explained_variance_after", value=0.42),
                    dict(check="value_calibration_ece", value=0.02),
                    dict(
                        check="win_rate_per_opponent_seat",
                        value={"dragapult/seat0": 0.5, "dragapult/seat1": 0.6},
                    ),
                ],
            )
        )
    )
    (run / "ppo/cycles.json").write_text(json.dumps([dict(cycle=0, timings=dict(total=95.0))]))
    s = summarize_run(run)
    assert s["cycles_done"] == 1 and s["cycles_target"] == 30
    assert s["health"] == {"pass": 1, "warn": 0, "fail": 0}
    assert s["latest_ev"] == pytest.approx(0.42)
    assert s["opp_winrate"]["dragapult"] == pytest.approx(0.55)
    assert s["shaping"]["mean_prizes_taken_win"] == pytest.approx(4.5)
    assert s["mean_cycle_sec"] == pytest.approx(95.0)
