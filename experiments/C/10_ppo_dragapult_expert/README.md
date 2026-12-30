# C/10: Dragapult matchup expert & turn-1 deck router (Maksim #5)

**Question:** Does fine-tuning a dedicated copy of the main champion exclusively against the Dragapult deck beat the generalist champion in the Dragapult matchup, and does turn-1 deck routing (`mega_lucario_expert`) combine specialist Dragapult play with zero regression on other decks?
**Hypothesis (written before running):** One 980k-parameter Transformer must compromise across 4 distinct opposing decks; fine-tuning a Dragapult specialist for 20 cycles against `dragapult` (rule bot) + `dragapult_gbdt` yields a measurable paired gain on `dragapult_rule` and `heldout_dragapult_gbdt`, while `mega_lucario_expert` switches cleanly on turn 1 with zero false positives on Lucario/Iono/Abomasnow.
**Baseline:** C/07 100-cycle generalist champion (`runs/C-ppo_control_100-s{seed}-c84fc94d/ppo/cycle-099/models/model.bin`).
**Change (exactly one):** 20 cycles of PPO fine-tuning against `opponents: [dragapult]` + `extra_opponents: {dragapult_gbdt: baselines/b0/opponents/dragapult/model.gbdt}`, evaluated both standalone under `arena_v1` (exact paired comparison vs. C/07 c100 + measuring specialization/forgetting on other decks) and wrapped in `mega_lucario_expert` (`default=C/07 c100`, `dragapult=C/10 expert`).
**Config:** `configs/exp/C/10_ppo_dragapult_expert.yaml` (config hash: `4b954ba0`)
**Metric:** Paired `arena_v1` difference vs. C/07 cycle 100 on `dragapult_rule` and `heldout_dragapult_gbdt` (3 seeds, Student-t 95% CI). Secondary: full 8-opponent `arena_v1` score of `mega_lucario_expert` router, turn-of-detection & false-positive audit (`expert.py audit`), and C++ ≡ Python router parity (0 action mismatches).
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), ~45 min/seed.

## Architecture & Legal Deck Detection
All four official decks (`src/agents/*/deck.csv`) have completely disjoint Pokémon and basic Energy card IDs (`dragapult`: 16 exclusive IDs; `iono`: 10; `mega_abomasnow`: 6; `mega_lucario`: 13).
- `detect_opponent_deck(obs)` (identical in `transformer/cpp/expert_policy.h` and `transformer/expert.py`) inspects **only** strictly public opponent zones (`active`, `bench`, attached `energyCards`/`tools`/`preEvolution`, `discard`).
- `ExpertPolicy` / `ExpertRouter` locks the detected deck once seen (sticky per game) and routes to `experts[deck]` if configured, else `default`.
- On Kaggle, `build_submission.py --transformer-checkpoint <champion.pt> --expert-checkpoint dragapult=<expert.pt>` packages both NumPy `.npz` models cleanly with zero torch dependency.

## Results
*Pending Eden run (depends on C/07 cycle 99 completion).*

| Model | `dragapult_rule` | `heldout_dragapult_gbdt` | Non-Dragapult mean | Pooled 8-opp |
|---|---|---|---|---|

**Gates:** pending.
**Conclusion:** pending.
**Limitations / next:** pending.
