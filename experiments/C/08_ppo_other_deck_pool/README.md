# C/08: Other-deck learned opponents in PPO training (Maksim #3)

**Question:** Under an equal game budget (30 cycles × 5,000 games × 128 updates), does widening the PPO training pool with learned agents of other decks (`dragapult_gbdt`, `iono_gbdt`) improve playing strength and generalize to an opponent deck never seen in training?
**Hypothesis (written before running):** Training against learned Dragapult and Iono GBDTs gives stronger, less predictable opponents than deterministic rule bots, improving both overall `arena_v1` score and zero-shot performance against strictly held-out `heldout_abomasnow_gbdt` (and the 4 rule bots).
**Baseline:** C/07 plain PPO control (`configs/exp/C/07_ppo_control_100.yaml`, cycles 15 and 30, default 6-opponent pool).
**Change (exactly one):** Add `baselines/b0/opponents/dragapult/model.gbdt` (`dragapult_gbdt`) and `baselines/b0/opponents/iono/model.gbdt` (`iono_gbdt`) to `stages.ppo.extra_opponents` with equal weight 1.0 (8 opponents total). **`heldout_abomasnow_gbdt` stays strictly held out.**
**Config:** `configs/exp/C/08_ppo_other_deck_pool.yaml` (config hash: `b58b1792`)
**Metric:** Paired `arena_v1` difference vs. C/07 cycle 30 (`c29`), 3 seeds (Student-t 95% CI). Because `dragapult_gbdt` and `iono_gbdt` enter training in this arm, we explicitly break out:
1. **Strictly held-out learned opponent:** `heldout_abomasnow_gbdt` (true out-of-distribution generalization test)
2. **Shared training opponents:** 4 rule bots + `b0_gbdt`
3. **Newly added training opponents:** `heldout_dragapult_gbdt`, `heldout_iono_gbdt`
4. **Full 8-opponent `arena_v1` pooled score** and cycle-15 (`c14`) learning-speed check.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), ~1.5 h/seed.

## Architecture & Observability
- `collect.py` supports heterogeneous `opponent_agents` (inferring each deck via `deck_for_agent`) while reusing the existing `build/ppo/arena_cpp` binary.
- Per-cycle `metrics.jsonl` / W&B logs `ppo_roster` weights/agents and `opp_winrate/<opponent>` for every opponent in the 8-agent pool.

## Results
*Pending Eden run.*

| Subset | Seed 0 | Seed 1 | Seed 2 | Pooled diff vs. C/07 c30 (95% CI) |
|---|---|---|---|---|

**Gates:** pending.
**Conclusion:** pending.
**Limitations / next:** If positive, promote to 100 cycles (and optionally train Dragapult/Iono Transformers for a stronger Phase 3b population).
