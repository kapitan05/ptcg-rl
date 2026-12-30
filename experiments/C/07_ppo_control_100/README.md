# C/07: Long-horizon plain PPO control (+100 cycles, arena_v1)

**Question:** Under the fast binary-rollout pipeline, how much does continuing plain B0 PPO for +100 cycles (500,000 extra games per seed) improve playing strength under `arena_v1`, and where does the learning curve flatten?
**Hypothesis (written before running):** Continuing plain PPO from B0 (18 cycles) to +100 cycles improves pooled `arena_v1` win rate substantially across all 8 verdict opponents (including Dragapult and the 3 held-out GBDTs), with diminishing returns after ~60 cycles.
**Baseline:** B0 PPO (`reports/baseline/b0/ppo_s{seed}.json`, pooled 0.623 across 8 `arena_v1` opponents).
**Change (exactly one):** +100 additional plain-PPO cycles (5,000 games × 128 updates, default 6-opponent pool, `kl_early_stop: 2.0`, CPU binary rollouts).
**Config:** `configs/exp/C/07_ppo_control_100.yaml` (config hash: `c84fc94d`)
**Metric:** Pooled paired win-rate difference vs. B0 PPO over the 8 `arena_v1` verdict opponents (2,000 games/pair, shared deals, Student-t 95% CI across 3 seeds). Secondary: learning curve at cycles 15 (`c14`), 30 (`c29`), 60 (`c59`), 80 (`c79`), 100 (final); per-opponent win rates; PPO health checks.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM per seed (`gpus: 0`), ~4 h/seed.

## Role as paired control
- Cycle 15 (`c14`) and Cycle 30 (`c29`) per-deal references are exported via `ptcg_exp.compare reference` as the exact paired control for **C/08** (other-deck population) and **C/09** (prize reward shaping).
- Cycle 100 (final) provides the long-horizon champion checkpoint for **C/10** (Dragapult matchup expert) and an upgraded Kaggle submission gate.

## Results
*Pending Eden run.*

| Checkpoint | Seed 0 | Seed 1 | Seed 2 | Pooled diff vs. B0 (95% CI) | Notes |
|---|---|---|---|---|---|

**Gates:** pending.
**Conclusion:** pending.
**Limitations / next:** pending.
