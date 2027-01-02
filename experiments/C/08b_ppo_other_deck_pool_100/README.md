# C/08b: 100-cycle other-deck learned opponent pool (Maksim #3 promotion)

**Question:** Does the statistically positive C/08 other-deck opponent pool advantage (`+1.08 pp [+0.02, +2.14]` at 30 cycles) compound over +100 cycles (500,000 games/seed), and does it yield a detectable zero-shot gain on strictly held-out `heldout_abomasnow_gbdt`?
**Hypothesis (written before running):** Over 100 cycles, training against `dragapult_gbdt` and `iono_gbdt` alongside the 6 default opponents beats plain 100-cycle PPO (C/07) by $\ge 1.5$ pp pooled on `arena_v1`, with positive cross-agent transfer onto `dragapult_rule` and `heldout_abomasnow_gbdt`.
**Baseline:** C/07 plain 100-cycle PPO (`runs/C-ppo_control_100-s{seed}-c84fc94d`, pooled `75.33%`; per-deal references at cycles 30, 60, 80, 100).
**Change (exactly one vs. C/07):** Add `dragapult_gbdt` and `iono_gbdt` to `stages.ppo.extra_opponents` (8-agent pool, equal weights). **`heldout_abomasnow_gbdt` stays strictly held out.**
**Config:** `configs/exp/C/08b_ppo_other_deck_pool_100.yaml` (config hash: `b7d3651c`)
**Metric:** Paired CRN `arena_v1` difference vs. C/07 at cycles 30 (`c29`), 60 (`c59`), 80 (`c79`), and 100 (final), broken out by all 8, added 2, shared 5, and strictly held-out `heldout_abomasnow_gbdt` (3 seeds, Student-t 95% CI).
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), ~4.0 h/seed.

## Results
*Queued on Eden (`C-followup_suite`).*
