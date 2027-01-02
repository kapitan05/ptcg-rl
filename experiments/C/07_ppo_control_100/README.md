# C/07: Long-horizon plain PPO control (+100 cycles, arena_v1)

**Question:** Under the fast binary-rollout pipeline, how much does continuing plain B0 PPO for +100 cycles (500,000 extra games per seed) improve playing strength under `arena_v1`, and where does the learning curve flatten?
**Hypothesis (written before running):** Continuing plain PPO from B0 (18 cycles) to +100 cycles improves pooled `arena_v1` win rate substantially across all 8 verdict opponents (including Dragapult and the 3 held-out GBDTs), with diminishing returns after ~60 cycles.
**Baseline:** B0 PPO (`reports/baseline/b0/ppo_s{seed}.json`, pooled **62.29%** across 8 `arena_v1` opponents).
**Change (exactly one):** +100 additional plain-PPO cycles (5,000 games × 128 updates, default 6-opponent pool, `kl_early_stop: 2.0`, CPU binary rollouts).
**Config:** `configs/exp/C/07_ppo_control_100.yaml` (config hash: `c84fc94d`)
**Metric:** Pooled paired win-rate difference vs. B0 PPO over the 8 `arena_v1` verdict opponents (2,000 games/pair, shared deals, Student-t 95% CI across 3 seeds). Secondary: learning curve at cycles 15 (`c14`), 30 (`c29`), 60 (`c59`), 80 (`c79`), 100 (final); per-opponent win rates; PPO health checks.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM per seed (`gpus: 0`), **3.3–4.5 h/seed** (`137.1 s/cycle` mean; `s0 129.1 s`, `s1 119.5 s`, `s2 162.8 s`).

## Role as paired control
- Cycle 15 (`c14`) and Cycle 30 (`c29`) per-deal references are exported via `ptcg_exp.compare reference` as the exact paired control for **C/08** (other-deck population) and **C/09** (prize reward shaping).
- Cycle 100 (final) provides the long-horizon champion checkpoint for **C/10** (Dragapult matchup expert), **C/10b** (Abomasnow expert), and the single-model Kaggle submission gate (`c07_s0_final.tar.gz`).

## Results

### Paired learning curve vs. B0 PPO (all 8 `arena_v1` opponents, 48,000 games/checkpoint)

| Checkpoint (total cycles) | Pooled WR | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Pooled Δ vs. B0 (95% Student-t CI) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| B0 PPO (`18c`) | 62.29% | — | — | — | baseline | reference |
| `+15c` (`c14`, `33c`) | 67.81% | +3.80 pp | +7.65 pp | +5.09 pp | **+5.51 pp [+0.65, +10.38]** | **better** |
| `+30c` (`c29`, `48c`) | 70.29% | +6.41 pp | +9.67 pp | +7.91 pp | **+8.00 pp [+3.95, +12.04]** | **better** |
| `+60c` (`c59`, `78c`) | 72.71% | +7.68 pp | +12.15 pp | +11.42 pp | **+10.42 pp [+4.47, +16.37]** | **better** |
| `+80c` (`c79`, `98c`) | 73.76% | +9.42 pp | +12.98 pp | +11.99 pp | **+11.46 pp [+6.89, +16.03]** | **better** |
| `+100c` (`c99`, `118c`) | **75.33%** | **+11.26 pp** | **+14.36 pp** | **+13.49 pp** | **+13.04 pp [+9.07, +17.00]** | **better** |

### Per-opponent win rate at +100 cycles (3-seed mean, 6,000 games/opponent)

| Opponent | B0 PPO | C/07 (+100c) | Paired Δ (mean, s0 / s1 / s2) |
|---|---:|---:|---:|
| `lucario_rule` | 56.24% | **73.42%** | **+17.17 pp** (+14.5 / +19.5 / +17.5) |
| `dragapult_rule` | 53.26% | **70.06%** | **+16.80 pp** (+17.1 / +19.7 / +13.6) |
| `iono_rule` | 75.90% | **85.88%** | **+9.98 pp** (+6.0 / +13.3 / +10.7) |
| `abomasnow_rule` | 52.86% | **61.50%** | **+8.64 pp** (+10.1 / +4.9 / +10.9) |
| `b0_gbdt` | 60.73% | **77.29%** | **+16.56 pp** (+13.0 / +19.2 / +17.5) |
| `heldout_dragapult_gbdt` | 64.57% | **81.57%** | **+17.00 pp** (+13.8 / +21.8 / +15.4) |
| `heldout_iono_gbdt` | 79.00% | **88.35%** | **+9.35 pp** (+6.9 / +12.0 / +9.3) |
| `heldout_abomasnow_gbdt` | 55.77% | **64.56%** | **+8.78 pp** (+8.8 / +4.5 / +13.1) |
| **Head-to-head vs. B0 PPO** | 50.00% | **68.61%** | **+18.61 pp** (65.8% / 70.7% / 69.4%) |

Figures: [winrates.png](../../../reports/C/07_ppo_control_100/winrates.png) · [learning_curve.png](../../../reports/C/07_ppo_control_100/learning_curve.png) · [health.png](../../../reports/C/07_ppo_control_100/health.png) · Paired JSONs: `reports/paired/c07_*_vs_b0.json`.

**Gates:**
- **PPO health:** **300 / 300 cycles PASS (0 warnings, 0 failures)** across all 3 seeds.
- **Observability:** Critic explained variance climbed steadily (`0.410/0.408/0.442 → 0.457/0.451/0.470` last-5 mean); value ECE `0.016–0.023`; held-out KL mean `0.0024–0.0027` (far below the `0.016` fail gate); policy entropy stayed healthy (`0.61–0.64`) with zero collapse.
- **Throughput:** Binary rollouts cut wall-clock cycle time from ~32 min (43 GB JSONL on NFS) to **2.28 min/cycle** (`137.1 s` mean: ~58 s C++ rollout, `0.11 s` load, `0.08 s` GAE, `2.22 s` selective gather, `72.7 s` PyTorch updates, `1.34 s` held-out KL) — **~14× speedup** with 0 GB persistent rollout bloat.
- **Kaggle submission gate (`c07_s0_final.tar.gz`, 5.79 MB, sha256 `d731750e...`):** `passed: true` (`reports/kaggle_gates/c07_s0_final.check.json`). Replay parity `439/439` decisions (`score_max_abs_error = 7.17e-6`, 0 mismatches, `1,431/1,431` cards equal); live `cg` simulator **34–6 (85.0%)** (`mega_lucario 8–2`, `dragapult 8–2`, `iono 9–1`, `mega_abomasnow 9–1`); latency `p50 = 5.86 ms`, `p99 = 11.14 ms`.

**Conclusion:** **Confirmed.** Removing the I/O throughput bottleneck unlocked long-horizon PPO scaling as by far the largest single driver of agent strength: **+13.04 pp [+9.07, +17.00]** over B0 across all 8 rivals, including **+17.0 pp** against held-out Dragapult GBDT and **+8.8 pp** against held-out Abomasnow GBDT. Critically, the learning curve had **not flattened** even between cycle 80 (`73.76%`) and cycle 100 (`75.33%`, `+1.57 pp` in the last 20 cycles).

**Limitations / next:** Abomasnow (`61.5%` rule / `64.6%` GBDT) remains the hardest matchup, motivating **C/10b** (Abomasnow expert) and **C/08b** (promoting the winning C/08 other-deck population to 100 cycles).
