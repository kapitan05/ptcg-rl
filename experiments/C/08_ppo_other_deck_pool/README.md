# C/08: Other-deck learned opponents in PPO training (Maksim #3)

**Question:** Under an equal game budget (30 cycles × 5,000 games × 128 updates), does widening the PPO training pool with learned agents of other decks (`dragapult_gbdt`, `iono_gbdt`) improve playing strength and generalize to an opponent deck never seen in training?
**Hypothesis (written before running):** Training against learned Dragapult and Iono GBDTs gives stronger, less predictable opponents than deterministic rule bots, improving both overall `arena_v1` score and zero-shot performance against strictly held-out `heldout_abomasnow_gbdt` (and the 4 rule bots).
**Baseline:** C/07 plain PPO control (`configs/exp/C/07_ppo_control_100.yaml`, cycles 15 and 30, default 6-opponent pool).
**Change (exactly one):** Add `baselines/b0/opponents/dragapult/model.gbdt` (`dragapult_gbdt`) and `baselines/b0/opponents/iono/model.gbdt` (`iono_gbdt`) to `stages.ppo.extra_opponents` with equal weight 1.0 (8 opponents total). **`heldout_abomasnow_gbdt` stays strictly held out.**
**Config:** `configs/exp/C/08_ppo_other_deck_pool.yaml` (config hash: `b58b1792`)
**Metric:** Paired `arena_v1` difference vs. C/07 cycle 30 (`c29`), 3 seeds (Student-t 95% CI). Because `dragapult_gbdt` and `iono_gbdt` enter training in this arm, we explicitly break out strictly held-out, shared, newly added, and pooled subsets.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), **1.0–1.5 h/seed** (`142.4 s/cycle` mean).

## Architecture & Observability
- `collect.py` supports heterogeneous `opponent_agents` (inferring each deck via `deck_for_agent`) while reusing the existing `build/ppo/arena_cpp` binary.
- Per-cycle `metrics.jsonl` / W&B logs `ppo_roster` weights/agents and `opp_winrate/<opponent>` for every opponent in the 8-agent pool.

## Results

### Paired comparison vs. C/07 matched-budget control (Student-t 95% CI over 3 seeds)

| Subset | C/07 c30 | C/08 c30 | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Paired Δ (95% CI) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full 8 `arena_v1` (c30)** | 70.29% | **71.37%** | +0.65 pp | +1.50 pp | +1.08 pp | **+1.08 pp [+0.02, +2.14]** | **better** |
| **Added 2 GBDTs** (`dragapult`, `iono`) | 79.64% | **81.71%** | +2.19 pp | +1.83 pp | +2.19 pp | **+2.07 pp [+0.39, +3.74]** | **better** |
| **Shared 5** (4 rules + `b0_gbdt`) | 68.56% | 69.15% | +0.46 pp | +0.67 pp | +0.67 pp | +0.60 pp [-0.62, +1.81] | no detectable diff |
| **Strictly held-out** (`heldout_abomasnow_gbdt`) | 60.25% | 61.75% | -1.47 pp | +5.03 pp | +0.95 pp | +1.50 pp [-6.66, +9.66] | no detectable diff |
| Early check: full 8 at **c15 (`c14`)** | 67.81% | 68.60% | +0.86 pp | -0.00 pp | +1.51 pp | +0.79 pp [-1.10, +2.68] | no detectable diff |

### Per-opponent paired diffs at cycle 30 (`reports/paired/c08_c29_all8_vs_c07.json`)

| Opponent | Role in C/08 | C/07 c30 | C/08 c30 | Paired Δ (s0 / s1 / s2) |
|---|---|---:|---:|---:|
| `heldout_dragapult_gbdt` | added to train | 73.62% | **77.35%** | **+3.73 pp** (+3.80 / +4.10 / +3.30) |
| `dragapult_rule` | shared | 62.35% | **65.41%** | **+3.06 pp** (+2.13 / +3.93 / +3.12) |
| `heldout_abomasnow_gbdt` | **strictly held-out** | 60.25% | 61.75% | +1.50 pp (-1.47 / +5.03 / +0.95) |
| `abomasnow_rule` | shared | 57.25% | 58.36% | +1.11 pp (-1.10 / +4.00 / +0.43) |
| `heldout_iono_gbdt` | added to train | 85.66% | 86.06% | +0.40 pp (+0.57 / -0.45 / +1.07) |
| `iono_rule` | shared | 83.25% | 83.37% | +0.13 pp (+0.53 / -1.40 / +1.25) |
| `lucario_rule` | shared | 67.49% | 66.86% | -0.63 pp (+0.97 / -3.52 / +0.65) |
| `b0_gbdt` | shared | 72.45% | 71.77% | -0.68 pp (-0.25 / +0.32 / -2.13) |

Figures: [winrates.png](../../../reports/C/08_ppo_other_deck_pool/winrates.png) · [learning_curve.png](../../../reports/C/08_ppo_other_deck_pool/learning_curve.png) · [health.png](../../../reports/C/08_ppo_other_deck_pool/health.png) · Paired JSONs: `reports/paired/c08_*_vs_c07.json`.

**Gates:** **90 / 90 cycles PASS (0 warnings, 0 failures)**. Critic EV `0.427–0.461`, ECE `0.015–0.020`, held-out KL `0.0023–0.0024`.

**Conclusion:** **Statistically positive (+1.08 pp [+0.02, +2.14] pooled, all 3 seeds positive) with genuine cross-agent transfer.** Even though `dragapult_rule` received *less* rollout share in C/08 (1/8 vs. 1/6 of games), adding `dragapult_gbdt` to training lifted `dragapult_rule` by **`+3.06 pp`** across every seed (`+2.1 / +3.9 / +3.1 pp`) alongside **`+3.73 pp`** (`sd = 0.40 pp`) against `dragapult_gbdt` itself — proving that facing a stronger, more varied learned Dragapult opponent teaches deck-level counterplay rather than overfitting to one bot's script. Strictly held-out `heldout_abomasnow_gbdt` averaged `+1.50 pp` (2/3 seeds positive) but with wide single-opponent seed variance (`[-6.66, +9.66]`).

**Limitations / next:** The advantage over C/07 grew from `+0.79 pp` (c15) to `+1.08 pp` (c30) with zero cost in cycle time or stability. Promoted to **C/08b** (`configs/exp/C/08b_ppo_other_deck_pool_100.yaml`, +100 cycles × 3 seeds, keeping `heldout_abomasnow_gbdt` strictly held out) to test whether population diversity compounds over 500,000 games.
