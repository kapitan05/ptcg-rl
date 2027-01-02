# C/10: Dragapult matchup expert & turn-1 deck router (Maksim #5)

**Question:** Does fine-tuning a dedicated copy of the main champion exclusively against the Dragapult deck beat the generalist champion in the Dragapult matchup, and does turn-1 deck routing (`mega_lucario_expert`) combine specialist Dragapult play with zero regression on other decks?
**Hypothesis (written before running):** One 980k-parameter Transformer must compromise across 4 distinct opposing decks; fine-tuning a Dragapult specialist for 20 cycles against `dragapult` (rule bot) + `dragapult_gbdt` yields a measurable paired gain on `dragapult_rule` and `heldout_dragapult_gbdt`, while `mega_lucario_expert` switches cleanly on turn 1 with zero false positives on Lucario/Iono/Abomasnow.
**Baseline:** C/07 100-cycle generalist champion (`runs/C-ppo_control_100-s{seed}-c84fc94d/ppo/cycle-099/models/model.bin`).
**Change (exactly one):** 20 cycles of PPO fine-tuning against `opponents: [dragapult]` + `extra_opponents: {dragapult_gbdt: baselines/b0/opponents/dragapult/model.gbdt}`, evaluated both standalone under `arena_v1` and wrapped in `mega_lucario_expert` (`default=C/07 c100`, `dragapult=C/10 expert`).
**Config:** `configs/exp/C/10_ppo_dragapult_expert.yaml` (config hash: `4b954ba0`)
**Metric:** Paired `arena_v1` difference vs. C/07 cycle 100 on `dragapult_rule` + `heldout_dragapult_gbdt` and pooled all-8 `arena_v1` (3 seeds, 2,000 games/pair, Student-t 95% CI). Secondary: C++ ≡ Python router parity (`0` mismatches), turn-of-detection & false-positive audit, Kaggle submission gate.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), **0.61–0.89 h/seed** (`132.5 s/cycle` mean).

## Architecture & Legal Deck Detection
All four official decks (`src/agents/*/deck.csv`) have completely disjoint Pokémon and basic Energy card IDs (`dragapult`: 16 exclusive IDs; `iono`: 10; `mega_abomasnow`: 6; `mega_lucario`: 13).
- `detect_opponent_deck(obs)` (identical in `transformer/cpp/expert_policy.h` and `transformer/expert.py`) inspects **only** strictly public opponent zones (`active`, `bench`, attached `energyCards`/`tools`/`preEvolution`, `discard`).
- `ExpertPolicy` / `ExpertRouter` locks the detected deck once seen (sticky per game) and routes to `experts[deck]` if configured, else `default`.
- On Kaggle, `build_submission.py --transformer-checkpoint <champion.pt> --expert-checkpoint dragapult=<expert.pt>` packages both NumPy `.npz` models cleanly with zero PyTorch dependency.

## Results

### Paired comparison vs. C/07 100-cycle champion (Student-t 95% CI over 3 seeds)

| Model & Subset | C/07 c100 | Candidate | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Paired Δ (95% CI) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Standalone c10 · Dragapult (2) | 75.82% | 78.49% | +3.49 pp | +2.05 pp | +2.48 pp | **+2.67 pp [+0.84, +4.51]** | **better** |
| Standalone c20 · Dragapult (2) | 75.82% | **80.63%** | +6.83 pp | +3.28 pp | +4.35 pp | **+4.82 pp [+0.29, +9.34]** | **better** |
| Standalone c20 · Non-Dragapult (6) | 75.17% | 72.81% | -2.27 pp | -1.68 pp | -3.12 pp | **-2.36 pp [-4.16, -0.55]** | **worse (forgetting)** |
| Standalone c20 · All 8 `arena_v1` | 75.33% | 74.76% | +0.00 pp | -0.44 pp | -1.26 pp | -0.57 pp [-2.15, +1.02] | no detectable diff |
| **Router · Dragapult (2)** | 75.82% | **80.60%** | +6.65 pp | +3.33 pp | +4.35 pp | **+4.77 pp [+0.54, +9.01]** | **better** |
| **Router · Non-Dragapult (6)** | 75.17% | **75.17%** | +0.00 pp | +0.00 pp | +0.00 pp | **+0.00 pp [+0.00, +0.00]** | **exact zero regression** |
| **Router · All 8 `arena_v1`** | 75.33% | **76.52%** | **+1.66 pp** | **+0.83 pp** | **+1.09 pp** | **+1.19 pp [+0.14, +2.25]** | **better (new champion)** |

### Per-opponent win rates (3-seed mean, 6,000 games/opponent)

| Opponent | B0 PPO | C/07 Champ | C/10 Standalone | **C/10 Router** | Router vs. Champ |
|---|---:|---:|---:|---:|---:|
| `dragapult_rule` | 53.26% | 70.06% | 74.98% | **75.02%** | **+4.96 pp** |
| `heldout_dragapult_gbdt` | 64.57% | 81.57% | 86.28% | **86.17%** | **+4.59 pp** |
| `lucario_rule` | 56.24% | 73.42% | 71.32% | **73.42%** | 0.00 pp |
| `iono_rule` | 75.90% | 85.88% | 83.85% | **85.88%** | 0.00 pp |
| `abomasnow_rule` | 52.86% | 61.50% | 58.12% | **61.50%** | 0.00 pp |
| `b0_gbdt` | 60.73% | 77.29% | 75.15% | **77.29%** | 0.00 pp |
| `heldout_iono_gbdt` | 79.00% | 88.35% | 87.08% | **88.35%** | 0.00 pp |
| `heldout_abomasnow_gbdt` | 55.77% | 64.56% | 61.33% | **64.56%** | 0.00 pp |
| **Pooled 8 `arena_v1`** | **62.29%** | **75.33%** | 74.76% | **76.52%** (`76.7 / 75.3 / 77.5%`) | **+1.19 pp** |

Figures: [winrates.png](../../../reports/C/10_ppo_dragapult_expert/winrates.png) · [learning_curve.png](../../../reports/C/10_ppo_dragapult_expert/learning_curve.png) · [health.png](../../../reports/C/10_ppo_dragapult_expert/health.png) · Paired JSONs: `reports/paired/c10_*_vs_c07.json`.

**Gates:**
- **PPO health:** **60 / 60 cycles PASS (0 warnings, 0 failures)**; policy entropy rose `0.64 → 0.70` and held-out KL averaged `0.0034–0.0039` as the specialist adapted to Dragapult lines.
- **C++ ≡ Python Router Parity & Detection Audit (48 replays, seeds 0–2):** **3,056 / 3,056 decisions, 0 action mismatches** (`passed: true` all 3 seeds). Against Dragapult (12/12 detected, mean turn `1.0 / 1.5 / 1.0`), `799 / 834` (95.8%) decisions routed to `expert:dragapult` (remaining 35 are pre-game setup before opponent reveal). Against Lucario/Iono/Abomasnow (36/36 identified), **0 / 2,222 false-positive routes**.
- **Kaggle submission gate (`c10_expert_s0.tar.gz`, 9.43 MB, sha256 `d131ee04...`):** `passed: true` (`reports/kaggle_gates/c10_expert_s0.check.json`). Router parity `948/948` (0 mismatches); live `cg` simulator **36–4 (90.0%)** (`mega_lucario 9–1`, `dragapult 9–1`, `iono 10–0`, `mega_abomasnow 8–2`); latency `p50 = 5.62 ms`, `p99 = 10.79 ms` across 1,273 live decisions.

**Conclusion:** **Strongest champion to date (+14.23 pp over B0, +1.19 pp [+0.14, +2.25] over C/07 c100) and a textbook demonstration of specialization vs. catastrophic forgetting.** Fine-tuning standalone gains **`+4.82 pp`** on Dragapult but statistically degrades the other 6 opponents by **`-2.36 pp [-4.16, -0.55]`**. Wrapping the generalist + specialist in deterministic public-zone routing captures **99% of the Dragapult gain (`+4.77 pp`)** with **exact `0.0000 pp` regression across 36,000 non-Dragapult games**, pushing pooled `arena_v1` to **76.52%** (seed 2 reaching **77.50%**).

**Limitations / next:** In C/10, both `dragapult_rule` and `dragapult_gbdt` were in the specialist's training pool. To test **zero-shot cross-agent transfer** of a matchup specialist to an unseen learned opponent of the same deck, **C/10b** (`configs/exp/C/10b_ppo_abomasnow_expert.yaml`) trains an Abomasnow expert against `abomasnow_rule` ONLY while keeping `heldout_abomasnow_gbdt` strictly held out, and plugs into the same multi-expert router alongside the Dragapult expert.
