# Game memory (K/11): rules fixed before the run

**Question.** Does a small memory of past turns make the PPO agent stronger?

**What changes.** 12 numbers about earlier turns (`src/agents/mega_lucario/transformer/history.py`)
are written into table columns that were always zero. Everything else is equal.

| | With memory | Control |
|---|---|---|
| Config | `configs/exp/K/11_history_30.yaml` | `configs/baseline/b0_ppo_control_30.yaml` |
| Agent | `mega_lucario_transformer_h` | `mega_lucario_transformer` |
| Start | B0 PPO, memory weights set to zero | B0 PPO |
| Training | 30 cycles x 5,000 games x 128 updates | the same |
| Seeds | 0, 1, 2 | 0, 1, 2 (already trained) |

**Start check (done 2026-12-29).** On 32,697 decisions of 480 games against the rule bots, the
converted models made the same choices as B0 PPO with a score difference of 0.

**Measurement.** `arena_v1`: 8 opponents, 2,000 games each, the same deals for both arms, compared
with `ptcg_exp.compare vs`.

**Main result.** The pooled difference at **cycle 30**, all seeds together.

**Success** requires all three:
1. the 95% interval over all seeds is above 0;
2. no opponent gets worse (no opponent with its interval below 0);
3. no PPO health check fails.

Otherwise the result is "no detectable difference" (interval contains 0) or "worse" (interval
below 0), and it is reported with its interval.

**Decided in advance.**
- Cycles 6, 12, 18 and 24 only show the learning curve; they cannot replace cycle 30.
- Training may continue to 60 cycles whatever cycle 30 shows (the control already has 60). Cycle 30
  stays the main result; later checkpoints are reported as follow-up.
- All seeds are reported; the best seed is never picked.
- Results per opponent or deck are exploratory.
- 3 seeds can detect a gain of about 4-5 pp. A smaller real gain may remain undetected.

**Expectation.** A small gain or none. The control was trained earlier, and its results were known
when these rules were written.
