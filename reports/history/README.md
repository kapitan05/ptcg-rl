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

## Result at cycle 30 (2026-12-30)

**No detectable difference: +0.9 pp, 95% interval [-0.0, +1.8]** (3 seeds). The interval touches 0, so
condition 1 is not met. Condition 2 is met (no opponent's interval is below 0 in any seed) and so is
condition 3 (every PPO health check passed).

| Seed | With memory | Control | Difference (deal-level interval) |
|---|---|---|---|
| 0 | 70.2% | 69.1% | +1.1 [+0.3, +1.9] |
| 1 | 70.1% | 69.3% | +0.9 [+0.1, +1.6] |
| 2 | 72.0% | 71.3% | +0.7 [+0.0, +1.3] |

Exploratory: the largest differences are against the Dragapult deck (rule bot +2.6, +3.8, +1.5;
held-out GBDT +1.6, +3.0, +0.7).

The arena was rebuilt to add the new agent, so the control's evaluation was replayed with the new
build (`control_eval.sh` does this for later checkpoints). The control was not retrained.

Learning curve (secondary, `figures/strength_over_training.pdf`), memory minus control:

| Cycle | Difference, pp | 95% interval over seeds |
|---|---|---|
| 6 | +0.6 | [-0.2, +1.4] |
| 12 | +1.1 | [-1.3, +3.4] |
| 18 | +1.2 | [-1.9, +4.3] |
| 24 | +0.8 | [-2.2, +3.7] |
| 30 | +0.9 | [-0.0, +1.8] |

Data: `curves.csv` (`collect_curves.py`), `results_c30.csv`; figures: `make_figures.py`. In the figures,
thin lines are seeds, thick lines their mean, and `GBDT*` marks opponents never met in training.

## Follow-up to 100 cycles (written before it runs)

- Cycles 31-60: `K/12` against the existing `b0_ppo_control_30_cont`.
- Cycles 61-100: `K/13` against `b0_ppo_control_100`, which also has to be trained.
- Going to 60 was planned before cycle 30 was seen. **Going to 100 was decided after seeing it**, so
  cycles 60 and 100 are follow-up results and do not replace cycle 30.
- Both are reported with the same comparison and the same three conditions, whatever they show.
- Each continuation reuses the training deal seeds from its first cycle, equally in both arms.

**Two checks relaxed during the follow-up (2026-12-31).** Two continuation runs were stopped by
float32 rounding, not by training. The new limits apply to both arms; training and the cycle 30
result are unaffected (every check passed there under the old limits).

- Memory, seed 2, cycle 49: Python and C++ picked different options among three with equal scores.
  Ties within the score tolerance are now accepted and counted (`tied_choices`). The cycle is redone.
- Control, seed 1, cycle 68: the recomputed log-probability differed by 2.08e-5 against a limit of
  2e-5. The health limit is now 1e-4; the per-decision check during collection (2e-5 absolute plus
  2e-5 relative) is unchanged, and this cycle had passed it. The cycle is kept and only re-graded.

## Follow-up result at cycle 60 (2026-12-31)

**No detectable difference: +0.6 pp, 95% interval [-1.4, +2.6]** (3 seeds; mean win rate 73.8% with
memory, 73.2% control). Condition 1 is not met. Condition 2 is not met either: seed 2 is worse against
`lucario_rule` (-3.1 [-5.3, -0.9]; the other seeds +0.5 and +0.2). No unresolved health failure; see
the relaxed checks above.

| Seed | With memory | Control | Difference (deal-level interval) |
|---|---|---|---|
| 0 | 74.0% | 72.4% | +1.5 [+0.8, +2.2] |
| 1 | 73.4% | 73.2% | +0.2 [-0.6, +0.9] |
| 2 | 73.9% | 73.8% | +0.1 [-0.6, +0.8] |

Learning curve: cycle 40 +1.2 [+0.0, +2.3], cycle 50 +0.9 [-0.4, +2.3]. The cycle 40 interval is just
above 0, but it is one of eight checkpoints looked at and does not count as a success.

Exploratory: the largest mean difference is again against the held-out Dragapult GBDT (+2.5: +5.2, -0.3,
+2.6), but seed 1 does not show it.

## Follow-up result at cycle 100 (2027-01-02)

**No detectable difference: -0.2 pp, 95% interval [-2.7, +2.3]** (3 seeds; mean win rate 75.4% with
memory, 75.6% control). Condition 1 is not met. Condition 2 is not met either: seed 1 is worse against
`dragapult_rule` (-3.2 [-5.5, -0.9]), `abomasnow_rule` (-2.7 [-4.9, -0.5]) and the held-out Abomasnow
GBDT (-2.6 [-4.9, -0.3]). No unresolved health failure; see the relaxed checks above.

| Seed | With memory | Control | Difference (deal-level interval) |
|---|---|---|---|
| 0 | 75.8% | 75.3% | +0.5 [-0.1, +1.2] |
| 1 | 74.5% | 75.9% | -1.4 [-2.1, -0.6] |
| 2 | 75.7% | 75.5% | +0.2 [-0.5, +0.9] |

Learning curve: cycle 80 +0.1 [-2.7, +2.9]. The point estimate falls from about +1 pp at cycles 12-50
to about 0 at cycles 80-100, but the intervals overlap, so this trend is not established.

Exploratory: the held-out Dragapult GBDT again has the largest positive mean difference (+2.0: +3.9,
-0.2, +2.4), and seed 1 again does not show it.

Data: `results_c100.csv`; figures: `c100_overall` and `c100_per_opponent`.
