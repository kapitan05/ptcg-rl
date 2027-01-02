# Hand-prediction head vs control

**Question.** Does training PPO with an extra head that predicts the opponent's hidden hand make the
agent stronger? The head is used only in training (`hand_coefficient: 0.1`); play is unchanged.

Both arms start from B0 PPO and train 100 cycles (chained runs of 30, 30 and 40), seeds 0, 1 and 2.
`arena_v1`: 8 opponents, 2,000 games each, the same deals for both arms. The extension to 100 cycles was
decided after seeing cycles 30 and 60.

## Result

**No detectable difference at any checkpoint** (3 seeds, 95% interval over seeds):

| Cycle | Hand head minus control, pp |
|---|---|
| 30 | +1.6 [-0.6, +3.7] |
| 60 | +0.6 [-1.6, +2.9] |
| 80 | +0.4 [-2.7, +3.5] |
| 100 | +0.6 [-2.0, +3.2] |

Cycle 100 per seed:

| Seed | Hand head | Control | Difference (deal-level interval) |
|---|---|---|---|
| 0 | 74.7% | 75.3% | -0.5 [-1.2, +0.1] |
| 1 | 76.7% | 75.9% | +0.8 [+0.1, +1.5] |
| 2 | 77.1% | 75.5% | +1.6 [+0.9, +2.2] |

At cycle 100 seed 0 is worse against `abomasnow_rule` (-2.6 [-4.7, -0.6]) and the held-out Abomasnow GBDT
(-2.8 [-4.8, -0.7]).

Exploratory: the held-out Dragapult GBDT shows the largest gain (+3.9 [+1.5, +6.3] at cycle 100; all three
seeds positive from cycle 30 on). It is one of eight opponents and was not chosen in advance, so
this is an observation, not evidence of an effect.

Two checks were relaxed during cycles 61-100, equally for both arms, because float32 rounding had stopped
runs: the audit accepts tied options, and the health limit on recomputation error is 1e-4 (was 2e-5).

Data: `all_results.csv` (`collect_results.py`); figures in `results/`: `make_report.py`,
`make_aggregate_report.py`.
