# Baseline B0 and the arena_v1 protocol

**B0** is one frozen model per pipeline stage. **arena_v1** is one fixed way to rate any model. Every experiment changes **one** stage and reports its gain over that stage's B0 model under arena_v1. That makes results from different people and different weeks comparable.

## B0: what is frozen

| Stage | B0 model | Produced by |
|---|---|---|
| rule | `lucario_rule` (C++ rule bot) | built into the arena |
| gbdt | GBDT teacher, 1,600 rule-bot games, seed 0 | A/01 |
| transformer | Transformer distilled from the GBDT, seeds 0–2 | A/02 |
| ppo | plain PPO, 18 cycles × 5,000 games × 128 updates from the A/02 Transformer, seeds 0–2 | C/01 (+ C/01b for s2) → C/03 |
| opponents | held-out GBDTs of Dragapult, Iono and Mega Abomasnow | `outputs/<deck>/heldout` |

- **Why plain PPO, not the C/05 champion:** C/04 (league) and C/05 (league + PFSP) don't beat C/03 at equal cycles (C/06b). The simpler recipe is the better baseline. C/05 s0 stays the Kaggle submission.
- **Files:** `baselines/b0/` on Eden, read-only (65 MB). The map is `configs/baseline/b0.yaml`; the sha256 hashes are in `configs/baseline/b0.lock.json`.
  - Check them: `PYTHONPATH=src uv run python -m ptcg_exp.baseline verify`
  - Never overwrite a B0 file. A new baseline is a new name (`b1`) with its own lock.
- **What each stage ships:** the PPO stage has `model.pt`, the full checkpoint including the critic, which you can continue training from. It also has `model.bin` for the arena and `training.json`. The Transformer stage also ships the `canary.npz` that PPO health checks need.

## arena_v1: how every model is rated

| | rating_v1 (Sprint 1–3) | **arena_v1** (from now on) |
|---|---|---|
| Card deals (game seeds) | pair *i* uses seeds `eval_seed + i·10⁶`; depends on who else is in the roster | **every pair uses the same 1,000 seeds** |
| Games per pair | 200 (C/06b: 2,000) | **2,000** = 1,000 deals × both seats |
| Pairs played | all pairs | only pairs with a `focus` model (candidate) |
| Comparing two runs | not possible deal by deal | **paired**: same opponent, same deal, same seat |

The flaw it fixes: under rating_v1, adding or renaming one agent shifts every later pair onto new deals. C/06 found that the deal set alone moves a fixed model by up to 12 pp against one opponent.

**Fixed opponents for the verdict** (`ptcg_exp.compare.OPPONENTS`):
- the 4 rule bots
- the B0 GBDT
- the 3 held-out GBDTs

The pooled difference is the equal-weight mean over these 8 opponents.

## How to compare your change with B0

1. **Change one stage.** Start from the B0 model of the stage before yours (e.g. new state encoding → distil from `baselines/b0/gbdt/model.gbdt`). Use 3 seeds, and the same games and updates as B0.
   - **PPO changes:** compare with `configs/baseline/b0_ppo_control.yaml`, which continues B0 for the same number of cycles. Do not compare with B0 itself, or extra training looks like your gain.
2. **Rate under arena_v1.** Have your config `extends: ../../baseline/arena_v1.yaml` and set `focus` to your model. The B0 models and opponents are inherited, and `@own` means your run's own models:
   ```yaml
   extends: ../../baseline/arena_v1.yaml
   name: my_change
   owner: B            # A / B / C
   question: history_tokens
   hypothesis: ...
   stages:
     distill: {...}    # your training stage(s)
     eval:
       focus: ["@own"]
   ```
   To rate a model trained elsewhere, add it under `eval.extra: {cand: path/{seed}/model.bin}` with `focus: [cand]`. On Eden, about 18k games take a few minutes on 32 CPUs.
3. **Compare deal by deal:**
   ```bash
   PYTHONPATH=src uv run python -m ptcg_exp.compare vs \
     --games 'runs/B-my_change-s{seed}-*/eval/ratings/games.jsonl' \
     --candidate 'my_change_s{seed}_transformer' \
     --reference 'reports/baseline/b0/transformer_s{seed}.json' --out reports/.../compare.json
   ```
   It prints, per seed:
   - your score and B0's against each opponent
   - the paired difference with a 95% CI
   - the pooled verdict (**better** / **worse** / **no detectable difference**)
   - head-to-head vs B0

   It then combines all seeds.
4. **What counts:**
   - **A gain:** the all-seeds CI is above 0 and no opponent regresses (CI below 0).
   - **"No detectable difference"** is a result too: report it with its CI.
   - Never pick the best seed.

## How many games: power analysis

The aim: detect a true gain of Δ win-rate points with 80% probability, at a two-sided 5% error rate. Print the table with `PYTHONPATH=src uv run python -m ptcg_exp.power`.

| Δ | one rate vs 0.5 (head-to-head) | two independent rates, per arm | **paired on arena_v1 deals, per arm** |
|---|---|---|---|
| 1 pp | 19,623 | 38,923 | 22,438 |
| 2 pp | 4,906 | 9,745 | 5,610 |
| 3 pp | 2,181 | 4,336 | 2,494 |
| 5 pp | 785 | 1,562 | 898 |
| 10 pp | 197 | 389 | 225 |

- **How the paired column was measured:** from two B0 PPO seeds on the same deals (`python -m ptcg_exp.power --estimate reports/baseline/b0/ppo_s0.json reports/baseline/b0/ppo_s1.json`).
  - The sd of per-deal differences is 0.53–0.55 across the three seed pairs, i.e. a deal correlation of about 0.43.
  - So shared deals need about 42% fewer games than independent deals.
- **What a per-arm number means:** games summed over the 8 verdict opponents, for one seed.
  - arena_v1 gives 16,000 per seed (8 × 2,000), so **one seed resolves about 1.2 pp** (95% CI ±0.8 pp).
  - Games are not the bottleneck.
- **Seeds are the bottleneck.** On the same deals, B0 PPO's pooled score is 0.638 / 0.601 / 0.629 for seeds 0 / 1 / 2: a seed sd of **1.9 pp**, with s1 vs s0 at −3.7 pp [−4.5, −2.9].
  - So `compare vs` judges the all-seeds result with a Student-t interval over the per-seed differences, not with the deal-level CI.
  - With 3 seeds, a gain needs to be roughly **≥ 4–5 pp** to count; 5 seeds bring that down to about 2.5 pp.
  - For small effects, add seeds, not games.

## B0 reference numbers (arena_v1, 2,000 games per pair)

Win rate (draw = ½), mean over seeds 0–2 ± half the range across seeds. Job 2052433, about 4 minutes per seed on 32 CPUs.

| Opponent | B0 GBDT | B0 Transformer | B0 PPO |
|---|---|---|---|
| lucario_rule | 0.472 | 0.444 ± 0.007 | 0.562 ± 0.018 |
| dragapult_rule | 0.435 | 0.431 ± 0.003 | 0.533 ± 0.034 |
| iono_rule | 0.722 | 0.703 ± 0.004 | 0.759 ± 0.021 |
| abomasnow_rule | 0.470 | 0.439 ± 0.017 | 0.529 ± 0.008 |
| B0 GBDT | — | 0.484 ± 0.005 | 0.607 ± 0.032 |
| held-out Dragapult GBDT | 0.559 | 0.538 ± 0.009 | 0.646 ± 0.025 |
| held-out Iono GBDT | 0.751 | 0.728 ± 0.003 | 0.790 ± 0.025 |
| held-out Abomasnow GBDT | 0.492 | 0.463 ± 0.013 | 0.558 ± 0.013 |
| **pooled (8 verdict opponents)** | **0.558** | **0.529** (0.529 / 0.522 / 0.535) | **0.623** (0.638 / 0.601 / 0.629) |
| head-to-head | vs Transformer 0.516; vs PPO 0.393 | vs PPO 0.368 ± 0.030 | |

- **Sanity check:** the GBDT (a single model) scores identically in all three seed jobs. Same deals plus deterministic agents give the same games, so arena_v1 is exactly reproducible.
- **Who beats whom:** PPO beats every opponent; the GBDT and Transformer don't.

Per-deal outcomes: `reports/baseline/b0/<stage>_s<seed>.json` (produced by `python -m ptcg_exp.compare reference`).
