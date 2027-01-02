# C/10b: Rule-only Abomasnow matchup expert & 2-expert router (Maksim #5 follow-up)

**Question:** Does fine-tuning a Mega Abomasnow specialist exclusively against `abomasnow_rule` (keeping `heldout_abomasnow_gbdt` strictly held out!) transfer zero-shot to the unseen learned Abomasnow GBDT, and does a 2-expert router (`default=C/07 c100`, `dragapult=C/10`, `mega_abomasnow=C/10b`) push pooled `arena_v1` past 77%?
**Hypothesis (written before running):** Abomasnow is our weakest remaining matchup (`61.50%` rule / `64.56%` held-out GBDT). 20 cycles of PPO fine-tuning against `abomasnow_rule` alone gains $\ge 3$ pp on `abomasnow_rule` and transfers positively ($\ge 1$ pp) zero-shot to strictly held-out `heldout_abomasnow_gbdt`; combined with the C/10 Dragapult expert inside `mega_lucario_expert`, pooled `arena_v1` beats both C/07 (`75.33%`) and the 1-expert router (`76.52%`) with exact `0.00 pp` regression on Lucario and Iono.
**Baseline:** C/07 100-cycle generalist (`75.33%`) and C/10 1-expert Dragapult router (`76.52%`).
**Change (exactly one):** 20 cycles of PPO from `C/07 c99` against `opponents: [mega_abomasnow]`, `extra_opponents: {}` (**`heldout_abomasnow_gbdt` strictly held out!**), evaluated both standalone and inside a 2-expert `mega_lucario_expert` router (`dragapult=C/10`, `mega_abomasnow=C/10b`).
**Config:** `configs/exp/C/10b_ppo_abomasnow_expert.yaml` (config hash: `53e8f2a9`)
**Metric:** Paired CRN `arena_v1` difference vs. C/07 c100 on `abomasnow_rule`, strictly held-out `heldout_abomasnow_gbdt`, non-Abomasnow (forgetting check), and 2-expert router pooled all-8 `arena_v1` + C++ ≡ Python parity (`0` mismatches).
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), ~45 min/seed.

## Results
*Queued on Eden (`C-followup_suite`).*
