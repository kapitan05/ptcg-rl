# C/09: Light prize reward shaping in PPO (Maksim #4)

**Question:** Under an equal game budget (30 cycles × 5,000 games × 128 updates), does adding a small intermediate reward (`+0.05`) when taking prize cards speed up learning, improve critic explained variance, or beat win/loss-only PPO under `arena_v1`?
**Hypothesis (written before running):** Immediate feedback on prize-taking decisions (`+0.05` / prize, `+0.10` / ex KO, `+0.15` / Mega ex KO) improves credit assignment and speeds early improvement (cycle 15 and cycle 30) without reward hacking because total returns remain dominated by winning.
**Baseline:** C/07 plain PPO control (`configs/exp/C/07_ppo_control_100.yaml`, cycles 15 and 30, terminal-only `±1` reward).
**Change (exactly one):** `stages.ppo.prize_reward: 0.05` (milestone-advance shaping).
**Config:** `configs/exp/C/09_ppo_prize_shaping.yaml` (config hash: `67574157`)
**Metric:** Paired `arena_v1` pooled difference vs. C/07 at cycle 30 (`c29`) and cycle 15 (`c14`), 3 seeds (Student-t 95% CI). Secondary: critic `explained_variance_after`, `value_calibration_ece`, `shaping/mean_prizes_taken_{win,loss}`, and PPO health checks.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), ~1.5 h/seed.

## Shaping Formula & RL Design Decision
The Transformer critic predicts a 51-bin categorical distribution supported on `[-1, +1]`, and B0's critic starts calibrated to `±1`. Adding naive `+c` on top of `+1` would exceed `+1.0`, causing value-bin clamping and failing `gae_sanity`. Instead, `binrollout.shape_episode_rewards` uses **milestone-advance shaping**:
- Extract exact `my_prizes = round(expm1(x[0, 12]))` from Global token column 12 (zero C++ binary format change).
- Track running minimum remaining prizes $b_t$ so observed prizes taken cannot exceed 6.
- At non-terminal decision $t < T-1$: $r_t = c \cdot \max(0, b_t - p_{t+1})$ ($c = 0.05$).
- At terminal decision $T-1$:
  - **Win:** $r_{T-1} = 1.0 - \sum_{k<T-1} r_k \in [0.70, 1.0] \implies G_0 = +1.0$ always (fast bench-out wins are never penalized).
  - **Loss:** $r_{T-1} = -1.0 \implies G_0 = -1.0 + c \cdot (\text{prizes taken}) \in [-1.0, -0.70]$ (partial progress credited).
  - **Draw:** $r_{T-1} = 0.0 \implies G_0 \in [0.0, 0.30]$.
- Every future return $G_t \in [-1.0, +1.0]$ strictly; win strictly beats draw and loss by $\ge 0.70$; GAE ($\lambda = 0.99$) immediately credits KO decisions.

## Results
*Pending Eden run.*

| Checkpoint | Seed 0 | Seed 1 | Seed 2 | Pooled diff vs. C/07 (95% CI) | Critic EV |
|---|---|---|---|---|---|

**Gates:** pending.
**Conclusion:** pending.
**Limitations / next:** Compare directly with Gleb's G4 auxiliary prize-prediction heads; if positive, promote to 100 cycles (and combine with C/08 if both win).
