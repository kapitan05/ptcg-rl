# C/09: Light prize reward shaping in PPO (Maksim #4)

**Question:** Under an equal game budget (30 cycles × 5,000 games × 128 updates), does adding a small intermediate reward (`+0.05`) when taking prize cards speed up learning, improve critic explained variance, or beat win/loss-only PPO under `arena_v1`?
**Hypothesis (written before running):** Immediate feedback on prize-taking decisions (`+0.05` / prize, `+0.10` / ex KO, `+0.15` / Mega ex KO) improves credit assignment and speeds early improvement (cycle 15 and cycle 30) without reward hacking because total returns remain dominated by winning.
**Baseline:** C/07 plain PPO control (`configs/exp/C/07_ppo_control_100.yaml`, cycles 15 and 30, terminal-only `±1` reward).
**Change (exactly one):** `stages.ppo.prize_reward: 0.05` (milestone-advance shaping).
**Config:** `configs/exp/C/09_ppo_prize_shaping.yaml` (config hash: `67574157`)
**Metric:** Paired `arena_v1` pooled difference vs. C/07 at cycle 30 (`c29`) and cycle 15 (`c14`), 3 seeds (Student-t 95% CI). Secondary: critic `explained_variance_after`, `value_calibration_ece`, `shaping/mean_prizes_taken_{win,loss}`, and PPO health checks.
**Seeds:** 0, 1, 2   **Compute:** Eden `stud-1`, 16 CPUs / 48 GB RAM (`gpus: 0`), **0.95–1.5 h/seed** (`139.6 s/cycle` mean).

## Shaping Formula & Bugs Caught by Observability
The Transformer critic predicts a 51-bin categorical distribution supported on `[-1, +1]`, and B0's critic starts calibrated to `±1`. Adding naive `+c` on top of `+1` would exceed `+1.0`, causing value-bin clamping. Instead, `binrollout.shape_episode_rewards` uses **milestone-advance shaping**:
- Extract exact `my_prizes = round(expm1(x[0, 12]))` from Global token column 12 (zero C++ binary format change).
- Track running minimum remaining prizes $b_t$ initialized on the first `p > 0` observation so pre-game setup zeros (`0 → 0 → 6 → ...`) are ignored.
- At non-terminal decision $t < T-1$: $r_t = c \cdot \max(0, b_t - p_{t+1})$ ($c = 0.05$).
- At terminal decision $T-1$: Win gets $1.0 - \sum_{k<T-1} r_k \in [0.70, 1.0]$ ($G_0 = +1.0$ always); Loss gets $-1.0$ ($G_0 \in [-1.0, -0.70]$); Draw gets $0.0$.
- **Two real bugs caught pre-run by smoke telemetry & health gates:**
  1. Initializing $b_0 = p_0 = 0$ during pre-game setup produced zero shaping rewards (`shaping/mean_prizes_taken_win == 0`); fixed by initializing on first `p > 0`.
  2. With $r_t > 0$ and pretrained B0 critic $V(s_{t+1}) \approx 0.98$, GAE $\lambda$-returns reached `1.0415`, tripping `health.py`'s `gae_sanity <= 1.0`; fixed to the exact analytical upper bound `1.0 + 6.0 * prize_reward`.

## Results

### Paired comparison vs. C/07 terminal-only PPO (Student-t 95% CI over 3 seeds)

| Checkpoint | C/07 WR | C/09 WR | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Pooled Δ vs. C/07 (95% CI) | Critic EV (last-5) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| c15 (`c14`) | 67.81% | 67.64% | +0.76 pp | -2.08 pp | +0.80 pp | **-0.17 pp [-4.28, +3.93]** | 0.415 vs 0.436 | **no detectable diff** |
| c30 (`c29`) | 70.29% | 70.28% | +0.80 pp | -2.17 pp | +1.35 pp | **-0.01 pp [-4.71, +4.70]** | 0.423 vs 0.449 | **no detectable diff** |

### Shaping telemetry & per-opponent breakdown (cycle 30)
- **Telemetry (zero reward hacking):** `shaping/mean_prizes_taken_win = 3.56 / 3.49 / 3.58`, `mean_prizes_taken_loss = 2.29 / 2.29 / 2.24`, `nonzero_intermediate_fraction = 2.71–2.88%`.
- **Exploratory per-opponent pattern:** Interestingly, C/09 improved all 3 seeds against both Abomasnow rivals (`abomasnow_rule +2.23 pp` [`+0.85, +4.25, +1.60`], `heldout_abomasnow_gbdt +2.72 pp` [`+1.23, +5.17, +1.75`]), the slowest prize-trading matchup, while seed 1 regressed sharply on `lucario_rule` (`-7.22 pp`) and `iono_rule` (`-5.80 pp`), producing a clean null result overall.

Figures: [winrates.png](../../../reports/C/09_ppo_prize_shaping/winrates.png) · [learning_curve.png](../../../reports/C/09_ppo_prize_shaping/learning_curve.png) · [health.png](../../../reports/C/09_ppo_prize_shaping/health.png) · Paired JSONs: `reports/paired/c09_*_vs_c07.json`.

**Gates:** **90 / 90 cycles PASS (0 warnings, 0 failures)**; ECE `0.016–0.020`; held-out KL `0.0021–0.0023`.

**Conclusion:** **Null result (`-0.01 pp [-4.71, +4.70]`) — do NOT promote prize shaping to default PPO.** Two principled RL explanations stand out in the observability data:
1. **Warm-start critic mismatch:** B0's 51-bin critic is already pre-calibrated to pure `±1` terminal returns (`EV ≈ 0.42–0.44`). Introducing dense non-zero-sum shaping targets dropped critic EV immediately at cycle 0 (`0.373–0.412` vs. C/07's `0.410–0.442`), and EV never caught up over 30 cycles (`0.423` vs. `0.449`).
2. **Dense reward is redundant once an agent wins >62% of games:** Reward shaping helps most when starting from a near-random policy that rarely wins; starting from B0 PPO (`62.3%` win rate), terminal `±1` with GAE ($\lambda=0.99$) already provides strong, unbiased credit assignment without distorting win-only play (e.g., sacrificing a prize race for a bench-out or Boss's Orders comeback).

**Limitations / next:** Keep default PPO terminal-only (`±1`). Compare directly against Gleb's **G4 auxiliary prize-prediction heads** (which extract the same domain signal as a critic representation loss without altering the PPO reward function) and Katya's **K1/asymmetric critic**.
