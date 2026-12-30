#!/bin/bash
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
# Work through a list of PPO configs for one seed until the time limit; the next identical job
# continues from the last finished cycle, and does nothing once every config is complete.
#   sbatch -A <account> -p <partition> -t <limit> [--dependency=afterany:<previous>] \
#     reports/history/ppo_chunk.sh <seed> <config.yaml>...
# Never run two jobs of the same seed at once: chain them with --dependency.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=32 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PTCG_WANDB=${PTCG_WANDB:-1} WANDB_MODE=${WANDB_MODE:-offline}
seed=$1
shift
for config in "$@"; do
  run=$(.venv/bin/python -c "import sys; from pathlib import Path; from ptcg_exp import config, tracking
print(tracking.run_id(config.load(Path(sys.argv[1])), int(sys.argv[2])))" "$config" "$seed")
  ppo=runs/$run/ppo
  if [ -d "$ppo" ]; then
    # Remove what the interrupted cycle left behind; run_cycle.py refuses to overwrite it.
    next=0
    while [ -f "$(printf '%s/cycle-%03d/health.json' "$ppo" $next)" ] &&
      [ -f "$(printf '%s/cycle-%03d/models/model.pt' "$ppo" $next)" ]; do
      cycle=$(printf '%s/cycle-%03d' "$ppo" $next)
      rm -f "$cycle/rollout/rollout.npz" "$cycle/rollout/decisions.json"
      next=$((next + 1))
    done
    if [ $next -eq 0 ]; then
      rm -rf "$ppo"
    else
      rm -rf "$(printf '%s/cycle-%03d' "$ppo" $next)" "$(printf '%s/initial-%03d.pt' "$ppo" $next)"
    fi
    echo "[chunk] $run: $next cycles finished"
  else
    echo "[chunk] $run: starting"
  fi
  .venv/bin/python -m ptcg_exp.run "$config" --seed "$seed"
done
echo "[chunk] seed $seed: ALL CONFIGS COMPLETE"
