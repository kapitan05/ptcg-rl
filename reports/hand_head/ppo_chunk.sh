#!/bin/bash
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
# Work through a list of PPO configs for one seed until the time limit; the next identical job
# continues from the last finished cycle, and does nothing once every config is complete.
#   sbatch -A <account> -p <partition> -t <limit> [--dependency=afterany:<previous>] \
#     reports/hand_head/ppo_chunk.sh <seed> <config.yaml>...
# For a CPU config add: -c 16 --mem=48G --gres=none (flags override the lines above).
# Never run two jobs of the same seed at once: chain them with --dependency.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} CUBLAS_WORKSPACE_CONFIG=:4096:8
export PTCG_WANDB=${PTCG_WANDB:-1} WANDB_MODE=${WANDB_MODE:-offline}
# Binary rollouts (~9 GB, one cycle at a time) go to the node's own disk, in a folder of this job.
base=${PTCG_SCRATCH:-${TMPDIR:-/tmp}}
export PTCG_SCRATCH=$base/ptcg-$USER-${SLURM_JOB_ID:-$$}
mkdir -p "$PTCG_SCRATCH"
child=
trap 'rm -rf "$PTCG_SCRATCH" || true' EXIT
trap 'kill $child 2>/dev/null || true; sleep 5; exit 143' TERM  # Slurm time limit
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
  # In the background: bash handles the time-limit signal only while it waits.
  .venv/bin/python -m ptcg_exp.run "$config" --seed "$seed" ${PTCG_STAGES:+--stages "$PTCG_STAGES"} &
  child=$!
  wait "$child"
done
echo "[chunk] seed $seed: ALL CONFIGS COMPLETE"
