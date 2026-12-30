#!/bin/bash
# Replay a finished control run's arena_v1 evaluation with the current arena build, so that it can be
# compared with runs evaluated by that build. Writes one reference JSON per rated checkpoint.
#   sbatch -A <account> -p <partition> -c 32 --mem=64G -t 04:00:00 --array=0-2 \
#     -o logs/control-eval-%A_%a.out reports/history/control_eval.sh B0-b0_ppo_control_30_cont
set -euo pipefail
export PYTHONPATH=src
s=$SLURM_ARRAY_TASK_ID
old=$(ls -d runs/$1-s$s-*/eval)
out=results/history_compare
new=$out/$1-s$s
get() { .venv/bin/python -c "import json,sys; m=json.load(open(sys.argv[1])); print($1)" "$old/ratings/manifest.json"; }
labels=$(get '" ".join(m["focus"])')
.venv/bin/python src/tools/rating_arena.py --roster "$old/roster.json" --output-dir "$new" \
  --games-per-pair 2000 --workers 32 --deals shared --resume --seed "$(get 'm["seed"]')" \
  $(for label in $labels; do echo "--focus $label"; done)
for label in $labels; do
  .venv/bin/python -m ptcg_exp.compare reference --games "$new/games.jsonl" --agent "$label" \
    --out "$out/ref_$label.json"
done
if cmp "$old/ratings/games.jsonl" "$new/games.jsonl"; then echo "SAME GAMES"; else echo "GAMES DIFFER"; fi
echo FINISHED
