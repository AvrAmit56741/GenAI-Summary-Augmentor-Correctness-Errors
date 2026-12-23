#!/usr/bin/env bash
# Summary of all runs: progress, latest validation scores, final results, wandb links.
R="$(cd "$(dirname "$0")/.." && pwd)"; O="$R/outputs"
echo "== jobs"; squeue -u "$USER" -o "%.10i %.12j %.10T %.10M %.12l %R" | grep -vE "claude-rc"
echo "== queue.log (last 6)"; tail -n 6 "$O/queue.log" 2>/dev/null
for d in "$O"/verifier_*; do
  [ -d "$d" ] || continue; n=$(basename "$d"); echo; echo "### $n"
  url=$(grep -m1 -oE "https://wandb.ai/[^ ]+/runs/[a-z0-9]+" "$d/train.log" 2>/dev/null); [ -n "$url" ] && echo "wandb: $url"
  if [ -f "$d/all_results.json" ]; then
    echo "FINISHED:"; grep -oE "\"(eval_accuracy|eval_f1|predict_accuracy|predict_f1|predict_precision|predict_recall|train_runtime|epoch)\": [^,}]*" "$d/all_results.json" | tr "\n" " "; echo
  else
    tr "\r" "\n" < "$d/train.log" 2>/dev/null | grep -E "[0-9]+/[0-9]+ \[" | tail -n 1
    grep -E "Traceback|out of memory|Error:" "$d/train.log" 2>/dev/null | tail -n 2
  fi
  ts=$(ls -t "$d"/checkpoint-*/trainer_state.json 2>/dev/null | head -n 1)
  if [ -n "$ts" ]; then
    python3 - "$ts" <<PY
import json,sys
h=json.load(open(sys.argv[1]))["log_history"]
tr=[x for x in h if "loss" in x]; ev=[x for x in h if "eval_f1" in x]
if tr: print("last train loss: step %s loss %.4f" % (tr[-1]["step"], tr[-1]["loss"]))
for e in ev: print("eval @ step %s: acc %.4f f1 %.4f loss %.4f" % (e["step"], e["eval_accuracy"], e["eval_f1"], e["eval_loss"]))
PY
  fi
done
