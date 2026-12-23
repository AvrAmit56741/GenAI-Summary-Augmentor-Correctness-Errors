#!/usr/bin/env bash
# status.sh : jobs, tmux sessions, GPU use, the step log of every queue, the last progress line, disk
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
clean() { grep -v -E '^(-+|SLURM|Allocated|Running as)|IST$'; }
date; squeue -u "$USER" -o "%.10i %.14j %.8T %.10M %.10L %.16R"
for j in 25832317 25840253 25844414; do
  echo "--- job $j"
  timeout 40 srun --overlap --jobid="$j" bash -c 'nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; for s in /tmp/gq-$USER-'"$j"'-*; do [ -S "$s" ] && tmux -S "$s" ls; done' 2>&1 | clean
done
for q in A B C D; do echo "=== queue $q"; grep -v MiB "$ROOT/logs/$q.steps.log" 2>/dev/null | tail -n 4; done
echo "=== last progress lines"
for q in A B C D; do
  last="$(tail -c 4000 "$ROOT/logs/$q.tmux.log" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-250)"
  echo "[$q] $last"
done
if dd if=/dev/zero of="$ROOT/logs/.wt" bs=1M count=20 2>/dev/null; then w=ok; else w=FAILED; fi; rm -f "$ROOT/logs/.wt"
echo "=== disk: $(timeout 60 du -sh "$ROOT" 2>/dev/null | cut -f1) in gpu_queue_runs; write test: $w"
