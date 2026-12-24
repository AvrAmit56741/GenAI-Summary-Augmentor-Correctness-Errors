#!/usr/bin/env bash
# GPU QS2 (RTX 6000 Ada, keeper job 25847885, beside queue J): experiment 13 Qwen3-8B inference arms in envs/qwen.
# qwen_zero (the LLM as it is, same input, all tests) and speed (encoder against Qwen3-8B). Inference needs ~17-20 GB.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QS2
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_qwen_zero ./run.sh qwen_zero
step exp13_speed ./run.sh speed
echo "[$(date '+%F %T')] QUEUE QS2 DONE" | tee -a "$STEPLOG"
