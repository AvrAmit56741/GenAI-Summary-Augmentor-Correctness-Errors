#!/usr/bin/env bash
# GPU Y2 (RTX 4090): exp 3 rest + exp 13 qwen_zero, shared list
exec "$(dirname "$(readlink -f "$0")")/exp3_rest_tasks.sh" Y2
