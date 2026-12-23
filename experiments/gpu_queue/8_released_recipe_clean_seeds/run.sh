#!/usr/bin/env bash
# See README.md. Thin wrapper: the shared launcher of experiments 7 and 8.
exec "$(cd "$(dirname "$0")" && pwd)/../released_recipe/run.sh" "$@"
