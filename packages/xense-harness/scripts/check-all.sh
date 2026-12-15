#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

run() { uv run --package xense-harness "$@"; }
lint_paths=(. ../../examples/bi_flexiv_rizon4_rt/harness.py)

bash scripts/check-docs.sh --readme-only --agents
run ruff check "${lint_paths[@]}"
run ruff format --check "${lint_paths[@]}"
run tach check
run tach check-external
if [[ "${1:-}" != "--no-tests" ]]; then
    run pytest -q
fi
