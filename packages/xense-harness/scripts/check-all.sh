#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

run() { uv run --package xense-harness "$@"; }

bash scripts/check-docs.sh --readme-only --agents
run ruff check .
run ruff format --check .
run tach check
run tach check-external
if [[ "${1:-}" != "--no-tests" ]]; then
    run pytest -q
fi
