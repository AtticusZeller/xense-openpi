# xense-harness · Agent Guide

MCP harness that lets a coding agent observe a Xense robot, query an OpenPI policy for action chunks, and execute them. See [README.md](README.md) for setup and usage.

## Boundaries

- Drive robots only through `xense_client` `Environment` and `BasePolicy`. Robot adapters, recipes, and run files stay in `examples/<robot>/` beside the policy's observation/action contract; never import `lerobot`, `openpi`, or `examples` here.
- Keep `contracts`, `workspace`, and `session` transport-agnostic; only `server/` speaks MCP.
- Route every physical motion through a `RobotSession` job and add safety checks there, never in tool handlers.
- Treat tool descriptions and `INSTRUCTIONS` as agent-facing prompts; update them with any behavior change.
- Write session artifacts under the configured workspace root on the robot host, never inside the checkout.

## Module Map

| Path | Owns / Interfaces |
|---|---|
| `src/xense_harness/contracts.py` | `Observation`, `ActionChunk`, `Job`/`JobState`, `SessionLimits`, `SessionError` |
| `src/xense_harness/workspace.py` | `Workspace` (`obs/`, `chunks/`, `events.jsonl`), `encode_jpeg` |
| `src/xense_harness/session.py` | `RobotSession`: observe, infer, execute, closed-loop `run_policy`, stop, reset, motion safety |
| `src/xense_harness/server/` | `create_server` MCP tools (`tools.py`); `serve`, `stdout_to_stderr`, `Transport` (`transport.py`) |
| `tests/` | Offline suites on `fakes.py`; stdio protocol tests spawn `noisy_stdio_server.py` |
| `scripts/` | `check-all.sh` gate runner, `check-docs.sh` doc length check |
| `../../examples/bi_flexiv_rizon4_rt/agent_main.py` | BiFlexiv composition root; reuses `main.py` recipe and run loading |

## Gate Commands

Run from the xense-openpi repository root.

| Check | Command |
|---|---|
| All gates (docs, ruff, format, tach, pytest) | `bash packages/xense-harness/scripts/check-all.sh` |
| Pre-commit hooks | `uv run --package xense-harness pre-commit run --all-files` |
| Docs check | `bash packages/xense-harness/scripts/check-docs.sh --readme-only --agents` |

## Workflow Hooks

- Run `uv run --package xense-harness pre-commit install` once per checkout; the hooks are scoped to this package and `agent_main.py`.
- Use `ship-issue` for confirmed changes, `verify-pr` for review, and `repo-docs` for README/AGENTS edits. Report offline and real-robot evidence separately.

## Enforcement

| Rule | Enforced by |
|---|---|
| Layer DAG `server -> session -> workspace -> contracts`; cross-module imports only through declared interfaces | `tach check` (`tach.toml`, `exact = true`) |
| Only `server` imports `mcp`, only `session` imports `xense_client`; undeclared packages (`lerobot`, `openpi`, `examples`) fail | `tach check-external` (`depends_on_external`) |
| Absolute imports only; mccabe complexity `<= 12` | `ruff` `TID252`, `C901` (`pyproject.toml`) |
| No new comments or docstrings | `no-comments` pre-commit hook |
| One motion job at a time; stale observations, non-finite or wrong-shape actions, and out-of-range `hz`/steps are rejected | `tests/test_session.py` |
| stdio stdout carries only JSON-RPC while robot code writes to fd 1 | `tests/test_server.py::test_stdio_stdout_carries_only_json_rpc` |
| `README.md` (`<= 150`) and `AGENTS.md` (`<= 100`) length | `bash scripts/check-docs.sh --readme-only --agents` |
| Tool descriptions match session behavior | Code review |
