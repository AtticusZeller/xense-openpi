# xense-harness

MCP server that lets a coding agent (Claude Code, Codex, ...) drive a real Xense robot through an OpenPI
policy: read observations, query action chunks with its own prompts, and execute them.

It wraps any `xense_client` `Environment` + `BasePolicy`, so each robot needs only a small entry point.
The first one is [`examples/bi_flexiv_rizon4_rt/agent_main.py`](../../examples/bi_flexiv_rizon4_rt/agent_main.py).

## Install

On the robot host, in the robot client environment, from the xense-openpi root:

```bash
pip install -e packages/xense-client -e packages/xense-harness
```

## Quickstart (BiFlexiv, iPhone box packing)

Register the server with the agent on your workstation. With stdio, the agent starts the server over ssh,
so the robot connects when the agent session starts and homes when it ends:

```json
{
  "mcpServers": {
    "xense-robot": {
      "command": "ssh",
      "args": ["<robot-host>", "cd <xense-openpi> && conda run --no-capture-output -n <env> python -m examples.bi_flexiv_rizon4_rt.agent_main --args.run pack-iphone-box-agent --args.transport stdio"]
    }
  }
}
```

`pack-iphone-box-agent` selects bench 05 with recipe `forward-05-taccap-tilt` (tilted TacCap start pose)
and the policy server on xense-infer-03. Add `--args.dry-run true` for a first run: policy actions are
printed instead of executed, but connecting and `reset_robot` still move the arms to the start pose.

## Usage

| Tool | Moves robot | Purpose |
|---|---|---|
| `session_info` | no | Workspace path, action labels, limits, policy metadata, active job |
| `get_observation` | no | Labeled state + one JPEG per camera, returns `obs_id` |
| `infer_action_chunk(prompt?, obs_id?)` | no | One policy chunk; summary + `chunk_id` |
| `execute_action_chunk(chunk_id, steps?, hz)` | yes | Open-loop execution of a chunk in the background |
| `run_policy(max_steps, prompt?, hz, replan_steps?)` | yes | Closed-loop policy run for one subtask |
| `job_status(job_id?, wait_s)` | no | Progress; optionally waits for completion |
| `stop` | halts | Stops the active job; the arm holds its last target |
| `reset_robot` | yes | Moves to the recipe start pose |

- Omitting `prompt` sends none, so the policy server injects the training config's `default_prompt`.
- Only one motion job runs at a time. A chunk executes only if its observation was taken after the robot
  last moved and is younger than `--args.max-obs-age-s`. `hz` and step counts are capped, and non-finite
  or wrong-shape actions fail the job before reaching the driver.
- Each session writes `obs/<obs_id>/`, `chunks/<chunk_id>.npz`, and `events.jsonl` under
  `--args.workspace-root` (default `~/xense-harness-workspace/<timestamp>/`) on the robot host.
- `agent_main` accepts the same `--args.run` / `--args.robot-recipe` files as `main.py` and rejects RTC,
  decoupled runtime, Pico4 intervention, recording, and subscribe.

### Long-lived server (streamable-http)

```bash
python -m examples.bi_flexiv_rizon4_rt.agent_main --args.run pack-iphone-box-agent \
    --args.transport streamable-http --args.mcp-host 0.0.0.0 --args.mcp-port 8765
claude mcp add --transport http xense-robot http://<robot-host>:8765/mcp
```

There is no authentication: bind to a trusted LAN interface, or to `127.0.0.1` behind `ssh -L`.

## Development

Module boundaries and gates are in [AGENTS.md](AGENTS.md). Run all gates from the xense-openpi root:

```bash
bash packages/xense-harness/scripts/check-all.sh
```
