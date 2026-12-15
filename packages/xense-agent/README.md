# xense-agent

MCP server that lets a coding agent (Claude Code, Codex, ...) drive a real robot through an OpenPI policy:
read observations, query action chunks with its own prompts, and execute them.

It wraps any `xense_client` `Environment` + `BasePolicy`, so each robot example only needs a small entry
point. The first one is `examples/bi_flexiv_rizon4_rt/agent_main.py`.

## Tools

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

Omitting `prompt` sends no prompt, so the policy server injects the training config's `default_prompt`.

Safety rules enforced by the session: one motion job at a time; a chunk executes only if its observation
was taken after the robot last moved and is younger than `max_obs_age_s`; `hz` and step counts are capped;
non-finite or wrong-shape actions fail the job before reaching the driver.

Every session writes `obs/<obs_id>/{state.npy,<camera>.jpg}`, `chunks/<chunk_id>.npz` and `events.jsonl`
under `--args.workspace-root/<timestamp>/` on the robot host.

## Running (BiFlexiv)

On the robot host, in the client environment:

```bash
pip install -e packages/xense-client -e packages/xense-agent
```

The agent CLI accepts the same `--args.run` / `--args.robot-recipe` files as `main.py`. RTC, decoupled
runtime, Pico4 intervention, recording and subscribe are rejected. For iPhone box packing on bench 05 use
`--args.run pack-iphone-box-agent` (recipe `forward-05-taccap-tilt`, the tilted TacCap start pose).

Connecting and `reset_robot` move the arms to the recipe start pose even with `--args.dry-run true`;
dry run only suppresses policy actions.

### stdio (agent launches the server, here over ssh)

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

The robot connects when the agent session starts and disconnects (homing the arms) when it ends.
Robot-side logs are redirected to stderr so they never corrupt the protocol on stdout.

### streamable-http (long-lived server)

```bash
python -m examples.bi_flexiv_rizon4_rt.agent_main --args.run <run> \
    --args.transport streamable-http --args.mcp-host 0.0.0.0 --args.mcp-port 8765
claude mcp add --transport http xense-robot http://<robot-host>:8765/mcp
```

There is no authentication: bind to a trusted LAN interface or `127.0.0.1` behind `ssh -L`.

## Tests

```bash
uv run --package xense-agent pytest packages/xense-agent/src
```
