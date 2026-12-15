import json
import os
from pathlib import Path

import anyio
from mcp import Client

from xense_harness.server import create_server

from fakes import make_session

NOISY_SERVER = Path(__file__).with_name("noisy_stdio_server.py")


def _tests_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(NOISY_SERVER.parent), os.environ.get("PYTHONPATH", "")])}


def call(server, *calls):
    async def run():
        results = []
        async with Client(server) as client:
            for name, args in calls:
                results.append(await client.call_tool(name, args))
        return results

    return anyio.run(run)


def test_tools_drive_a_full_loop(tmp_path):
    session, env, policy = make_session(tmp_path)
    server = create_server(session)
    obs, chunk, executed, status = call(
        server,
        ("get_observation", {}),
        ("infer_action_chunk", {"prompt": "pick"}),
        ("execute_action_chunk", {"chunk_id": "chunk00002", "steps": 2, "hz": 100}),
        ("job_status", {"wait_s": 5}),
    )
    header = json.loads(obs.content[0].text)
    assert header["obs_id"] == "obs00001"
    assert set(header["state"]) == {"d0", "d1", "d2", "d3"}
    assert obs.content[1].type == "image"
    assert chunk.structured_content["chunk_id"] == "chunk00002"
    assert policy.calls[0]["prompt"] == "pick"
    assert executed.structured_content["state"] == "running"
    assert status.structured_content["state"] == "done"
    assert len(env.applied) == 2


def test_session_errors_reach_the_agent(tmp_path):
    session, _, _ = make_session(tmp_path)
    (result,) = call(create_server(session), ("execute_action_chunk", {"chunk_id": "chunk99999"}))
    assert result.is_error
    assert "Unknown chunk" in result.content[0].text


def test_stdio_survives_stdout_noise():
    import sys

    from mcp import StdioServerParameters

    params = StdioServerParameters(command=sys.executable, args=[str(NOISY_SERVER)], env=_tests_env())
    obs, _, _, status = call(
        params,
        ("get_observation", {}),
        ("infer_action_chunk", {"prompt": "pick"}),
        ("execute_action_chunk", {"chunk_id": "chunk00002", "steps": 3, "hz": 100}),
        ("job_status", {"wait_s": 5}),
    )
    assert json.loads(obs.content[0].text)["obs_id"] == "obs00001"
    assert status.structured_content["state"] == "done"
    assert status.structured_content["steps_done"] == 3


def test_stdio_stdout_carries_only_json_rpc():
    import subprocess
    import sys

    process = subprocess.Popen(
        [sys.executable, str(NOISY_SERVER)],
        env=_tests_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
    }
    stdout, stderr = process.communicate(json.dumps(initialize).encode() + b"\n", timeout=30)
    lines = stdout.decode().splitlines()
    assert lines, stderr.decode()
    for line in lines:
        assert json.loads(line)["jsonrpc"] == "2.0"
    assert b"noise during robot setup" in stderr
