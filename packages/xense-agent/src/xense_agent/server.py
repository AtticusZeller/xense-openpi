from collections.abc import Callable, Iterator
import contextlib
import functools
import json
import logging
import os
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image
import numpy as np

from xense_agent.session import ActionChunk
from xense_agent.session import RobotSession
from xense_agent.session import SessionError

Transport = Literal["stdio", "streamable-http"]

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
Controls a real robot through a VLA policy. Every motion is physical and irreversible.

Typical loop:
1. get_observation: look at the cameras and the state.
2. Pick the prompt. Omitting `prompt` lets the policy server inject the default prompt the model was
   trained with, which is the safest choice; a custom prompt is only useful if the model was trained
   on comparable task strings.
3. run_policy(max_steps, prompt?): the policy runs closed-loop on the robot for that subtask.
   Use job_status(wait_s=...) to wait, then get_observation to judge the result.
For step-by-step inspection: infer_action_chunk(prompt?) -> inspect the summary -> execute_action_chunk(chunk_id).
A chunk can only execute if its observation was taken after the robot last moved.

Call stop immediately if anything looks unsafe. reset_robot moves both arms to the start pose.
Observations, chunks and an event log are saved under the session workspace (see session_info).
"""


def _labeled(labels: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    return {label: round(float(v), 5) for label, v in zip(labels, values, strict=True)}


def _chunk_summary(session: RobotSession, chunk: ActionChunk) -> dict[str, Any]:
    obs = session.observation(chunk.obs_id)
    return {
        "chunk_id": chunk.chunk_id,
        "obs_id": chunk.obs_id,
        "prompt": chunk.prompt,
        "horizon": int(chunk.actions.shape[0]),
        "infer_ms": round(chunk.infer_ms, 1),
        "first": _labeled(session.action_labels, chunk.actions[0]),
        "last": _labeled(session.action_labels, chunk.actions[-1]),
        "last_minus_state": _labeled(session.action_labels, chunk.actions[-1] - obs.state),
        "file": str(session.workspace.root / "chunks" / f"{chunk.chunk_id}.npz"),
    }


def _reported[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except SessionError as e:
            raise ToolError(str(e)) from e
        except Exception as e:
            logger.exception("Tool %s failed", fn.__name__)
            raise ToolError(f"{type(e).__name__}: {e}") from e

    return wrapper


def create_server(
    session: RobotSession, *, name: str = "xense-robot", metadata: dict[str, Any] | None = None
) -> MCPServer:
    server = MCPServer(name=name, instructions=INSTRUCTIONS)

    @server.tool()
    @_reported
    def session_info() -> dict[str, Any]:
        """Workspace path, action layout, limits, policy server metadata and the active job."""
        active = session.active_job()
        return {
            "workspace": str(session.workspace.root),
            "action_labels": list(session.action_labels),
            "max_hz": session.limits.max_hz,
            "max_job_steps": session.limits.max_job_steps,
            "max_obs_age_s": session.limits.max_obs_age_s,
            "metadata": metadata or {},
            "active_job": active.summary() if active else None,
        }

    @server.tool(structured_output=False)
    @_reported
    def get_observation(cameras: list[str] | None = None) -> list[Any]:
        """Read cameras and robot state now. Returns obs_id, the labeled state and one JPEG per camera."""
        obs = session.observe()
        selected = {c: data for c, data in obs.jpegs.items() if cameras is None or c in cameras}
        header = {
            "obs_id": obs.obs_id,
            "state": _labeled(session.action_labels, obs.state),
            "cameras": list(selected),
            "saved_to": str(session.workspace.root / "obs" / obs.obs_id),
        }
        return [json.dumps(header), *(Image(data=data, format="jpeg") for data in selected.values())]

    @server.tool()
    @_reported
    def infer_action_chunk(prompt: str | None = None, obs_id: str | None = None) -> dict[str, Any]:
        """Query the policy for one action chunk from an observation (latest if obs_id is omitted).
        Omit `prompt` to use the server's default prompt. Does not move the robot."""
        return _chunk_summary(session, session.infer(prompt, obs_id))

    @server.tool()
    @_reported
    def execute_action_chunk(chunk_id: str, steps: int | None = None, hz: float = 30.0) -> dict[str, Any]:
        """Execute the first `steps` actions of a chunk open-loop at `hz` in the background. Returns the job."""
        return session.execute(chunk_id, hz=hz, steps=steps).summary()

    @server.tool()
    @_reported
    def run_policy(
        max_steps: int, prompt: str | None = None, hz: float = 30.0, replan_steps: int | None = None
    ) -> dict[str, Any]:
        """Run the policy closed-loop for up to `max_steps` actions in the background, re-observing and
        re-inferring after `replan_steps` actions (default: whole chunk). Omit `prompt` to use the server's
        default prompt. Returns the job."""
        return session.run_policy(prompt, hz=hz, max_steps=max_steps, replan_steps=replan_steps).summary()

    @server.tool()
    @_reported
    def job_status(job_id: str | None = None, wait_s: float = 0.0) -> dict[str, Any]:
        """Status of a job (latest if omitted). Blocks up to `wait_s` (max 60) seconds for it to finish."""
        job = session.job(job_id)
        job.finished.wait(min(max(wait_s, 0.0), 60.0))
        return job.summary()

    @server.tool()
    @_reported
    def stop() -> dict[str, Any]:
        """Stop the active job immediately. The robot holds its last commanded pose."""
        job = session.stop()
        return {"stopped": job.summary() if job else None}

    @server.tool()
    @_reported
    def reset_robot() -> dict[str, Any]:
        """Stop any job and move both arms to the recipe start pose (blocking)."""
        session.reset()
        return {"reset": True}

    return server


@contextlib.contextmanager
def stdout_to_stderr() -> Iterator[None]:
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def serve(server: MCPServer, transport: Transport, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=host, port=port)
