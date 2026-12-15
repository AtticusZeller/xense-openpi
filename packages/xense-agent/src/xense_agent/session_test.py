import json
import threading
import time

import numpy as np
import pytest
from xense_client import base_policy
from xense_client.runtime import environment

from xense_agent.session import JobState
from xense_agent.session import RobotSession
from xense_agent.session import SessionError
from xense_agent.session import SessionLimits
from xense_agent.workspace import Workspace

DIM = 4
HORIZON = 6
LABELS = tuple(f"d{i}" for i in range(DIM))


class FakeEnv(environment.Environment):
    def __init__(self) -> None:
        self.state = np.zeros(DIM, dtype=np.float32)
        self.applied: list[np.ndarray] = []
        self.resets = 0
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.resets += 1
        self.state[:] = 0

    def is_episode_complete(self) -> bool:
        return False

    def get_observation(self) -> dict:
        with self.lock:
            return {
                "state": self.state.copy(),
                "images": {"head": np.zeros((3, 8, 8), dtype=np.uint8)},
                "images_raw": {"head": np.full((16, 16, 3), 128, dtype=np.uint8)},
            }

    def apply_action(self, action: dict) -> None:
        with self.lock:
            self.applied.append(np.asarray(action["actions"]))
            self.state = np.asarray(action["actions"], dtype=np.float32).copy()


class FakePolicy(base_policy.BasePolicy):
    def __init__(self, actions: np.ndarray | None = None) -> None:
        self.calls: list[dict] = []
        self.actions = actions

    def infer(self, obs: dict) -> dict:
        self.calls.append(obs)
        if self.actions is not None:
            return {"actions": self.actions}
        steps = np.arange(1, HORIZON + 1, dtype=np.float32)[:, None]
        return {"actions": obs["state"][None, :] + steps * np.ones((1, DIM), dtype=np.float32)}


def make_session(tmp_path, policy=None, env=None, **limits):
    env = env or FakeEnv()
    policy = policy or FakePolicy()
    limits = {"max_hz": 1000.0, **limits}
    session = RobotSession(
        env, policy, Workspace.create(tmp_path), action_labels=LABELS, limits=SessionLimits(**limits)
    )
    return session, env, policy


def wait(job, timeout=5.0):
    assert job.finished.wait(timeout), job.summary()
    return job


def test_observe_saves_images_and_state(tmp_path):
    session, _, _ = make_session(tmp_path)
    obs = session.observe()
    directory = session.workspace.root / "obs" / obs.obs_id
    assert (directory / "head.jpg").read_bytes()[:2] == b"\xff\xd8"
    np.testing.assert_array_equal(np.load(directory / "state.npy"), np.zeros(DIM))


def test_infer_sends_prompt_and_does_not_move(tmp_path):
    session, env, policy = make_session(tmp_path)
    obs = session.observe()
    chunk = session.infer("pick the bottle", obs.obs_id)
    assert policy.calls[-1]["prompt"] == "pick the bottle"
    assert chunk.actions.shape == (HORIZON, DIM)
    assert env.applied == []
    assert (session.workspace.root / "chunks" / f"{chunk.chunk_id}.npz").exists()


def test_omitted_prompt_defers_to_server_default(tmp_path):
    session, _, policy = make_session(tmp_path)
    chunk = session.infer(None, session.observe().obs_id)
    assert "prompt" not in policy.calls[-1]
    assert chunk.prompt is None
    with pytest.raises(SessionError, match="omit it"):
        session.infer("  ")


def test_execute_runs_requested_steps(tmp_path):
    session, env, _ = make_session(tmp_path)
    chunk = session.infer("task", session.observe().obs_id)
    job = wait(session.execute(chunk.chunk_id, hz=200, steps=3))
    assert job.state == JobState.DONE
    assert len(env.applied) == 3
    np.testing.assert_array_equal(env.applied[-1], chunk.actions[2])


def test_chunk_from_before_motion_is_rejected(tmp_path):
    session, _, _ = make_session(tmp_path)
    first = session.infer("task", session.observe().obs_id)
    wait(session.execute(first.chunk_id, hz=200, steps=1))
    with pytest.raises(SessionError, match="before the robot last moved"):
        session.execute(first.chunk_id, hz=200)
    fresh = session.infer("task", session.observe().obs_id)
    assert wait(session.execute(fresh.chunk_id, hz=200)).state == JobState.DONE


def test_old_observation_is_rejected(tmp_path):
    session, _, _ = make_session(tmp_path, max_obs_age_s=0.01)
    chunk = session.infer("task", session.observe().obs_id)
    time.sleep(0.05)
    with pytest.raises(SessionError, match="old"):
        session.execute(chunk.chunk_id, hz=200)


def test_only_one_job_at_a_time_and_stop(tmp_path):
    session, env, _ = make_session(tmp_path)
    job = session.run_policy("task", hz=50, max_steps=1000)
    with pytest.raises(SessionError, match="still running"):
        session.run_policy("task", hz=50, max_steps=10)
    time.sleep(0.1)
    assert session.stop() is job
    assert job.state == JobState.STOPPED
    count = len(env.applied)
    time.sleep(0.1)
    assert len(env.applied) == count
    assert session.active_job() is None


def test_run_policy_replans(tmp_path):
    session, env, policy = make_session(tmp_path)
    job = wait(session.run_policy("task", hz=500, max_steps=10, replan_steps=4))
    assert job.state == JobState.DONE
    assert job.chunks_inferred == 3
    assert len(policy.calls) == 3
    assert len(env.applied) == 10


def test_non_finite_action_fails_job_without_sending(tmp_path):
    bad = np.full((HORIZON, DIM), np.nan, dtype=np.float32)
    session, env, _ = make_session(tmp_path, policy=FakePolicy(bad))
    chunk = session.infer("task", session.observe().obs_id)
    job = wait(session.execute(chunk.chunk_id, hz=200))
    assert job.state == JobState.FAILED
    assert "NaN" in job.error
    assert env.applied == []


def test_limits_are_enforced(tmp_path):
    session, _, _ = make_session(tmp_path, max_hz=60, max_job_steps=100)
    with pytest.raises(SessionError, match="hz"):
        session.run_policy("task", hz=120, max_steps=10)
    with pytest.raises(SessionError, match="steps"):
        session.run_policy("task", hz=30, max_steps=101)
    assert session.active_job() is None


def test_wrong_action_dim_is_rejected(tmp_path):
    session, _, _ = make_session(tmp_path, policy=FakePolicy(np.zeros((HORIZON, DIM + 1), dtype=np.float32)))
    with pytest.raises(SessionError, match="shape"):
        session.infer("task", session.observe().obs_id)


def test_reset_counts_as_motion(tmp_path):
    session, env, _ = make_session(tmp_path)
    chunk = session.infer("task", session.observe().obs_id)
    session.reset()
    assert env.resets == 1
    with pytest.raises(SessionError, match="before the robot last moved"):
        session.execute(chunk.chunk_id, hz=200)
    events = [json.loads(line)["event"] for line in (session.workspace.root / "events.jsonl").read_text().splitlines()]
    assert "reset" in events
