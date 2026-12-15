import threading

import numpy as np
from xense_client import base_policy
from xense_client.runtime import environment

from xense_harness.contracts import SessionLimits
from xense_harness.session import RobotSession
from xense_harness.workspace import Workspace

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
