from collections.abc import Callable, Sequence
import dataclasses
import enum
import itertools
import threading
import time
from typing import Any

import numpy as np
from xense_client import base_policy as _base_policy
from xense_client.runtime import environment as _environment

from xense_agent.workspace import Workspace
from xense_agent.workspace import encode_jpeg


class SessionError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class Observation:
    obs_id: str
    timestamp: float
    state: np.ndarray
    payload: dict[str, Any]
    jpegs: dict[str, bytes]


@dataclasses.dataclass(frozen=True)
class ActionChunk:
    chunk_id: str
    obs_id: str
    prompt: str | None
    actions: np.ndarray
    infer_ms: float


class JobState(enum.StrEnum):
    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclasses.dataclass
class Job:
    job_id: str
    kind: str
    total_steps: int
    hz: float
    prompt: str | None = None
    steps_done: int = 0
    chunks_inferred: int = 0
    state: JobState = JobState.RUNNING
    error: str | None = None
    stop_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    finished: threading.Event = dataclasses.field(default_factory=threading.Event)

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "state": self.state.value,
            "prompt": self.prompt,
            "steps_done": self.steps_done,
            "total_steps": self.total_steps,
            "chunks_inferred": self.chunks_inferred,
            "hz": self.hz,
            "error": self.error,
        }


@dataclasses.dataclass(frozen=True)
class SessionLimits:
    max_hz: float = 60.0
    max_job_steps: int = 3000
    max_obs_age_s: float = 10.0


class RobotSession:
    def __init__(
        self,
        environment: _environment.Environment,
        policy: _base_policy.BasePolicy,
        workspace: Workspace,
        *,
        action_labels: Sequence[str],
        limits: SessionLimits | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._env = environment
        self._policy = policy
        self.workspace = workspace
        self.action_labels = tuple(action_labels)
        self.limits = limits or SessionLimits()
        self._clock = clock
        self._ids = itertools.count(1)
        self._state_lock = threading.Lock()
        self._obs_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._observations: dict[str, Observation] = {}
        self._chunks: dict[str, ActionChunk] = {}
        self._jobs: dict[str, Job] = {}
        self._active: Job | None = None
        self._last_motion_end = clock()
        self._latest_obs_id: str | None = None

    @property
    def action_dim(self) -> int:
        return len(self.action_labels)

    def _next_id(self, prefix: str) -> str:
        return f"{prefix}{next(self._ids):05d}"

    def observe(self) -> Observation:
        with self._obs_lock:
            payload = self._env.get_observation()
        timestamp = self._clock()
        state = np.asarray(payload["state"], dtype=np.float32)
        if state.shape != (self.action_dim,):
            raise SessionError(f"Expected state of shape ({self.action_dim},), got {state.shape}")
        obs = Observation(
            obs_id=self._next_id("obs"),
            timestamp=timestamp,
            state=state,
            payload=payload,
            jpegs={camera: encode_jpeg(image) for camera, image in _viewable_images(payload).items()},
        )
        with self._state_lock:
            self._observations[obs.obs_id] = obs
            self._latest_obs_id = obs.obs_id
        self.workspace.save_observation(obs.obs_id, obs.state, obs.jpegs)
        return obs

    def observation(self, obs_id: str | None) -> Observation:
        with self._state_lock:
            key = obs_id or self._latest_obs_id
            if key is None or key not in self._observations:
                raise SessionError(f"Unknown observation {obs_id!r}; call get_observation first")
            return self._observations[key]

    def infer(self, prompt: str | None, obs_id: str | None = None) -> ActionChunk:
        _check_prompt(prompt)
        obs = self.observation(obs_id)
        request = dict(obs.payload) if prompt is None else {**obs.payload, "prompt": prompt}
        start = time.perf_counter()
        with self._policy_lock:
            result = self._policy.infer(request)
        infer_ms = (time.perf_counter() - start) * 1000
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise SessionError(f"Expected actions of shape (H, {self.action_dim}), got {actions.shape}")
        chunk = ActionChunk(self._next_id("chunk"), obs.obs_id, prompt, actions, infer_ms)
        with self._state_lock:
            self._chunks[chunk.chunk_id] = chunk
        self.workspace.save_chunk(
            chunk.chunk_id, actions, {"obs_id": obs.obs_id, "prompt": prompt, "infer_ms": infer_ms}
        )
        self.workspace.log("infer", chunk_id=chunk.chunk_id, obs_id=obs.obs_id, prompt=prompt, infer_ms=infer_ms)
        return chunk

    def chunk(self, chunk_id: str) -> ActionChunk:
        with self._state_lock:
            if chunk_id not in self._chunks:
                raise SessionError(f"Unknown chunk {chunk_id!r}")
            return self._chunks[chunk_id]

    def execute(self, chunk_id: str, *, hz: float, steps: int | None = None) -> Job:
        chunk = self.chunk(chunk_id)
        obs = self.observation(chunk.obs_id)
        steps = len(chunk.actions) if steps is None else steps
        if not 1 <= steps <= len(chunk.actions):
            raise SessionError(f"steps must be in [1, {len(chunk.actions)}], got {steps}")
        with self._state_lock:
            self._require_idle()
            if obs.timestamp < self._last_motion_end:
                raise SessionError(
                    f"{chunk_id} was inferred from {obs.obs_id}, taken before the robot last moved; re-observe and re-infer"
                )
            age = self._clock() - obs.timestamp
            if age > self.limits.max_obs_age_s:
                raise SessionError(
                    f"{obs.obs_id} is {age:.1f}s old (limit {self.limits.max_obs_age_s:g}s); re-observe and re-infer"
                )
            job = self._start_job("execute_chunk", steps, hz, prompt=chunk.prompt)
        self._spawn(job, lambda step: chunk.actions[step])
        return job

    def run_policy(self, prompt: str | None, *, hz: float, max_steps: int, replan_steps: int | None = None) -> Job:
        _check_prompt(prompt)
        if replan_steps is not None and replan_steps < 1:
            raise SessionError("replan_steps must be >= 1")
        with self._state_lock:
            self._require_idle()
            job = self._start_job("run_policy", max_steps, hz, prompt=prompt)
        current: list[ActionChunk | None] = [None]
        index = [0]

        def next_action(_: int) -> np.ndarray:
            chunk = current[0]
            horizon = len(chunk.actions) if chunk is not None else 0
            limit = min(horizon, replan_steps or horizon)
            if chunk is None or index[0] >= limit:
                chunk = self.infer(prompt, self.observe().obs_id)
                current[0] = chunk
                index[0] = 0
                job.chunks_inferred += 1
            action = chunk.actions[index[0]]
            index[0] += 1
            return action

        self._spawn(job, next_action)
        return job

    def job(self, job_id: str | None = None) -> Job:
        with self._state_lock:
            if job_id is None:
                if not self._jobs:
                    raise SessionError("No job has been started")
                return list(self._jobs.values())[-1]
            if job_id not in self._jobs:
                raise SessionError(f"Unknown job {job_id!r}")
            return self._jobs[job_id]

    def active_job(self) -> Job | None:
        with self._state_lock:
            return self._active

    def stop(self, timeout_s: float = 5.0) -> Job | None:
        job = self.active_job()
        if job is None:
            return None
        job.stop_event.set()
        if not job.finished.wait(timeout_s):
            raise SessionError(f"{job.job_id} did not stop within {timeout_s:g}s")
        return job

    def reset(self) -> None:
        self.stop()
        with self._state_lock:
            self._require_idle()
        try:
            self._env.reset()
        finally:
            with self._state_lock:
                self._last_motion_end = self._clock()
        self.workspace.log("reset")

    def close(self) -> None:
        self.stop()

    def _require_idle(self) -> None:
        if self._active is not None:
            raise SessionError(f"{self._active.job_id} is still running; call stop or wait for it")

    def _start_job(self, kind: str, total_steps: int, hz: float, *, prompt: str | None) -> Job:
        if not 0 < hz <= self.limits.max_hz:
            raise SessionError(f"hz must be in (0, {self.limits.max_hz:g}], got {hz}")
        if not 1 <= total_steps <= self.limits.max_job_steps:
            raise SessionError(f"steps must be in [1, {self.limits.max_job_steps}], got {total_steps}")
        job = Job(self._next_id("job"), kind, total_steps, hz, prompt=prompt)
        self._jobs[job.job_id] = job
        self._active = job
        self.workspace.log("job_start", **job.summary())
        return job

    def _spawn(self, job: Job, next_action: Callable[[int], np.ndarray]) -> None:
        threading.Thread(target=self._drive, args=(job, next_action), name=job.job_id, daemon=True).start()

    def _drive(self, job: Job, next_action: Callable[[int], np.ndarray]) -> None:
        period = 1.0 / job.hz
        next_tick = time.monotonic()
        try:
            for step in range(job.total_steps):
                if job.stop_event.is_set():
                    job.state = JobState.STOPPED
                    return
                self._apply(next_action(step))
                job.steps_done += 1
                if self._env.is_episode_complete():
                    break
                next_tick += period
                sleep_for = next_tick - time.monotonic()
                if sleep_for > 0:
                    job.stop_event.wait(sleep_for)
                else:
                    next_tick = time.monotonic()
            job.state = JobState.STOPPED if job.stop_event.is_set() else JobState.DONE
        except Exception as e:
            job.state = JobState.FAILED
            job.error = f"{type(e).__name__}: {e}"
        finally:
            with self._state_lock:
                self._last_motion_end = self._clock()
                self._active = None
            self.workspace.log("job_end", **job.summary())
            job.finished.set()

    def _apply(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.action_dim,):
            raise SessionError(f"Expected one {self.action_dim}D action, got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise SessionError("Refusing to execute an action containing NaN or Inf")
        self._env.apply_action({"actions": action})


def _check_prompt(prompt: str | None) -> None:
    if prompt is not None and not prompt.strip():
        raise SessionError("prompt must be non-empty; omit it to use the policy server's default prompt")


def _viewable_images(payload: dict[str, Any]) -> dict[str, np.ndarray]:
    raw = payload.get("images_raw")
    if raw:
        return {camera: np.asarray(image) for camera, image in raw.items()}
    return {camera: np.moveaxis(np.asarray(image), 0, -1) for camera, image in payload.get("images", {}).items()}
