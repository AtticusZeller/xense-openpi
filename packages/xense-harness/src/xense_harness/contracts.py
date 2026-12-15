import dataclasses
import enum
import threading
from typing import Any

import numpy as np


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
