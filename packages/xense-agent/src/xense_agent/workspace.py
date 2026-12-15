import dataclasses
import datetime as dt
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image


def encode_jpeg(image_hwc: np.ndarray, *, max_side: int = 640, quality: int = 85) -> bytes:
    image = Image.fromarray(np.ascontiguousarray(image_hwc.astype(np.uint8)))
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


@dataclasses.dataclass
class Workspace:
    root: Path

    @classmethod
    def create(cls, base: Path | str) -> "Workspace":
        session_id = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        root = Path(base).expanduser() / session_id
        for sub in ("obs", "chunks"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return cls(root)

    def __post_init__(self) -> None:
        self._log_lock = threading.Lock()

    def save_observation(self, obs_id: str, state: np.ndarray, jpegs: dict[str, bytes]) -> Path:
        directory = self.root / "obs" / obs_id
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "state.npy", state)
        for camera, data in jpegs.items():
            (directory / f"{camera}.jpg").write_bytes(data)
        return directory

    def save_chunk(self, chunk_id: str, actions: np.ndarray, metadata: dict[str, Any]) -> Path:
        path = self.root / "chunks" / f"{chunk_id}.npz"
        np.savez(path, actions=actions, metadata=json.dumps(metadata))
        return path

    def log(self, event: str, **fields: Any) -> None:
        record = {"t": time.time(), "event": event, **fields}
        with self._log_lock, (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
