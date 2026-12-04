from __future__ import annotations

import fcntl
import hashlib
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_PAUSED = "paused"
STATUS_FAILED = "failed"


class CheckpointError(RuntimeError):
    """Base class for durable run-stub failures."""


class CheckpointAgentUnavailable(CheckpointError):
    """The agent that owns the resumed step is not registered."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_run_id(run_id: str) -> str:
    text = str(run_id)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")
    if any(ord(character) > 127 for character in text):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        cleaned = f"{cleaned[:64]}-{digest}" if cleaned else f"run-{digest}"
    if not cleaned:
        cleaned = "run"
    if len(cleaned) > 96:
        digest = hashlib.sha256(str(run_id).encode("utf-8")).hexdigest()[:16]
        cleaned = f"{cleaned[:72]}-{digest}"
    return cleaned


class ToolCallReceipt(BaseModel):
    sequence: int
    call_id: str
    name: str
    arguments: Any = Field(default_factory=dict)
    content: str = ""
    message: dict[str, Any] = Field(default_factory=dict)
    agent_name: str | None = None
    context_variables: dict[str, Any] = Field(default_factory=dict)
    recorded_at: str = Field(default_factory=utc_now_iso)


class ToolCallState(BaseModel):
    sequence: int
    call_id: str
    name: str
    arguments: Any = Field(default_factory=dict)
    status: str = STATUS_RUNNING
    receipt: ToolCallReceipt | None = None


class RunCheckpoint(BaseModel):
    """Durable stub for one resumable Swarm run.

    ``generation`` is the monotonically increasing stub revision. The ordered
    ``completed_call_ids`` list is the replay barrier: a resumed queue never
    executes one of those call IDs again.
    """

    schema_version: int = SCHEMA_VERSION
    run_id: str
    generation: int = 0
    status: str = STATUS_RUNNING
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    initial_message_count: int = 0
    assistant_turns: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list)
    active_agent_name: str = "Agent"
    context_variables: dict[str, Any] = Field(default_factory=dict)
    completed_call_ids: list[str] = Field(default_factory=list)
    completed_calls: list[ToolCallReceipt] = Field(default_factory=list)
    tool_queue: list[ToolCallState] = Field(default_factory=list)
    pending_call_id: str | None = None
    last_error: str | None = None
    result_messages: list[dict[str, Any]] | None = None
    result_context_variables: dict[str, Any] | None = None

    @classmethod
    def from_run(
        cls,
        *,
        run_id: str,
        messages: list[dict[str, Any]],
        agent: Any,
        context_variables: dict[str, Any],
    ) -> "RunCheckpoint":
        return cls(
            run_id=run_id,
            initial_message_count=len(messages),
            messages=list(messages),
            active_agent_name=getattr(agent, "name", "Agent"),
            context_variables=dict(context_variables),
        )

    def advance(self) -> "RunCheckpoint":
        self.generation += 1
        self.updated_at = utc_now_iso()
        return self


class CheckpointStore:
    """Storage boundary for run stubs."""

    def load(self, run_id: str) -> RunCheckpoint | None:
        raise NotImplementedError

    def save(self, checkpoint: RunCheckpoint) -> None:
        raise NotImplementedError

    @contextmanager
    def run_lock(self, run_id: str) -> Iterator[None]:
        yield


class MemoryCheckpointStore(CheckpointStore):
    """In-memory store useful for unit tests and single-process runs."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, RunCheckpoint] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock_guard = threading.Lock()

    def load(self, run_id: str) -> RunCheckpoint | None:
        checkpoint = self._checkpoints.get(run_id)
        return checkpoint.model_copy(deep=True) if checkpoint is not None else None

    def save(self, checkpoint: RunCheckpoint) -> None:
        self._checkpoints[checkpoint.run_id] = checkpoint.model_copy(deep=True)

    @contextmanager
    def run_lock(self, run_id: str) -> Iterator[None]:
        with self._lock_guard:
            lock = self._locks.setdefault(run_id, threading.Lock())
        with lock:
            yield


class FileCheckpointStore(CheckpointStore):
    """JSON stub store with atomic replacement and cross-process run locks."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._thread_locks: dict[str, threading.Lock] = {}
        self._thread_guard = threading.Lock()

    def checkpoint_path(self, run_id: str) -> Path:
        return self.directory / f"{safe_run_id(run_id)}.checkpoint.json"

    def lock_path(self, run_id: str) -> Path:
        return self.directory / f"{safe_run_id(run_id)}.lock"

    def load(self, run_id: str) -> RunCheckpoint | None:
        path = self.checkpoint_path(run_id)
        if not path.is_file():
            return None
        return RunCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, checkpoint: RunCheckpoint) -> None:
        path = self.checkpoint_path(checkpoint.run_id)
        payload = checkpoint.model_dump_json(indent=2)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=self.directory,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except BaseException:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            raise

    @contextmanager
    def run_lock(self, run_id: str) -> Iterator[None]:
        with self._thread_guard:
            thread_lock = self._thread_locks.setdefault(run_id, threading.Lock())

        with thread_lock:
            lock_file = self.lock_path(run_id).open("a+", encoding="utf-8")
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_file.close()


def load_checkpoint(path: str | os.PathLike[str]) -> RunCheckpoint:
    return RunCheckpoint.model_validate_json(Path(path).read_text(encoding="utf-8"))
