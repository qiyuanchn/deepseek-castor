"""Task state and artifact path management for deepseek-castor."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_STATE_LOCK = threading.Lock()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def get_state_dir() -> Path:
    """Resolve and initialize the state directory for tasks and logs."""
    raw = os.environ.get("DEEPSEEK_CASTOR_STATE_DIR", "").strip()
    if not raw or raw == "${PLUGIN_DATA}":
        base = Path.home() / ".local" / "state" / "deepseek-castor"
    else:
        base = Path(raw).expanduser()
    (base / "tasks").mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(parents=True, exist_ok=True)
    return base


def validate_task_id(task_id: str) -> str:
    """Validate task_id to prevent path traversal and invalid filenames."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    if ".." in task_id or not _TASK_ID_RE.match(task_id):
        raise ValueError(
            "task_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ and must not contain '..'"
        )
    return task_id


def generate_task_id() -> str:
    """Generate a unique, filesystem-safe task identifier."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"dsh-{stamp}-{uuid.uuid4().hex[:6]}"


def task_state_path(state_dir: Path, task_id: str) -> Path:
    """Return path to a task's JSON state file."""
    return state_dir / "tasks" / f"{validate_task_id(task_id)}.json"


def round_log_paths(state_dir: Path, task_id: str, round_num: int) -> tuple[Path, Path]:
    """Return (events_jsonl_path, stderr_log_path) for a given task round."""
    safe_id = validate_task_id(task_id)
    events_file = state_dir / "logs" / f"{safe_id}.round{round_num}.jsonl"
    stderr_file = state_dir / "logs" / f"{safe_id}.round{round_num}.stderr.log"
    return events_file, stderr_file


def save_task_state(state_dir: Path, task_id: str, data: dict[str, Any]) -> Path:
    """Atomically write task state JSON to disk."""
    path = task_state_path(state_dir, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["updated_at"] = utc_now_iso()
    tmp_path = path.with_suffix(f".json.tmp.{threading.get_ident()}.{os.getpid()}")
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    with _STATE_LOCK:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, path)
    return path


def load_task_state(state_dir: Path, task_id: str) -> dict[str, Any]:
    """Load task state JSON from disk."""
    path = task_state_path(state_dir, task_id)
    if not path.exists():
        raise FileNotFoundError(f"Unknown task_id: {task_id}")
    with _STATE_LOCK:
        return json.loads(path.read_text(encoding="utf-8"))


def list_task_states(state_dir: Path, limit: int = 25) -> list[dict[str, Any]]:
    """Return task states sorted by updated_at descending."""
    tasks_dir = state_dir / "tasks"
    if not tasks_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    with _STATE_LOCK:
        for file_path in tasks_dir.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    items.append(data)
            except (OSError, json.JSONDecodeError):
                continue
    items.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
    return items[:limit]
