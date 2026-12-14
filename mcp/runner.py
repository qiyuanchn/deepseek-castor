"""Tool execution engine for deepseek-castor."""

from __future__ import annotations

import collections
import concurrent.futures
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .ndjson import NdjsonAccumulator
from .ssh_utils import (
    PREFERRED_HOSTS,
    build_dsh_command,
    build_ssh_cmd,
    collect_remote_git_info,
    parse_ssh_config,
    probe_host,
    quote_remote_path,
    run_remote_command,
)
from .state import (
    generate_task_id,
    get_state_dir,
    list_task_states,
    load_task_state,
    round_log_paths,
    save_task_state,
    task_state_path,
    utc_now_iso,
    validate_task_id,
)

_REGISTRY_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[str, subprocess.Popen[str]] = {}
_CANCELLED_TASKS: set[str] = set()

_GIT_ROOT_PREFIX = "__DSH_GIT_ROOT__="


def _register_proc(task_id: str, proc: subprocess.Popen[str]) -> None:
    with _REGISTRY_LOCK:
        _CANCELLED_TASKS.discard(task_id)
        _ACTIVE_PROCS[task_id] = proc


def _unregister_proc(task_id: str) -> bool:
    with _REGISTRY_LOCK:
        _ACTIVE_PROCS.pop(task_id, None)
        return task_id in _CANCELLED_TASKS


def _is_active(task_id: str) -> bool:
    with _REGISTRY_LOCK:
        return task_id in _ACTIVE_PROCS


def _resolve_git_root(host: str, workdir: str) -> str:
    """Resolve remote git repository top-level directory."""
    cmd = (
        f"cd {quote_remote_path(workdir)} && "
        "ROOT=$(git rev-parse --show-toplevel) && "
        f'echo "{_GIT_ROOT_PREFIX}$ROOT"'
    )
    proc = run_remote_command(host, cmd, timeout=20, connect_timeout=10)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(
            f"Failed to resolve git root for worktree in '{workdir}' on '{host}': {err}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith(_GIT_ROOT_PREFIX):
            root = line[len(_GIT_ROOT_PREFIX) :].strip()
            if root:
                return root
    raise RuntimeError(
        f"Remote git rev-parse did not return a repository root for '{workdir}' on '{host}'"
    )


def _create_remote_worktree(
    host: str,
    git_root: str,
    worktree_path: str,
    branch_name: str,
) -> None:
    """Create a managed remote git worktree for a task."""
    wt_parent = f"{git_root}/.deepseek-worktrees"
    cmd = (
        f"mkdir -p {shlex.quote(wt_parent)} && "
        f"git -C {shlex.quote(git_root)} worktree add -b "
        f"{shlex.quote(branch_name)} {shlex.quote(worktree_path)}"
    )
    proc = run_remote_command(host, cmd, timeout=30, connect_timeout=10)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(
            f"Failed to create remote worktree '{worktree_path}' on branch '{branch_name}': {err}"
        )


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    """Gracefully terminate, then force-kill if still alive."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass


def _run_dsh_round(
    *,
    state_dir: Path,
    task_state: dict[str, Any],
    round_num: int,
    prompt_text: str,
    session_id: str | None,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Execute one dsh round over SSH, stream NDJSON events, and persist live state."""
    task_id = str(task_state["task_id"])
    host = str(task_state["host"])
    effective_workdir = str(task_state["effective_workdir"])
    permission_mode = str(task_state.get("permission_mode") or "workspace-write")
    approval_policy = str(task_state.get("approval_policy") or "never")
    profile = str(task_state.get("profile") or "headless")
    add_dirs = list(task_state.get("add_dirs") or [])

    events_file, stderr_file = round_log_paths(state_dir, task_id, round_num)
    events_file.parent.mkdir(parents=True, exist_ok=True)
    state_file = task_state_path(state_dir, task_id)

    inner_cmd = build_dsh_command(
        effective_workdir,
        permission_mode=permission_mode,
        approval_policy=approval_policy,
        profile=profile,
        session_id=session_id,
        add_dirs=add_dirs,
    )
    ssh_cmd = build_ssh_cmd(host, inner_cmd, disable_stdin=False, connect_timeout=15)

    start_mono = time.monotonic()
    task_state["round"] = round_num
    task_state["status"] = "running"
    task_state["round_started_at"] = utc_now_iso()
    task_state["artifacts"] = {
        "events_file": str(events_file),
        "stderr_file": str(stderr_file),
        "state_file": str(state_file),
    }
    save_task_state(state_dir, task_id, task_state)

    acc = NdjsonAccumulator(session_id=session_id)
    stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
    timed_out_flag = threading.Event()
    last_state_flush = time.monotonic()

    proc = subprocess.Popen(
        ssh_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    _register_proc(task_id, proc)

    def _on_timeout() -> None:
        timed_out_flag.set()
        _terminate_proc(proc)

    timer: threading.Timer | None = None
    if timeout_seconds and timeout_seconds > 0:
        timer = threading.Timer(float(timeout_seconds), _on_timeout)
        timer.daemon = True
        timer.start()

    def _drain_stderr(err_fh: Any) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            err_fh.write(line)
            err_fh.flush()
            stripped = line.rstrip("\r\n")
            if stripped:
                stderr_tail.append(stripped)

    def _feed_stdin() -> None:
        if proc.stdin is None:
            return
        try:
            payload = prompt_text if prompt_text.endswith("\n") else prompt_text + "\n"
            proc.stdin.write(payload)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    try:
        with (
            events_file.open("w", encoding="utf-8") as ev_fh,
            stderr_file.open("w", encoding="utf-8") as err_fh,
        ):
            stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
            stderr_thread = threading.Thread(
                target=_drain_stderr, args=(err_fh,), daemon=True
            )
            stdin_thread.start()
            stderr_thread.start()

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                event = acc.feed_line(raw_line)
                if event is None:
                    continue
                ev_fh.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                ev_fh.flush()

                ev_type = event.get("type")
                phase = event.get("phase")
                now_mono = time.monotonic()
                should_flush = (
                    ev_type in ("session", "final")
                    or (ev_type == "status" and phase in ("turn_start", "turn_end"))
                    or (now_mono - last_state_flush >= 1.0)
                )
                if should_flush:
                    if acc.session_id:
                        task_state["session_id"] = acc.session_id
                    task_state["current_turn"] = acc.current_turn
                    task_state["current_step"] = acc.current_step
                    task_state["steps_completed"] = acc.steps_completed
                    task_state["usage"] = dict(acc.usage)
                    save_task_state(state_dir, task_id, task_state)
                    last_state_flush = now_mono

            stdin_thread.join(timeout=2.0)
            stderr_thread.join(timeout=2.0)
            returncode = proc.wait()
    finally:
        if timer is not None:
            timer.cancel()
        was_cancelled = _unregister_proc(task_id)

    duration_seconds = round(time.monotonic() - start_mono, 2)
    err_summary = acc.error_summary()
    final_text = acc.resolved_final_text()

    if was_cancelled:
        status = "cancelled"
        if not err_summary:
            err_summary = "Task cancelled by user/orchestrator"
    elif timed_out_flag.is_set():
        status = "timeout"
        err_summary = f"Timed out after {timeout_seconds}s"
    elif err_summary is not None:
        status = "failed"
    elif returncode != 0:
        status = "failed"
        tail_msg = "\n".join(stderr_tail).strip()
        err_summary = (
            f"dsh/ssh exited with code {returncode}"
            + (f": {tail_msg}" if tail_msg else "")
        )
    elif acc.final_reason and acc.final_reason.get("kind") == "completed":
        status = "completed"
    elif acc.events_count > 0 and (final_text or acc.steps_completed > 0):
        status = "completed"
    else:
        status = "failed"
        tail_msg = "\n".join(stderr_tail).strip()
        err_summary = (
            "No valid dsh JSON events received"
            + (f": {tail_msg}" if tail_msg else "")
        )

    git_info: dict[str, Any]
    if was_cancelled or (returncode == 255 and acc.events_count == 0):
        git_info = {"is_git_repo": False, "status_short": "", "diff_stat": ""}
    else:
        git_info = collect_remote_git_info(host, effective_workdir)

    if acc.session_id:
        task_state["session_id"] = acc.session_id
    task_state["status"] = status
    task_state["round_finished_at"] = utc_now_iso()
    task_state["duration_seconds"] = duration_seconds
    task_state["current_turn"] = acc.current_turn
    task_state["current_step"] = acc.current_step
    task_state["steps_completed"] = acc.steps_completed
    task_state["usage"] = dict(acc.usage)
    task_state["final_text"] = final_text
    task_state["error"] = err_summary
    task_state["git"] = git_info
    save_task_state(state_dir, task_id, task_state)

    result: dict[str, Any] = {
        "task_id": task_id,
        "round": round_num,
        "status": status,
        "host": host,
        "workdir": task_state["workdir"],
        "effective_workdir": effective_workdir,
        "worktree_branch": task_state.get("worktree_branch"),
        "session_id": task_state.get("session_id"),
        "duration_seconds": duration_seconds,
        "usage": dict(acc.usage),
        "final_text": final_text if final_text else (err_summary or ""),
        "git": {
            "diff_stat": git_info.get("diff_stat", ""),
            "status_short": git_info.get("status_short", ""),
        },
        "artifacts": dict(task_state["artifacts"]),
    }
    if err_summary:
        result["error"] = err_summary
    return result


def deepseek_dispatch(
    host: str,
    workdir: str,
    spec: str,
    task_id: str | None = None,
    permission_mode: str = "workspace-write",
    approval_policy: str = "never",
    use_worktree: bool = False,
    add_dirs: list[str] | None = None,
    profile: str = "headless",
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    """Dispatch a new DeepSeek Harness task on a remote SSH host."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a non-empty string")
    if not isinstance(workdir, str) or not workdir.strip():
        raise ValueError("workdir must be a non-empty string")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("spec must be a non-empty string")

    host = host.strip()
    workdir = workdir.strip()
    resolved_task_id = validate_task_id(task_id) if task_id else generate_task_id()

    if _is_active(resolved_task_id):
        raise RuntimeError(f"Task '{resolved_task_id}' is already running")

    state_dir = get_state_dir()
    if task_state_path(state_dir, resolved_task_id).exists():
        raise ValueError(
            f"Task '{resolved_task_id}' already exists; use deepseek_resume or a new task_id"
        )

    resolved_add_dirs = [str(d).strip() for d in (add_dirs or []) if str(d).strip()]
    git_root: str | None = None
    worktree_path: str | None = None
    worktree_branch: str | None = None
    effective_workdir = workdir

    if use_worktree:
        git_root = _resolve_git_root(host, workdir)
        worktree_path = f"{git_root}/.deepseek-worktrees/{resolved_task_id}"
        worktree_branch = f"dsh/{resolved_task_id}"
        _create_remote_worktree(host, git_root, worktree_path, worktree_branch)
        effective_workdir = worktree_path
        git_dir = f"{git_root}/.git"
        if git_dir not in resolved_add_dirs:
            resolved_add_dirs.append(git_dir)

    task_state: dict[str, Any] = {
        "task_id": resolved_task_id,
        "status": "pending",
        "round": 1,
        "created_at": utc_now_iso(),
        "host": host,
        "workdir": workdir,
        "effective_workdir": effective_workdir,
        "use_worktree": bool(use_worktree),
        "git_root": git_root,
        "worktree_path": worktree_path,
        "worktree_branch": worktree_branch,
        "worktree_cleaned": False,
        "add_dirs": resolved_add_dirs,
        "permission_mode": permission_mode,
        "approval_policy": approval_policy,
        "profile": profile,
        "session_id": None,
        "usage": {},
    }

    return _run_dsh_round(
        state_dir=state_dir,
        task_state=task_state,
        round_num=1,
        prompt_text=spec,
        session_id=None,
        timeout_seconds=int(timeout_seconds),
    )


def deepseek_resume(
    task_id: str,
    feedback: str,
    permission_mode: str | None = None,
    approval_policy: str | None = None,
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    """Resume an existing DeepSeek Harness session with follow-up feedback."""
    safe_id = validate_task_id(task_id)
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("feedback must be a non-empty string")
    if _is_active(safe_id):
        raise RuntimeError(f"Task '{safe_id}' is currently running; wait or cancel first")

    state_dir = get_state_dir()
    task_state = load_task_state(state_dir, safe_id)
    session_id = task_state.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError(
            f"Task '{safe_id}' has no saved session_id and cannot be resumed"
        )

    if permission_mode is not None:
        task_state["permission_mode"] = permission_mode
    if approval_policy is not None:
        task_state["approval_policy"] = approval_policy

    next_round = int(task_state.get("round", 1)) + 1
    return _run_dsh_round(
        state_dir=state_dir,
        task_state=task_state,
        round_num=next_round,
        prompt_text=feedback,
        session_id=session_id,
        timeout_seconds=int(timeout_seconds),
    )


def deepseek_status(task_id: str | None = None) -> dict[str, Any]:
    """Return status for a single task or a summary list of recent/active tasks."""
    state_dir = get_state_dir()
    if task_id:
        safe_id = validate_task_id(task_id)
        data = load_task_state(state_dir, safe_id)
        active = _is_active(safe_id)
        data["is_active"] = active
        if data.get("status") == "running" and not active:
            data["status"] = "interrupted"
            data["note"] = (
                "Task was running when the MCP server/SSH process exited; "
                "you can resume it with deepseek_resume."
            )
        return data

    tasks = list_task_states(state_dir, limit=25)
    summaries: list[dict[str, Any]] = []
    active_count = 0
    for item in tasks:
        tid = str(item.get("task_id", ""))
        active = _is_active(tid) if tid else False
        if active:
            active_count += 1
        summaries.append(
            {
                "task_id": tid,
                "status": item.get("status"),
                "is_active": active,
                "host": item.get("host"),
                "round": item.get("round"),
                "session_id": item.get("session_id"),
                "effective_workdir": item.get("effective_workdir"),
                "worktree_branch": item.get("worktree_branch"),
                "duration_seconds": item.get("duration_seconds"),
                "usage": item.get("usage"),
                "updated_at": item.get("updated_at"),
            }
        )
    return {
        "active_count": active_count,
        "count": len(summaries),
        "tasks": summaries,
    }


def deepseek_cancel(task_id: str) -> dict[str, Any]:
    """Terminate the active SSH subprocess for `task_id` and mark it cancelled."""
    safe_id = validate_task_id(task_id)
    state_dir = get_state_dir()

    with _REGISTRY_LOCK:
        proc = _ACTIVE_PROCS.get(safe_id)
        if proc is not None:
            _CANCELLED_TASKS.add(safe_id)

    if proc is None:
        try:
            state = load_task_state(state_dir, safe_id)
            current_status = state.get("status", "unknown")
        except FileNotFoundError:
            current_status = "unknown"
        return {
            "task_id": safe_id,
            "cancelled": False,
            "status": current_status,
            "message": f"Task '{safe_id}' is not currently running",
        }

    _terminate_proc(proc)
    try:
        state = load_task_state(state_dir, safe_id)
        state["status"] = "cancelled"
        state["error"] = "Task cancelled by user/orchestrator"
        save_task_state(state_dir, safe_id, state)
    except FileNotFoundError:
        pass

    return {
        "task_id": safe_id,
        "cancelled": True,
        "status": "cancelled",
        "message": f"Terminated active SSH process for '{safe_id}'",
    }


def deepseek_cleanup_worktree(task_id: str, delete_branch: bool = False) -> dict[str, Any]:
    """Remove the remote git worktree (and optionally dsh/<task_id> branch) on host."""
    safe_id = validate_task_id(task_id)
    if _is_active(safe_id):
        raise RuntimeError(f"Cannot clean up worktree while task '{safe_id}' is running")

    state_dir = get_state_dir()
    state = load_task_state(state_dir, safe_id)
    host = str(state["host"])
    git_root = state.get("git_root")
    worktree_path = state.get("worktree_path")
    worktree_branch = state.get("worktree_branch")

    if not git_root or not worktree_path:
        return {
            "task_id": safe_id,
            "cleaned": False,
            "message": f"Task '{safe_id}' did not use a managed worktree",
        }

    q_root = shlex.quote(str(git_root))
    q_wt = shlex.quote(str(worktree_path))
    cmd = (
        f"if [ -d {q_wt} ]; then git -C {q_root} worktree remove --force {q_wt}; fi && "
        f"git -C {q_root} worktree prune"
    )
    proc = run_remote_command(host, cmd, timeout=30, connect_timeout=10)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Failed to remove remote worktree '{worktree_path}': {err}")

    branch_deleted = False
    branch_message: str | None = None
    if delete_branch and worktree_branch:
        q_br = shlex.quote(str(worktree_branch))
        br_cmd = (
            f"if git -C {q_root} show-ref --verify --quiet refs/heads/{q_br}; then "
            f"git -C {q_root} branch -D {q_br}; fi"
        )
        br_proc = run_remote_command(host, br_cmd, timeout=20, connect_timeout=10)
        if br_proc.returncode != 0:
            branch_message = (br_proc.stderr or br_proc.stdout).strip()
        else:
            branch_deleted = True

    state["worktree_cleaned"] = True
    if branch_deleted:
        state["branch_deleted"] = True
    save_task_state(state_dir, safe_id, state)

    res: dict[str, Any] = {
        "task_id": safe_id,
        "host": host,
        "worktree_path": worktree_path,
        "worktree_branch": worktree_branch,
        "cleaned": True,
        "branch_deleted": branch_deleted,
    }
    if branch_message:
        res["branch_warning"] = branch_message
    return res


def deepseek_hosts(probe: bool = False) -> dict[str, Any]:
    """List SSH hosts from ~/.ssh/config and optionally probe dsh/API-key/GPU status."""
    hosts = parse_ssh_config()
    if probe and hosts:
        max_workers = min(8, len(hosts))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(probe_host, entry["alias"]): entry for entry in hosts
            }
            for fut, entry in future_map.items():
                entry["probe"] = fut.result()

    return {
        "preferred_hosts": list(PREFERRED_HOSTS),
        "count": len(hosts),
        "hosts": hosts,
    }
