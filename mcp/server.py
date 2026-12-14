#!/usr/bin/env python3
"""Newline-delimited JSON-RPC 2.0 stdio MCP server for deepseek-castor."""

from __future__ import annotations

import json
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Callable

# Support both `python3 mcp/server.py` and `import mcp.server`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.runner import (  # noqa: E402
    deepseek_cancel,
    deepseek_cleanup_worktree,
    deepseek_dispatch,
    deepseek_hosts,
    deepseek_resume,
    deepseek_status,
)

SERVER_NAME = "deepseek-castor"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "deepseek_dispatch",
        "description": (
            "Dispatch a coding or GPU experiment task to remote DeepSeek Harness (`dsh`) "
            "over SSH, streaming NDJSON events and returning final output plus git diff stats."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {
                    "type": "string",
                    "description": "SSH host alias from ~/.ssh/config (e.g., dual1_internet, dual4_internet, octo6000_internet).",
                },
                "workdir": {
                    "type": "string",
                    "description": "Remote working directory path on the target host.",
                },
                "spec": {
                    "type": "string",
                    "description": "Structured task specification prompt piped to dsh stdin.",
                },
                "task_id": {
                    "type": "string",
                    "description": "Optional unique task identifier (auto-generated if omitted).",
                },
                "permission_mode": {
                    "type": "string",
                    "default": "workspace-write",
                    "description": "dsh --permission-mode value (default: workspace-write).",
                },
                "approval_policy": {
                    "type": "string",
                    "default": "never",
                    "description": "dsh --approval-policy value (default: never).",
                },
                "use_worktree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Run inside an isolated remote git worktree <git_root>/.deepseek-worktrees/<task_id> on branch dsh/<task_id>.",
                },
                "add_dirs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra directories passed to dsh via repeatable --add-dir.",
                },
                "profile": {
                    "type": "string",
                    "default": "headless",
                    "description": "dsh profile/subcommand (default: headless).",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "default": 1800,
                    "description": "Maximum execution time in seconds before terminating SSH (default: 1800).",
                },
            },
            "required": ["host", "workdir", "spec"],
        },
    },
    {
        "name": "deepseek_resume",
        "description": (
            "Resume an existing remote DeepSeek Harness session by task_id with review feedback or follow-up instructions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Existing task_id from deepseek_dispatch.",
                },
                "feedback": {
                    "type": "string",
                    "description": "Follow-up prompt or rework feedback piped to dsh stdin.",
                },
                "permission_mode": {
                    "type": "string",
                    "description": "Optional override for dsh --permission-mode.",
                },
                "approval_policy": {
                    "type": "string",
                    "description": "Optional override for dsh --approval-policy.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "default": 1800,
                    "description": "Maximum execution time in seconds (default: 1800).",
                },
            },
            "required": ["task_id", "feedback"],
        },
    },
    {
        "name": "deepseek_status",
        "description": (
            "Inspect live or completed status of a single task_id, or list recent and active tasks when task_id is omitted."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Optional task_id to inspect; omit to list recent/active tasks.",
                },
            },
        },
    },
    {
        "name": "deepseek_cancel",
        "description": "Terminate the active SSH subprocess for a running task_id and mark it cancelled.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Running task_id to cancel.",
                },
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "deepseek_cleanup_worktree",
        "description": "Remove the remote git worktree created for a task (and optionally delete its dsh/<task_id> branch).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Task identifier whose remote worktree should be removed.",
                },
                "delete_branch": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, also force-delete the dsh/<task_id> git branch on the remote host.",
                },
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "deepseek_hosts",
        "description": (
            "List configured SSH hosts from ~/.ssh/config (highlighting dual1_internet, dual4_internet, octo6000_internet). "
            "Optionally probe dsh, DEEPSEEK_API_KEY presence, and nvidia-smi GPU status in parallel."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, SSH to each host in parallel to check dsh, DEEPSEEK_API_KEY presence, and GPUs.",
                },
            },
        },
    },
]

_TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "deepseek_dispatch": deepseek_dispatch,
    "deepseek_resume": deepseek_resume,
    "deepseek_status": deepseek_status,
    "deepseek_cancel": deepseek_cancel,
    "deepseek_cleanup_worktree": deepseek_cleanup_worktree,
    "deepseek_hosts": deepseek_hosts,
}


class StdioMcpServer:
    """Thread-safe newline-delimited JSON-RPC 2.0 MCP server."""

    def __init__(self, stdin: Any = None, stdout: Any = None) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout
        self._write_lock = threading.Lock()
        self._worker_threads: list[threading.Thread] = []
        self._threads_lock = threading.Lock()

    def write_message(self, payload: dict[str, Any]) -> None:
        """Write one JSON-RPC message line to stdout under lock."""
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._write_lock:
            self._stdout.write(encoded + "\n")
            self._stdout.flush()

    def send_result(self, req_id: Any, result: Any) -> None:
        self.write_message({"jsonrpc": "2.0", "id": req_id, "result": result})

    def send_error(self, req_id: Any, code: int, message: str, data: Any = None) -> None:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        self.write_message({"jsonrpc": "2.0", "id": req_id, "error": err})

    def _call_tool_worker(self, req_id: Any, name: str, arguments: dict[str, Any]) -> None:
        handler = _TOOL_HANDLERS.get(name)
        if handler is None:
            self.send_result(
                req_id,
                {
                    "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                    "isError": True,
                },
            )
            return
        try:
            result = handler(**arguments)
            self.send_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self.send_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "error": str(exc),
                                    "type": type(exc).__name__,
                                    "traceback": traceback.format_exc(limit=5),
                                },
                                ensure_ascii=False,
                                indent=2,
                            ),
                        }
                    ],
                    "isError": True,
                },
            )

    def handle_request(self, msg: dict[str, Any]) -> None:
        """Handle a single decoded JSON-RPC request or notification."""
        if msg.get("jsonrpc") != "2.0":
            if "id" in msg:
                self.send_error(msg.get("id"), -32600, "Invalid Request: jsonrpc must be '2.0'")
            return

        method = msg.get("method")
        if not isinstance(method, str):
            if "id" in msg:
                self.send_error(msg.get("id"), -32600, "Invalid Request: missing method")
            return

        has_id = "id" in msg
        req_id = msg.get("id")
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if has_id:
                self.send_error(req_id, -32602, "Invalid params: expected object")
            return

        # Notifications have no `id` and must not elicit a response.
        if not has_id or method.startswith("notifications/"):
            return

        if method == "initialize":
            proto = params.get("protocolVersion")
            if not isinstance(proto, str) or not proto:
                proto = DEFAULT_PROTOCOL_VERSION
            self.send_result(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )
            return

        if method == "ping":
            self.send_result(req_id, {})
            return

        if method == "tools/list":
            self.send_result(req_id, {"tools": TOOLS})
            return

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                self.send_error(
                    req_id,
                    -32602,
                    "Invalid params: tools/call requires string 'name' and object 'arguments'",
                )
                return
            worker = threading.Thread(
                target=self._call_tool_worker,
                args=(req_id, tool_name, arguments),
                daemon=True,
            )
            with self._threads_lock:
                self._worker_threads = [t for t in self._worker_threads if t.is_alive()]
                self._worker_threads.append(worker)
            worker.start()
            return

        self.send_error(req_id, -32601, f"Method not found: {method}")

    def serve_forever(self, wait_workers_on_eof: bool = True) -> None:
        """Read newline-delimited JSON-RPC messages until EOF."""
        for raw_line in self._stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                self.send_error(None, -32700, f"Parse error: {exc}")
                continue
            if not isinstance(msg, dict):
                self.send_error(None, -32600, "Invalid Request: expected JSON object")
                continue
            self.handle_request(msg)

        if wait_workers_on_eof:
            with self._threads_lock:
                threads = list(self._worker_threads)
            for t in threads:
                t.join()


def main() -> int:
    server = StdioMcpServer()
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
