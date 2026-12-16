"""Comprehensive unit tests for deepseek-castor MCP server and helpers."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from mcp import runner, ssh_utils  # noqa: E402
from mcp.ndjson import NdjsonAccumulator  # noqa: E402
from mcp.server import TOOLS, StdioMcpServer  # noqa: E402
from mcp.ssh_utils import (  # noqa: E402
    build_dsh_command,
    build_ssh_cmd,
    parse_probe_output,
    parse_ssh_config,
    quote_remote_path,
)


class TestNdjsonAccumulator(unittest.TestCase):
    def test_success_stream_with_noise_and_multi_step_usage(self) -> None:
        acc = NdjsonAccumulator()
        lines = [
            "🚀 代理已开启",
            "",
            "Welcome to Ubuntu 22.04 LTS",
            json.dumps({"type": "session", "sessionId": "session-abc123", "cwd": "/home/zqy/proj"}),
            json.dumps({"type": "status", "phase": "turn_start", "turn": 1}),
            json.dumps({"type": "status", "phase": "step_start", "turn": 1, "step": 1}),
            json.dumps({"type": "thinking", "text": "Analyzing code..."}),
            json.dumps({"type": "text", "text": "Part 1. "}),
            json.dumps(
                {
                    "type": "status",
                    "phase": "step_end",
                    "turn": 1,
                    "step": 1,
                    "usage": {
                        "inputTokens": 100,
                        "outputTokens": 40,
                        "cacheReadTokens": 20,
                        "cacheWriteTokens": 5,
                        "totalTokens": 165,
                    },
                }
            ),
            json.dumps({"type": "status", "phase": "step_start", "turn": 1, "step": 2}),
            json.dumps({"type": "text", "text": "Part 2."}),
            json.dumps(
                {
                    "type": "status",
                    "phase": "step_end",
                    "turn": 1,
                    "step": 2,
                    "usage": {
                        "inputTokens": 120,
                        "outputTokens": 30,
                        "cacheReadTokens": 50,
                        "cacheWriteTokens": 0,
                        "totalTokens": 200,
                    },
                }
            ),
            json.dumps({"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}}),
            json.dumps(
                {
                    "type": "final",
                    "sessionId": "session-abc123",
                    "reason": {"kind": "completed"},
                    "text": "Completed cleanly.",
                }
            ),
            "{not valid json",
            "[1, 2, 3]",
        ]

        parsed = [acc.feed_line(line) for line in lines]
        valid_events = [ev for ev in parsed if ev is not None]

        self.assertEqual(len(valid_events), 11)
        self.assertEqual(acc.noise_lines_ignored, 4)
        self.assertEqual(acc.session_id, "session-abc123")
        self.assertEqual(acc.remote_cwd, "/home/zqy/proj")
        self.assertEqual(acc.steps_completed, 2)
        self.assertEqual(acc.thinking_count, 1)
        self.assertEqual(
            acc.usage,
            {
                "inputTokens": 220,
                "outputTokens": 70,
                "cacheReadTokens": 70,
                "cacheWriteTokens": 5,
                "totalTokens": 365,
            },
        )
        self.assertEqual(acc.resolved_final_text(), "Completed cleanly.")
        self.assertIsNone(acc.error_summary())

    def test_error_in_turn_end_and_final(self) -> None:
        acc = NdjsonAccumulator()
        acc.feed_line(json.dumps({"type": "session", "sessionId": "session-err1", "cwd": "/tmp"}))
        acc.feed_line(
            json.dumps(
                {
                    "type": "status",
                    "phase": "turn_end",
                    "turn": 1,
                    "reason": {
                        "kind": "error",
                        "error": {"code": "API_TIMEOUT", "message": "Upstream timeout"},
                    },
                }
            )
        )
        self.assertEqual(acc.error_summary(), "[API_TIMEOUT] Upstream timeout")

        acc.feed_line(
            json.dumps(
                {
                    "type": "final",
                    "sessionId": "session-err1",
                    "reason": {
                        "kind": "error",
                        "error": {"code": "EXEC_FAILED", "message": "Command failed"},
                    },
                    "text": "",
                }
            )
        )
        self.assertEqual(acc.error_summary(), "[EXEC_FAILED] Command failed")


class TestSshUtils(unittest.TestCase):
    def test_quote_remote_path(self) -> None:
        self.assertEqual(quote_remote_path("~"), '"$HOME"')
        self.assertEqual(quote_remote_path("~/my repo/sub"), '"$HOME"/\'my repo/sub\'')
        self.assertEqual(quote_remote_path("/home/zqy/work space"), "'/home/zqy/work space'")
        with self.assertRaises(ValueError):
            quote_remote_path("   ")

    def test_build_dsh_and_ssh_cmd(self) -> None:
        inner = build_dsh_command(
            "~/proj/repo",
            permission_mode="workspace-write",
            approval_policy="never",
            profile="headless",
            session_id="session-999",
            add_dirs=["/data/repo/.git", "~/shared dir"],
        )
        self.assertIn('cd "$HOME"/proj/repo && exec dsh headless --json', inner)
        self.assertIn("--session-id session-999", inner)
        self.assertIn("--approval-policy never", inner)
        self.assertIn("--permission-mode workspace-write", inner)
        self.assertIn("--add-dir /data/repo/.git", inner)
        self.assertIn('--add-dir "$HOME"/\'shared dir\'', inner)

        ssh_cmd = build_ssh_cmd("octo6000_internet", inner)
        self.assertEqual(ssh_cmd[0], "ssh")
        self.assertIn("-T", ssh_cmd)
        self.assertIn("BatchMode=yes", ssh_cmd)
        self.assertIn("ControlMaster=auto", ssh_cmd)
        self.assertIn("ControlPersist=600", ssh_cmd)
        self.assertIn("ControlPath=~/.ssh/cm-%C", ssh_cmd)
        self.assertNotIn("-n", ssh_cmd)
        self.assertEqual(ssh_cmd[-2], "octo6000_internet")
        self.assertTrue(ssh_cmd[-1].startswith("bash -lc "))
        self.assertIn("source ~/.bashrc </dev/null >/dev/null 2>&1 || true", ssh_cmd[-1])
        self.assertIn('export PATH="$HOME/.local/bin:$PATH"', ssh_cmd[-1])

    def test_parse_ssh_config(self) -> None:
        cfg_text = """
# Comment line
Host other_box
  HostName 10.0.0.5
  User alice
  Port=2222

Host octo6000_internet
  HostName 172.30.0.20
  User zqy

Host dual1 dual1_internet
  HostName 172.30.0.40
  User zqy
  IdentityFile ~/.ssh/id_ed25519

Host dual4_internet
  HostName 172.30.0.70
  User zqy

Host *.internal
  User wildcard_only

Host *
  User fallback_user
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config"
            cfg_path.write_text(cfg_text, encoding="utf-8")
            hosts = parse_ssh_config(cfg_path)

        aliases = [h["alias"] for h in hosts]
        # Preferred hosts come first in canonical order, wildcards are excluded
        self.assertEqual(
            aliases,
            ["dual1_internet", "dual4_internet", "octo6000_internet", "other_box", "dual1"],
        )
        by_alias = {h["alias"]: h for h in hosts}
        self.assertTrue(by_alias["dual1_internet"]["preferred"])
        self.assertTrue(by_alias["dual4_internet"]["preferred"])
        self.assertTrue(by_alias["octo6000_internet"]["preferred"])
        self.assertFalse(by_alias["other_box"]["preferred"])
        self.assertEqual(by_alias["other_box"]["port"], 2222)
        self.assertEqual(by_alias["dual1_internet"]["identity_file"], "~/.ssh/id_ed25519")
        self.assertNotIn("*", aliases)
        self.assertNotIn("*.internal", aliases)

    def test_parse_probe_output_never_leaks_key(self) -> None:
        sample_stdout = """🚀 代理已开启
__DSH_PROBE_START__
DSH_AVAILABLE=1
DSH_PATH=/home/zqy/.local/bin/dsh
HAS_API_KEY=1
__GPU_START__
0, NVIDIA RTX 6000 Ada Generation, 49140 MiB, 48000 MiB, 0 %
1, NVIDIA RTX 6000 Ada Generation, 49140 MiB, 48000 MiB, 2 %
__GPU_END__
__DSH_PROBE_END__
"""
        parsed = parse_probe_output("octo6000_internet", sample_stdout, "", 0)
        self.assertTrue(parsed["reachable"])
        self.assertTrue(parsed["dsh_available"])
        self.assertEqual(parsed["dsh_path"], "/home/zqy/.local/bin/dsh")
        self.assertIs(parsed["has_deepseek_api_key"], True)
        self.assertEqual(len(parsed["gpus"]), 2)
        self.assertIsNone(parsed["error"])


class _FakePopen:
    """Minimal mock for subprocess.Popen supporting streaming stdout/stderr and termination."""

    def __init__(
        self,
        stdout_lines: list[str],
        stderr_lines: list[str] | None = None,
        returncode: int = 0,
        block_until_terminated: bool = False,
    ) -> None:
        self._stdout_lines = stdout_lines
        self._stderr_lines = stderr_lines or []
        self._returncode = returncode
        self._terminated = threading.Event()
        self._block = block_until_terminated
        self.stdin_received: list[str] = []

        self.stdin = self._FakeStdin(self.stdin_received)
        self.stdout = self._iter_stdout()
        self.stderr = iter(self._stderr_lines)

    class _FakeStdin:
        def __init__(self, sink: list[str]) -> None:
            self._sink = sink

        def write(self, data: str) -> int:
            self._sink.append(data)
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    def _iter_stdout(self):
        for line in self._stdout_lines:
            yield line
        if self._block:
            self._terminated.wait(timeout=5.0)

    def poll(self) -> int | None:
        return None if (self._block and not self._terminated.is_set()) else self._returncode

    def terminate(self) -> None:
        self._returncode = -15
        self._terminated.set()

    def kill(self) -> None:
        self._returncode = -9
        self._terminated.set()

    def wait(self, timeout: float | None = None) -> int:
        if self._block:
            self._terminated.wait(timeout=timeout)
        return self._returncode


class TestMcpServerAndRunner(unittest.TestCase):
    def test_jsonrpc_handshake_and_tools_list(self) -> None:
        requests = [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            "{bad json",
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "unknown/method"}),
        ]
        stdin = io.StringIO("\n".join(requests) + "\n")
        stdout = io.StringIO()
        server = StdioMcpServer(stdin=stdin, stdout=stdout)
        server.serve_forever()

        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        # notifications/initialized must NOT produce a response
        self.assertEqual(len(responses), 5)

        init_resp = responses[0]
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "deepseek-castor")
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")

        ping_resp = responses[1]
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

        list_resp = responses[2]
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            tool_names,
            [t["name"] for t in TOOLS],
        )
        self.assertIn("deepseek_dispatch", tool_names)
        self.assertIn("deepseek_hosts", tool_names)

        parse_err = responses[3]
        self.assertEqual(parse_err["error"]["code"], -32700)

        method_err = responses[4]
        self.assertEqual(method_err["error"]["code"], -32601)

    def test_dispatch_worktree_resume_status_cleanup_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("DEEPSEEK_CASTOR_STATE_DIR")
            os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = tmpdir
            try:
                remote_calls: list[list[str]] = []

                def fake_run_remote(host: str, inner_cmd: str, **kwargs):
                    remote_calls.append([host, inner_cmd])
                    if (
                        "git rev-parse --show-toplevel" in inner_cmd
                        and "worktree add" in inner_cmd
                    ):
                        return subprocess.CompletedProcess(
                            ["ssh"],
                            0,
                            stdout="Preparing worktree\n__DSH_GIT_ROOT__=/home/zqy/repo\n",
                            stderr="",
                        )
                    if "__DSH_GIT_STATUS__" in inner_cmd:
                        return subprocess.CompletedProcess(
                            ["ssh"],
                            0,
                            stdout=(
                                "__DSH_GIT_STATUS__\n"
                                " M src/app.py\n"
                                "__DSH_GIT_DIFF__\n"
                                " src/app.py | 4 ++--\n"
                                "__DSH_GIT_END__\n"
                            ),
                            stderr="",
                        )
                    if "worktree remove" in inner_cmd:
                        return subprocess.CompletedProcess(["ssh"], 0, stdout="", stderr="")
                    if "branch -D" in inner_cmd:
                        return subprocess.CompletedProcess(["ssh"], 0, stdout="Deleted branch\n", stderr="")
                    return subprocess.CompletedProcess(["ssh"], 0, stdout="", stderr="")

                round1_lines = [
                    "🚀 代理已开启\n",
                    json.dumps({"type": "session", "sessionId": "session-r1", "cwd": "/home/zqy/repo/.deepseek-worktrees/task-wt-1"}) + "\n",
                    json.dumps({"type": "status", "phase": "step_end", "turn": 1, "step": 1, "usage": {"inputTokens": 50, "outputTokens": 10, "cacheReadTokens": 0, "cacheWriteTokens": 0, "totalTokens": 60}}) + "\n",
                    json.dumps({"type": "final", "sessionId": "session-r1", "reason": {"kind": "completed"}, "text": "Round 1 done"}) + "\n",
                ]
                round2_lines = [
                    json.dumps({"type": "session", "sessionId": "session-r1", "cwd": "/home/zqy/repo/.deepseek-worktrees/task-wt-1"}) + "\n",
                    json.dumps({"type": "status", "phase": "step_end", "turn": 2, "step": 1, "usage": {"inputTokens": 80, "outputTokens": 20, "cacheReadTokens": 10, "cacheWriteTokens": 0, "totalTokens": 110}}) + "\n",
                    json.dumps({"type": "final", "sessionId": "session-r1", "reason": {"kind": "completed"}, "text": "Round 2 fixed"}) + "\n",
                ]
                popen_cmds: list[list[str]] = []
                popens = [_FakePopen(round1_lines), _FakePopen(round2_lines)]

                def fake_popen(cmd, **kwargs):
                    popen_cmds.append(cmd)
                    return popens.pop(0)

                with (
                    mock.patch.object(runner, "run_remote_command", side_effect=fake_run_remote),
                    mock.patch.object(ssh_utils, "run_remote_command", side_effect=fake_run_remote),
                    mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen),
                ):
                    res1 = runner.deepseek_dispatch(
                        host="octo6000_internet",
                        workdir="~/repo",
                        spec="Implement feature X",
                        task_id="task-wt-1",
                        use_worktree=True,
                    )
                    worktree_prep_calls = [
                        c
                        for c in remote_calls
                        if "git rev-parse --show-toplevel" in c[1]
                        or "worktree add" in c[1]
                    ]
                    self.assertEqual(len(worktree_prep_calls), 1)
                    self.assertEqual(res1["status"], "completed")
                    self.assertEqual(res1["round"], 1)
                    self.assertEqual(res1["session_id"], "session-r1")
                    self.assertEqual(
                        res1["effective_workdir"],
                        "/home/zqy/repo/.deepseek-worktrees/task-wt-1",
                    )
                    self.assertEqual(res1["worktree_branch"], "dsh/task-wt-1")
                    self.assertEqual(res1["git"]["status_short"], " M src/app.py")
                    self.assertIn("--add-dir /home/zqy/repo/.git", popen_cmds[0][-1])

                    status_one = runner.deepseek_status("task-wt-1")
                    self.assertEqual(status_one["status"], "completed")
                    self.assertFalse(status_one["is_active"])

                    res2 = runner.deepseek_resume(
                        task_id="task-wt-1",
                        feedback="Please add unit tests",
                    )
                    self.assertEqual(res2["round"], 2)
                    self.assertEqual(res2["final_text"], "Round 2 fixed")
                    self.assertIn("--session-id session-r1", popen_cmds[1][-1])
                    self.assertTrue(Path(res2["artifacts"]["events_file"]).exists())

                    cleanup = runner.deepseek_cleanup_worktree("task-wt-1", delete_branch=True)
                    self.assertTrue(cleanup["cleaned"])
                    self.assertTrue(cleanup["branch_deleted"])
            finally:
                if old_env is None:
                    os.environ.pop("DEEPSEEK_CASTOR_STATE_DIR", None)
                else:
                    os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = old_env

    def test_concurrent_tools_call_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("DEEPSEEK_CASTOR_STATE_DIR")
            os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = tmpdir
            try:
                started = threading.Event()
                blocking_proc = _FakePopen(
                    stdout_lines=[
                        json.dumps({"type": "session", "sessionId": "session-hang", "cwd": "/tmp"}) + "\n"
                    ],
                    block_until_terminated=True,
                )

                def fake_popen(cmd, **kwargs):
                    started.set()
                    return blocking_proc

                with (
                    mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen),
                    mock.patch.object(
                        runner,
                        "collect_remote_git_info",
                        return_value={"is_git_repo": False, "status_short": "", "diff_stat": ""},
                    ),
                ):
                    dispatch_result_holder: list[dict] = []

                    def run_dispatch() -> None:
                        dispatch_result_holder.append(
                            runner.deepseek_dispatch(
                                host="dual1_internet",
                                workdir="/tmp/proj",
                                spec="Long task",
                                task_id="task-cancel-1",
                            )
                        )

                    t = threading.Thread(target=run_dispatch, daemon=True)
                    t.start()
                    self.assertTrue(started.wait(timeout=3.0))
                    # Give the reader thread a moment to enter active state
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        st = runner.deepseek_status("task-cancel-1")
                        if st.get("is_active") and st.get("session_id") == "session-hang":
                            break
                        time.sleep(0.02)

                    cancel_res = runner.deepseek_cancel("task-cancel-1")
                    self.assertTrue(cancel_res["cancelled"])
                    t.join(timeout=3.0)
                    self.assertEqual(len(dispatch_result_holder), 1)
                    self.assertEqual(dispatch_result_holder[0]["status"], "cancelled")
            finally:
                if old_env is None:
                    os.environ.pop("DEEPSEEK_CASTOR_STATE_DIR", None)
                else:
                    os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = old_env

    def test_timeout_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("DEEPSEEK_CASTOR_STATE_DIR")
            os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = tmpdir
            try:
                hanging = _FakePopen(stdout_lines=[], block_until_terminated=True)
                with (
                    mock.patch.object(runner.subprocess, "Popen", return_value=hanging),
                    mock.patch.object(
                        runner,
                        "collect_remote_git_info",
                        return_value={"is_git_repo": False, "status_short": "", "diff_stat": ""},
                    ),
                ):
                    res = runner.deepseek_dispatch(
                        host="dual4_internet",
                        workdir="/tmp/proj",
                        spec="Hang forever",
                        task_id="task-timeout-1",
                        timeout_seconds=1,
                    )
                    self.assertEqual(res["status"], "timeout")
                    self.assertIn("Timed out", res["error"])

                failed = _FakePopen(
                    stdout_lines=[],
                    stderr_lines=["ssh: Could not resolve hostname badhost\n"],
                    returncode=255,
                )
                with mock.patch.object(runner.subprocess, "Popen", return_value=failed):
                    res_fail = runner.deepseek_dispatch(
                        host="badhost",
                        workdir="/tmp/proj",
                        spec="Fail early",
                        task_id="task-fail-1",
                    )
                    self.assertEqual(res_fail["status"], "failed")
                    self.assertIn("255", res_fail["error"])
            finally:
                if old_env is None:
                    os.environ.pop("DEEPSEEK_CASTOR_STATE_DIR", None)
                else:
                    os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = old_env

    def test_deepseek_hosts_probe_and_mcp_tools_call(self) -> None:
        fake_hosts = [
            {"alias": "dual1_internet", "hostname": "172.30.0.40", "user": "zqy", "preferred": True},
            {"alias": "octo6000_internet", "hostname": "172.30.0.20", "user": "zqy", "preferred": True},
        ]
        with (
            mock.patch.object(runner, "parse_ssh_config", return_value=[dict(h) for h in fake_hosts]),
            mock.patch.object(
                runner,
                "probe_host",
                side_effect=lambda alias: {
                    "host": alias,
                    "reachable": True,
                    "dsh_available": True,
                    "dsh_path": "/home/zqy/.local/bin/dsh",
                    "has_deepseek_api_key": True,
                    "gpus": ["0, RTX 6000, 49140 MiB, 48000 MiB, 0 %"],
                    "error": None,
                },
            ),
        ):
            res = runner.deepseek_hosts(probe=True)
            self.assertEqual(res["count"], 2)
            self.assertTrue(all(h["probe"]["dsh_available"] for h in res["hosts"]))

        # Verify tools/call over StdioMcpServer
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("DEEPSEEK_CASTOR_STATE_DIR")
            os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = tmpdir
            try:
                reqs = [
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 10,
                            "method": "tools/call",
                            "params": {"name": "deepseek_status", "arguments": {}},
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 11,
                            "method": "tools/call",
                            "params": {"name": "nonexistent_tool", "arguments": {}},
                        }
                    ),
                ]
                stdin = io.StringIO("\n".join(reqs) + "\n")
                stdout = io.StringIO()
                srv = StdioMcpServer(stdin=stdin, stdout=stdout)
                srv.serve_forever()
                resps = {
                    r["id"]: r
                    for r in (json.loads(line) for line in stdout.getvalue().splitlines() if line.strip())
                }
                self.assertFalse(resps[10]["result"]["isError"])
                status_payload = json.loads(resps[10]["result"]["content"][0]["text"])
                self.assertEqual(status_payload["count"], 0)
                self.assertTrue(resps[11]["result"]["isError"])
            finally:
                if old_env is None:
                    os.environ.pop("DEEPSEEK_CASTOR_STATE_DIR", None)
                else:
                    os.environ["DEEPSEEK_CASTOR_STATE_DIR"] = old_env


if __name__ == "__main__":
    unittest.main()
