"""SSH command construction, ~/.ssh/config parsing, and remote host helpers."""

from __future__ import annotations

import glob
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

PREFERRED_HOSTS: tuple[str, ...] = (
    "dual1_internet",
    "dual4_internet",
    "octo6000_internet",
)

REMOTE_ENV_PREAMBLE = (
    'source ~/.bashrc </dev/null >/dev/null 2>&1 || true; '
    'export PATH="$HOME/.local/bin:$PATH"; '
)

_PROBE_START = "__DSH_PROBE_START__"
_PROBE_END = "__DSH_PROBE_END__"
_GPU_START = "__GPU_START__"
_GPU_END = "__GPU_END__"

_GIT_STATUS_MARKER = "__DSH_GIT_STATUS__"
_GIT_DIFF_MARKER = "__DSH_GIT_DIFF__"
_GIT_END_MARKER = "__DSH_GIT_END__"


def quote_remote_path(path: str) -> str:
    """Shell-quote a remote path while preserving leading `~` / `~/` expansion."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Remote path must be a non-empty string")
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:]
        if not rest:
            return '"$HOME"'
        return f'"$HOME"/{shlex.quote(rest)}'
    return shlex.quote(path)


def wrap_remote_bash(inner_cmd: str) -> str:
    """Wrap a remote command in bash -lc with ~/.bashrc and ~/.local/bin PATH."""
    return f"bash -lc {shlex.quote(REMOTE_ENV_PREAMBLE + inner_cmd)}"


def build_ssh_cmd(
    host: str,
    inner_cmd: str,
    *,
    disable_stdin: bool = False,
    connect_timeout: int = 15,
) -> list[str]:
    """Build an ssh argv list for executing `inner_cmd` on `host`."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a non-empty string")
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(connect_timeout)}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=600",
        "-o",
        "ControlPath=~/.ssh/cm-%C",
    ]
    if disable_stdin:
        cmd.append("-n")
    cmd.extend([host.strip(), wrap_remote_bash(inner_cmd)])
    return cmd


def build_dsh_command(
    workdir: str,
    *,
    permission_mode: str = "workspace-write",
    approval_policy: str = "never",
    profile: str = "headless",
    session_id: str | None = None,
    add_dirs: list[str] | None = None,
) -> str:
    """Build the remote `cd <workdir> && exec dsh ...` shell command."""
    dsh_tokens: list[str] = ["dsh"]
    if not profile or profile == "headless":
        dsh_tokens.append("headless")
    else:
        dsh_tokens.extend(["--profile", shlex.quote(profile)])

    dsh_tokens.append("--json")

    if session_id:
        dsh_tokens.extend(["--session-id", shlex.quote(session_id)])
    if approval_policy:
        dsh_tokens.extend(["--approval-policy", shlex.quote(approval_policy)])
    if permission_mode:
        dsh_tokens.extend(["--permission-mode", shlex.quote(permission_mode)])

    for extra_dir in add_dirs or []:
        if extra_dir and extra_dir.strip():
            dsh_tokens.extend(["--add-dir", quote_remote_path(extra_dir.strip())])

    return f"cd {quote_remote_path(workdir)} && exec {' '.join(dsh_tokens)}"


def _strip_ssh_comment(line: str) -> str:
    """Strip full-line or unquoted inline comments in SSH config."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return ""
    return stripped


def _parse_ssh_kv(line: str) -> tuple[str, str] | None:
    """Parse an SSH config directive `Key Value` or `Key=Value`."""
    # Split on first whitespace or '='
    idx_eq = line.find("=")
    idx_ws = -1
    for i, ch in enumerate(line):
        if ch.isspace():
            idx_ws = i
            break
    if idx_eq != -1 and (idx_ws == -1 or idx_eq < idx_ws):
        key = line[:idx_eq].strip()
        val = line[idx_eq + 1 :].strip()
    elif idx_ws != -1:
        key = line[:idx_ws].strip()
        val = line[idx_ws:].strip()
    else:
        return None
    if not key:
        return None
    if len(val) >= 2 and (
        (val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")
    ):
        val = val[1:-1]
    return key.lower(), val


def _is_wildcard_pattern(alias: str) -> bool:
    return any(ch in alias for ch in ("*", "?", "!"))


def parse_ssh_config(config_path: Path | None = None) -> list[dict[str, Any]]:
    """Parse ~/.ssh/config into structured host records, highlighting preferred hosts."""
    root_path = (config_path or (Path.home() / ".ssh" / "config")).expanduser()
    if not root_path.exists():
        return []

    visited: set[Path] = set()
    hosts_order: list[str] = []
    host_records: dict[str, dict[str, Any]] = {}
    wildcard_defaults: dict[str, str] = {}

    def _read_file(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited or not path.exists() or not path.is_file():
            return
        visited.add(resolved)
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return

        current_aliases: list[str] = []
        in_wildcard_star = False

        for raw in lines:
            clean = _strip_ssh_comment(raw)
            if not clean:
                continue
            parsed = _parse_ssh_kv(clean)
            if not parsed:
                continue
            key, val = parsed

            if key == "include":
                ssh_dir = root_path.parent
                for pattern in shlex.split(val):
                    pat_path = Path(pattern).expanduser()
                    if not pat_path.is_absolute():
                        pat_path = ssh_dir / pat_path
                    for matched in sorted(glob.glob(str(pat_path))):
                        _read_file(Path(matched))
                continue

            if key == "host":
                patterns = val.split()
                in_wildcard_star = "*" in patterns
                current_aliases = []
                for alias in patterns:
                    if _is_wildcard_pattern(alias):
                        continue
                    current_aliases.append(alias)
                    if alias not in host_records:
                        hosts_order.append(alias)
                        host_records[alias] = {
                            "alias": alias,
                            "preferred": alias in PREFERRED_HOSTS,
                        }
                continue

            if key == "match":
                current_aliases = []
                in_wildcard_star = False
                continue

            field_map = {
                "hostname": "hostname",
                "user": "user",
                "port": "port",
                "identityfile": "identity_file",
                "proxyjump": "proxy_jump",
            }
            target_field = field_map.get(key)
            if not target_field:
                continue

            if in_wildcard_star and target_field not in wildcard_defaults:
                wildcard_defaults[target_field] = val

            for alias in current_aliases:
                rec = host_records[alias]
                if target_field not in rec:
                    rec[target_field] = val

    _read_file(root_path)

    preferred_rank = {name: idx for idx, name in enumerate(PREFERRED_HOSTS)}
    results: list[dict[str, Any]] = []
    for idx, alias in enumerate(hosts_order):
        rec = dict(host_records[alias])
        for k, default_v in wildcard_defaults.items():
            if k not in rec and k != "hostname":
                rec[k] = default_v
        if "port" in rec:
            try:
                rec["port"] = int(rec["port"])
            except ValueError:
                pass
        rec["_sort_key"] = (
            0 if alias in preferred_rank else 1,
            preferred_rank.get(alias, idx),
        )
        results.append(rec)

    results.sort(key=lambda r: r["_sort_key"])
    for r in results:
        r.pop("_sort_key", None)
    return results


def run_remote_command(
    host: str,
    inner_cmd: str,
    *,
    timeout: int = 30,
    connect_timeout: int = 10,
) -> subprocess.CompletedProcess[str]:
    """Run a non-interactive command on `host` over SSH."""
    ssh_cmd = build_ssh_cmd(
        host,
        inner_cmd,
        disable_stdin=True,
        connect_timeout=connect_timeout,
    )
    return subprocess.run(
        ssh_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def parse_probe_output(host: str, stdout: str, stderr: str, returncode: int) -> dict[str, Any]:
    """Parse marked output from remote host readiness probe."""
    if returncode != 0 and _PROBE_START not in stdout:
        err = (stderr or stdout).strip() or f"ssh exited with code {returncode}"
        return {
            "host": host,
            "reachable": False,
            "dsh_available": False,
            "dsh_path": None,
            "has_deepseek_api_key": False,
            "gpus": [],
            "error": err,
        }

    lines = stdout.splitlines()
    in_probe = False
    in_gpu = False
    dsh_available = False
    dsh_path: str | None = None
    has_api_key = False
    gpus: list[str] = []

    for raw in lines:
        line = raw.strip()
        if line == _PROBE_START:
            in_probe = True
            continue
        if line == _PROBE_END:
            break
        if not in_probe:
            continue

        if line == _GPU_START:
            in_gpu = True
            continue
        if line == _GPU_END:
            in_gpu = False
            continue
        if in_gpu:
            if line and line != "NVIDIA_SMI_ERROR":
                gpus.append(line)
            continue

        if line.startswith("DSH_AVAILABLE="):
            dsh_available = line.split("=", 1)[1].strip() == "1"
        elif line.startswith("DSH_PATH="):
            val = line.split("=", 1)[1].strip()
            dsh_path = val or None
        elif line.startswith("HAS_API_KEY="):
            has_api_key = line.split("=", 1)[1].strip() == "1"

    return {
        "host": host,
        "reachable": True,
        "dsh_available": dsh_available,
        "dsh_path": dsh_path,
        "has_deepseek_api_key": has_api_key,
        "gpus": gpus,
        "error": None if in_probe else (stderr.strip() or "Probe markers missing"),
    }


def probe_host(host: str, timeout: int = 12) -> dict[str, Any]:
    """Check dsh availability, DEEPSEEK_API_KEY presence (boolean only), and GPUs on `host`."""
    probe_script = (
        f'echo "{_PROBE_START}"; '
        'DSH_PATH=$(command -v dsh 2>/dev/null || true); '
        'if [ -n "$DSH_PATH" ]; then echo "DSH_AVAILABLE=1"; else echo "DSH_AVAILABLE=0"; fi; '
        'echo "DSH_PATH=$DSH_PATH"; '
        'if [ -n "${DEEPSEEK_API_KEY:-}" ]; then echo "HAS_API_KEY=1"; else echo "HAS_API_KEY=0"; fi; '
        'if command -v nvidia-smi >/dev/null 2>&1; then '
        f'echo "{_GPU_START}"; '
        'nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv,noheader 2>/dev/null || echo "NVIDIA_SMI_ERROR"; '
        f'echo "{_GPU_END}"; '
        'fi; '
        f'echo "{_PROBE_END}"'
    )
    try:
        proc = run_remote_command(host, probe_script, timeout=timeout, connect_timeout=5)
        return parse_probe_output(host, proc.stdout, proc.stderr, proc.returncode)
    except subprocess.TimeoutExpired:
        return {
            "host": host,
            "reachable": False,
            "dsh_available": False,
            "dsh_path": None,
            "has_deepseek_api_key": False,
            "gpus": [],
            "error": f"Probe timed out after {timeout}s",
        }
    except OSError as exc:
        return {
            "host": host,
            "reachable": False,
            "dsh_available": False,
            "dsh_path": None,
            "has_deepseek_api_key": False,
            "gpus": [],
            "error": str(exc),
        }


def collect_remote_git_info(host: str, workdir: str, timeout: int = 20) -> dict[str, Any]:
    """Collect remote `git status --short` and `git diff --stat` in `workdir`."""
    q_dir = quote_remote_path(workdir)
    cmd = (
        f"cd {q_dir} && "
        "if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then "
        f'echo "{_GIT_STATUS_MARKER}"; '
        "git status --short; "
        f'echo "{_GIT_DIFF_MARKER}"; '
        "git diff --stat; "
        f'echo "{_GIT_END_MARKER}"; '
        "else "
        'echo "__DSH_NOT_GIT__"; '
        "fi"
    )
    try:
        proc = run_remote_command(host, cmd, timeout=timeout, connect_timeout=10)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"is_git_repo": False, "status_short": "", "diff_stat": "", "error": str(exc)}

    if "__DSH_NOT_GIT__" in proc.stdout:
        return {"is_git_repo": False, "status_short": "", "diff_stat": ""}

    if _GIT_STATUS_MARKER not in proc.stdout:
        return {
            "is_git_repo": False,
            "status_short": "",
            "diff_stat": "",
            "error": proc.stderr.strip() or f"git check exited with {proc.returncode}",
        }

    status_lines: list[str] = []
    diff_lines: list[str] = []
    section: str | None = None
    for line in proc.stdout.splitlines():
        if line == _GIT_STATUS_MARKER:
            section = "status"
            continue
        if line == _GIT_DIFF_MARKER:
            section = "diff"
            continue
        if line == _GIT_END_MARKER:
            section = None
            continue
        if section == "status":
            status_lines.append(line)
        elif section == "diff":
            diff_lines.append(line)

    return {
        "is_git_repo": True,
        "status_short": "\n".join(status_lines).rstrip(),
        "diff_stat": "\n".join(diff_lines).rstrip(),
    }
