"""NDJSON stream parser for `dsh headless --json` events."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

USAGE_KEYS = (
    "inputTokens",
    "outputTokens",
    "cacheReadTokens",
    "cacheWriteTokens",
    "totalTokens",
)


@dataclass
class NdjsonAccumulator:
    """Accumulates structured telemetry and output from dsh NDJSON events."""

    session_id: str | None = None
    remote_cwd: str | None = None
    current_turn: int | None = None
    current_step: int | None = None
    steps_completed: int = 0
    usage: dict[str, int] = field(
        default_factory=lambda: {key: 0 for key in USAGE_KEYS}
    )
    text_chunks: list[str] = field(default_factory=list)
    thinking_count: int = 0
    final_text: str | None = None
    final_reason: dict[str, Any] | None = None
    turn_error: dict[str, Any] | None = None
    events_count: int = 0
    noise_lines_ignored: int = 0

    def feed_line(self, raw_line: str) -> dict[str, Any] | None:
        """Parse a single stdout line; ignore non-JSON noise safely."""
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            if line:
                self.noise_lines_ignored += 1
            return None

        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            self.noise_lines_ignored += 1
            return None

        if not isinstance(event, dict):
            self.noise_lines_ignored += 1
            return None

        self.events_count += 1
        ev_type = event.get("type")

        if ev_type == "session":
            sid = event.get("sessionId")
            if isinstance(sid, str) and sid:
                self.session_id = sid
            cwd = event.get("cwd")
            if isinstance(cwd, str) and cwd:
                self.remote_cwd = cwd

        elif ev_type == "status":
            phase = event.get("phase")
            if isinstance(event.get("turn"), int):
                self.current_turn = event["turn"]
            if isinstance(event.get("step"), int):
                self.current_step = event["step"]

            if phase == "step_end":
                self.steps_completed += 1
                step_usage = event.get("usage")
                if isinstance(step_usage, dict):
                    for key in USAGE_KEYS:
                        val = step_usage.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            self.usage[key] += int(val)

            elif phase == "turn_end":
                reason = event.get("reason")
                if isinstance(reason, dict) and reason.get("kind") == "error":
                    err = reason.get("error")
                    self.turn_error = (
                        err
                        if isinstance(err, dict)
                        else {"message": "Turn ended with error"}
                    )

        elif ev_type == "thinking":
            self.thinking_count += 1

        elif ev_type == "text":
            txt = event.get("text")
            if isinstance(txt, str):
                self.text_chunks.append(txt)

        elif ev_type == "final":
            sid = event.get("sessionId")
            if isinstance(sid, str) and sid:
                self.session_id = sid
            reason = event.get("reason")
            if isinstance(reason, dict):
                self.final_reason = reason
            txt = event.get("text")
            if isinstance(txt, str):
                self.final_text = txt
            final_usage = event.get("usage")
            if isinstance(final_usage, dict) and self.steps_completed == 0:
                for key in USAGE_KEYS:
                    val = final_usage.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        self.usage[key] = int(val)

        return event

    def resolved_final_text(self) -> str:
        """Return final text from `final` event or fallback to concatenated `text` chunks."""
        if self.final_text is not None:
            return self.final_text
        return "".join(self.text_chunks)

    def error_summary(self) -> str | None:
        """Return formatted error message if turn_end or final reported an error."""
        err_obj: dict[str, Any] | None = None
        if isinstance(self.final_reason, dict) and self.final_reason.get("kind") == "error":
            raw_err = self.final_reason.get("error")
            err_obj = raw_err if isinstance(raw_err, dict) else {"message": str(self.final_reason)}
        elif self.turn_error is not None:
            err_obj = self.turn_error

        if err_obj is None:
            return None

        msg = str(err_obj.get("message") or "Unknown dsh error")
        code = err_obj.get("code")
        return f"[{code}] {msg}" if code else msg
