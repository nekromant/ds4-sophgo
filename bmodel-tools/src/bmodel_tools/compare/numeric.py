"""Optional numeric smoke check through an existing device/simulator runner.

M1 deliberately does not implement a bmodel execution/session loop.  If no
existing runner is configured (or no device/simulator is visible), the result is
``skipped`` with the exact missing prerequisite; numeric parity is never
claimed.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_STATUSES = ("pass", "fail", "skipped", "error")
DEFAULT_PROMPT = "Hello, my name is"

BACKEND_NONE = "none"
BACKEND_AUTO = "auto"
BACKEND_BMRT = "bmrt"
BACKEND_SIM = "sim"
VALID_BACKENDS = (BACKEND_AUTO, BACKEND_BMRT, BACKEND_SIM, BACKEND_NONE)


@dataclass(frozen=True)
class NumericResult:
    status: str
    backend: str
    reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    prompt: str | None = None
    token_ids: list[int] | None = None
    command: list[str] | None = None
    raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": self.backend,
            "reason": self.reason,
            "metrics": dict(self.metrics),
            "prompt": self.prompt,
            "token_ids": self.token_ids,
            "command": self.command,
        }


def _visible_bmrt_devices() -> list[str]:
    devices: list[str] = []
    for index in range(8):
        candidate = Path(f"/dev/bm-sophon{index}")
        if candidate.exists():
            devices.append(str(candidate))
    return devices


def resolve_backend(
    requested: str,
    *,
    runner: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str | None]:
    environment = env if env is not None else os.environ
    backend = (requested or environment.get("BMODEL_TOOLS_NUMERIC_BACKEND") or "auto").lower()
    if backend not in VALID_BACKENDS:
        return BACKEND_NONE, f"unknown numeric backend {backend!r}; expected {VALID_BACKENDS}"

    if backend == BACKEND_NONE:
        return BACKEND_NONE, "numeric backend disabled by BMODEL_TOOLS_NUMERIC_BACKEND=none"
    if runner is None:
        return backend, (
            "no existing upstream simulator/model_runner.py path is available; "
            "set BMODEL_TOOLS_NUMERIC_COMMAND to a runner command that accepts "
            "{target}, {reference}, and {prompt}"
        )
    if backend == BACKEND_AUTO:
        devices = _visible_bmrt_devices()
        return (BACKEND_BMRT if devices else BACKEND_SIM), None
    if backend == BACKEND_BMRT and not _visible_bmrt_devices():
        return backend, "no /dev/bm-sophon* device is visible for the bmrt smoke check"
    return backend, None


def _runner_command(
    template: str, *, target: Path, reference: Path, prompt: str
) -> list[str]:
    try:
        parts = shlex.split(template)
    except ValueError as exc:
        raise ValueError(f"cannot parse numeric runner command: {exc}") from exc
    return [
        part.format(target=str(target), reference=str(reference), prompt=prompt)
        for part in parts
    ]


def _parse_runner_report(stdout: str) -> dict[str, Any] | None:
    candidates: list[str] = []
    text = stdout.strip()
    if not text:
        return None
    candidates.append(text)
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates.append(stripped)
            break
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def run_numeric_smoke(
    target: Path | str,
    reference: Path | str | None,
    *,
    backend: str = "auto",
    runner: str | None = None,
    env: Mapping[str, str] | None = None,
    prompt: str = DEFAULT_PROMPT,
    run: Any | None = None,
    timeout: int = 600,
) -> NumericResult:
    """Run an existing runner when configured; otherwise record ``skipped``."""

    environment = env if env is not None else os.environ
    template = runner or environment.get("BMODEL_TOOLS_NUMERIC_COMMAND")
    resolved_backend, missing = resolve_backend(backend, runner=template, env=environment)
    if missing is not None:
        return NumericResult(
            status="skipped" if resolved_backend != BACKEND_NONE else "skipped",
            backend=resolved_backend,
            reason=missing,
            prompt=prompt,
        )
    if reference is None:
        return NumericResult(
            status="skipped",
            backend=resolved_backend,
            reason="no reference bmodel is available for the numeric smoke check",
            prompt=prompt,
        )

    command = _runner_command(
        template, target=Path(target), reference=Path(reference), prompt=prompt
    )
    runner_fn = run or subprocess.run
    try:
        completed = runner_fn(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return NumericResult(
            status="error",
            backend=resolved_backend,
            reason=f"numeric runner failed to start: {exc}",
            prompt=prompt,
            command=command,
        )

    stdout = getattr(completed, "stdout", "") or ""
    stderr = getattr(completed, "stderr", "") or ""
    report = _parse_runner_report(stdout)
    if report is None:
        return NumericResult(
            status="error",
            backend=resolved_backend,
            reason=(
                "existing numeric runner produced no machine-readable status; "
                "M1 does not invent thresholds or parse free-form logs"
            ),
            metrics={
                "returncode": int(getattr(completed, "returncode", 1)),
                "stderr_tail": "\n".join(stderr.splitlines()[-20:]),
            },
            prompt=prompt,
            command=command,
            raw=stdout,
        )

    status = str(report.get("status", "error")).lower()
    if status not in VALID_STATUSES:
        status = "error"
    metrics = report.get("metrics")
    token_ids = report.get("token_ids")
    return NumericResult(
        status=status,
        backend=resolved_backend,
        reason=report.get("reason"),
        metrics=metrics if isinstance(metrics, dict) else {},
        prompt=str(report.get("prompt", prompt)),
        token_ids=[int(value) for value in token_ids] if isinstance(token_ids, list) else None,
        command=command,
        raw=stdout,
    )


__all__ = [
    "BACKEND_AUTO",
    "BACKEND_BMRT",
    "BACKEND_NONE",
    "BACKEND_SIM",
    "DEFAULT_PROMPT",
    "NumericResult",
    "VALID_BACKENDS",
    "VALID_STATUSES",
    "resolve_backend",
    "run_numeric_smoke",
]
