# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serializable configuration; no framework objects or SDK providers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import quote

from ._diagnostics import best_effort


_ENV_NAMES = (
    "RL_LENS_RUN_ID",
    "RL_LENS_ENABLED",
    "RL_LENS_EXPORTER",
    "RL_LENS_JOB_ID",
    "RL_LENS_LIVE_SPANS",
)


DEFAULT_LIVE_SPAN_NAMES = frozenset(
    {"rl.rollout.step", "rl.rollout.generate", "rl.rollout.sample", "rl.actor.step", "rl.actor.train_step"}
)


@dataclass(frozen=True)
class TraceConfig:
    run_id: str
    enabled: bool = False
    exporter: str = "otlp"
    live_span_names: frozenset[str] = DEFAULT_LIVE_SPAN_NAMES

    @staticmethod
    def is_enabled() -> bool:
        """Read enable switches without parsing run or exporter configuration."""
        return (
            os.environ.get("RL_LENS_ENABLED", "false").strip().lower() in ("true", "1")
            and os.environ.get("OTEL_SDK_DISABLED", "false").strip().lower() != "true"
        )

    @classmethod
    def from_env(cls) -> TraceConfig:
        """Parse configuration; default to disabled tracing and OTLP export.

        A run ID is still required. Invalid values raise ValueError; callers own
        logging and deciding whether to disable tracing on failure.
        """
        return _parse_config(
            os.environ.get("RL_LENS_RUN_ID"),
            os.environ.get("RL_LENS_ENABLED", "false"),
            os.environ.get("RL_LENS_EXPORTER", "otlp"),
            os.environ.get("RL_LENS_LIVE_SPANS"),
        )


def _parse_config(run_id: str | None, enabled: str, exporter: str, live_spans: str | None = None) -> TraceConfig:
    if run_id is None:
        raise ValueError("SDK configuration was not propagated; missing RL_LENS_RUN_ID")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("RL_LENS_RUN_ID must be a nonempty string")
    enabled = enabled.strip().lower()
    if enabled not in ("true", "false", "1", "0"):
        raise ValueError("RL_LENS_ENABLED must be true, false, 1 or 0")
    exporter = exporter.strip()
    if exporter not in ("file", "otlp", "both"):
        raise ValueError("RL_LENS_EXPORTER must be file, otlp or both")
    live_span_names = (
        DEFAULT_LIVE_SPAN_NAMES
        if live_spans is None
        else frozenset(name for entry in live_spans.split(",") if (name := entry.strip()))
    )
    return TraceConfig(
        run_id=run_id, enabled=enabled in ("true", "1"), exporter=exporter, live_span_names=live_span_names
    )


@best_effort
def initialize_run(run_id: str) -> None:
    """Validate and write run configuration; leave provider creation lazy.

    Invalid configuration is reported and ignored.
    The application supplies the run ID once in its entrypoint and forwards
    get_runtime_envs() to workers. Derive RL_LENS_JOB_ID from RL_LENS_JOB_ENV
    once per run initialization. No environment is changed if validation fails.
    """
    config = _parse_config(
        run_id,
        os.environ.get("RL_LENS_ENABLED", "false"),
        os.environ.get("RL_LENS_EXPORTER", "otlp"),
    )
    os.environ.update(
        RL_LENS_RUN_ID=config.run_id,
        RL_LENS_ENABLED="true" if config.enabled else "false",
        RL_LENS_EXPORTER=config.exporter,
        RL_LENS_JOB_ID=_job_id() or "",
    )


def _job_id() -> str | None:
    names = tuple(
        dict.fromkeys(name.strip() for name in os.environ.get("RL_LENS_JOB_ENV", "").split(",") if name.strip())
    )
    values = [os.environ.get(name, "") for name in names]
    if not any(values):
        return None
    return f"{','.join(names)}:{','.join(quote(value, safe='') for value in values)}"


def get_runtime_envs() -> dict[str, str]:
    """Snapshot SDK and standard OTel configuration for worker propagation.

    Includes Resource, exporter, sampling and processor settings. Does not fill
    defaults or mutate the environment; call initialize_run in the entrypoint.
    """
    return {name: value for name, value in os.environ.items() if name in _ENV_NAMES or name.startswith("OTEL_")}
