# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Framework-independent OpenTelemetry instrumentation for post-training."""

from typing import TYPE_CHECKING, Any

from .api import RLTracer
from .config import TraceConfig, get_runtime_envs, initialize_run
from .decorators import traced
from .tracing import (
    Stage,
    current_headers,
    current_stage,
    flush,
    iteration_attributes,
    iteration_context,
    process_attributes,
    process_group,
    process_role,
    set_process_attribute,
    set_process_role,
    stage,
)


if TYPE_CHECKING:
    from .live_snapshot import LiveSnapshotProcessor as LiveSnapshotProcessor


def __getattr__(name: str) -> Any:
    if name == "LiveSnapshotProcessor":
        from .live_snapshot import LiveSnapshotProcessor

        return LiveSnapshotProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "RLTracer",
    "TraceConfig",
    "initialize_run",
    "get_runtime_envs",
    "Stage",
    "current_stage",
    "current_headers",
    "flush",
    "iteration_attributes",
    "iteration_context",
    "process_attributes",
    "process_group",
    "process_role",
    "set_process_attribute",
    "set_process_role",
    "stage",
    "traced",
]
