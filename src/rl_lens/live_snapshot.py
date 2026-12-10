# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional OpenTelemetry processor for exporting start snapshots."""

from __future__ import annotations

from collections.abc import Iterable

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from ._diagnostics import best_effort


_SNAPSHOT_ATTRIBUTE = "rl.span.snapshot"
_START_ATTRIBUTES = (
    "rl.run.id",
    "rl.step.id",
    "rl.batch.id",
    "rl.level",
    "rl.process.role",
    "rl.process.group",
)


class LiveSnapshotProcessor(SpanProcessor):
    """Export a start snapshot for sampled spans with exact matching names.

    Register alongside a processor for completed spans. This processor owns its
    exporter and batches only snapshots. Supply a separate exporter instance for
    the completed-span processor.
    """

    def __init__(
        self,
        exporter: SpanExporter,
        *,
        span_names: Iterable[str],
        schedule_delay_millis: float = 200,
    ) -> None:
        self._span_names = frozenset(span_names)
        self._batch = BatchSpanProcessor(exporter, schedule_delay_millis=schedule_delay_millis)

    @best_effort
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if span.name not in self._span_names:
            return
        context = span.get_span_context()
        if not context.trace_flags.sampled:
            return
        source_attributes = span.attributes or {}
        attributes = {key: source_attributes[key] for key in _START_ATTRIBUTES if key in source_attributes}
        attributes[_SNAPSHOT_ATTRIBUTE] = "started"
        snapshot = ReadableSpan(
            name=span.name,
            context=context,
            parent=span.parent,
            resource=span.resource,
            attributes=attributes,
            kind=span.kind,
            start_time=span.start_time,
            end_time=span.start_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        self._batch.on_end(snapshot)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._batch.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self._batch.shutdown()
