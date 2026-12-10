# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Process-local RL spans, explicit W3C propagation, and file/OTLP export.

Providers are private and IDs are independent of training seeds. File and OTLP
exports are batched. No global OTel state is set.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import secrets
import socket
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any, Iterator, cast

from ._diagnostics import best_effort, report_error
from .config import TraceConfig
from .semconv import VERSION


# Distinguish an omitted parent from an explicitly requested root span.
_DEFAULT_PARENT = cast("Stage", object())

_TRACER_LOCK = threading.Lock()
_TRACER_PID: int | None = None
_TRACER_PROVIDER: Any = None
_TRACER: Any = None
_TRACER_INITIALIZATION_FAILED = False
_logger = logging.getLogger(__name__)
_ITERATION: ContextVar[int | None] = ContextVar("rl_iteration", default=None)
_CURRENT: ContextVar[Stage | None] = ContextVar("rl_stage", default=None)
_PROCESS_ROLE: tuple[int, str, str | None] | None = None
_PROCESS_ATTRIBUTES: tuple[int, dict[str, Any]] | None = None
_PROCESS_ATTRIBUTES_LOCK = threading.Lock()


def set_process_attribute(key: str, value: Any) -> None:
    """Set a default attribute for future SDK spans in this process.

    Explicit span attributes and parameters override defaults. None removes a
    default. Existing spans and provider Resource attributes are unchanged.
    Does not initialize a provider; children must register their own defaults.
    """
    global _PROCESS_ATTRIBUTES
    pid = os.getpid()
    with _PROCESS_ATTRIBUTES_LOCK:
        current = _PROCESS_ATTRIBUTES
        attributes = dict(current[1]) if current is not None and current[0] == pid else {}
        if value is None:
            attributes.pop(key, None)
        else:
            attributes[key] = value
        _PROCESS_ATTRIBUTES = (pid, attributes)


def set_process_role(role: str, group: str | None = None) -> None:
    """Register defaults for spans created in this process; omit group to clear it."""
    global _PROCESS_ROLE
    _PROCESS_ROLE = (os.getpid(), role, group)


def process_role() -> str:
    if _PROCESS_ROLE is not None and _PROCESS_ROLE[0] == os.getpid():
        return _PROCESS_ROLE[1]
    return "framework"


def process_group() -> str | None:
    if _PROCESS_ROLE is not None and _PROCESS_ROLE[0] == os.getpid():
        return _PROCESS_ROLE[2]
    return None


def process_attributes() -> dict[str, Any]:
    """Return a snapshot of all span defaults registered in this process.

    Does not initialize a provider or include attributes inherited from a
    parent process.
    """
    attributes = {"rl.process.role": process_role()}
    group = process_group()
    if group is not None:
        attributes["rl.process.group"] = group
    current = _PROCESS_ATTRIBUTES
    if current is not None and current[0] == os.getpid():
        attributes.update(current[1])
    return attributes


def iteration_attributes(step: int | None = None) -> dict[str, Any]:
    step = _ITERATION.get() if step is None else step
    return {} if step is None else {"rl.step.id": step}


@contextmanager
def iteration_context(step: int | None) -> Iterator[None]:
    token = _ITERATION.set(step)
    try:
        yield
    finally:
        _ITERATION.reset(token)


def _build_trace_provider(config: TraceConfig) -> Any:
    """Build a private provider; release acquired resources if construction fails."""
    pid = os.getpid()
    provider = None
    try:
        from opentelemetry.sdk.resources import OTELResourceDetector, Resource
        from opentelemetry.sdk.trace import SpanLimits, TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.id_generator import IdGenerator
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        class TrainingIndependentIds(IdGenerator):
            # Megatron intentionally seeds Python's default PRNG alike on multiple ranks.
            @staticmethod
            def nonzero(bits: int) -> int:
                while True:
                    value = secrets.randbits(bits)
                    if value:
                        return value

            def generate_span_id(self) -> int:
                return self.nonzero(64)

            def generate_trace_id(self) -> int:
                return self.nonzero(128)

            def is_trace_id_random(self) -> bool:
                return True

        host = socket.gethostname()
        instance = f"{host}-{pid}-{uuid.uuid4().hex}"
        resource = Resource.create(
            {
                "rl.run.id": config.run_id,
                "rl.job.id": os.environ.get("RL_LENS_JOB_ID", ""),
                "service.name": OTELResourceDetector().detect().attributes.get("service.name", "rl-training"),
                "service.instance.id": instance,
                "host.name": host,
                "process.pid": pid,
            }
        )
        provider = TracerProvider(
            resource=resource,
            id_generator=TrainingIndependentIds(),
            sampler=ALWAYS_ON,
            # Structured JSON and many real dependencies must not be truncated.
            span_limits=SpanLimits(
                max_attributes=128,
                max_span_attributes=128,
                max_attribute_length=SpanLimits.UNSET,
                max_span_attribute_length=SpanLimits.UNSET,
                max_links=100000,
            ),
        )

        if config.exporter in ("file", "both"):
            from opentelemetry.exporter.otlp.json.file import FileSpanExporter

            # Never let a supplied run ID escape the output directory.
            if Path(config.run_id).name != config.run_id or config.run_id in (".", ".."):
                raise ValueError("RL_LENS_RUN_ID must be a single directory name for file export")
            file_dir = os.environ.get("OTEL_EXPORTER_FILE_DIR")
            directory = Path(file_dir).expanduser() if file_dir else Path(tempfile.gettempdir()) / "rl-lens-traces"
            path = directory / config.run_id / f"{instance}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            file_exporter = FileSpanExporter(path=path)
            try:
                provider.add_span_processor(BatchSpanProcessor(file_exporter))
            except Exception:
                file_exporter.shutdown()
                raise
        if config.exporter in ("otlp", "both"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            # The HTTP/protobuf exporter reads standard OTEL_EXPORTER_OTLP_*
            # environment variables for endpoint, headers, timeout and TLS.
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            if config.live_span_names:
                live_resource = None
                try:
                    from .live_snapshot import LiveSnapshotProcessor

                    live_resource = OTLPSpanExporter()
                    live_resource = LiveSnapshotProcessor(live_resource, span_names=config.live_span_names)
                    provider.add_span_processor(live_resource)
                except Exception as error:
                    if live_resource is not None:
                        best_effort(live_resource.shutdown)()
                    report_error("live snapshots unavailable", error)
        return provider
    except Exception:
        if provider is not None:
            try:
                provider.shutdown()
            except Exception:
                pass
        raise


def _get_tracer() -> Any:
    """Initialize one private provider per process from the new SDK environment.

    Enabled calls initialize once; subsequent calls only check switches and PID.
    Missing configuration or initialization failure is logged once per process.
    """
    global _TRACER_PID, _TRACER_PROVIDER, _TRACER, _TRACER_INITIALIZATION_FAILED
    if not TraceConfig.is_enabled():
        return None
    pid = os.getpid()
    if _TRACER_PID == pid:
        if _TRACER is not None:
            return _TRACER
        if _TRACER_INITIALIZATION_FAILED:
            return None
    with _TRACER_LOCK:
        if _TRACER_PID != pid:
            _TRACER = None
            _TRACER_PROVIDER = None
            _TRACER_INITIALIZATION_FAILED = False
            _TRACER_PID = pid
        if _TRACER_INITIALIZATION_FAILED:
            return None
        try:
            if _TRACER is None:
                config = TraceConfig.from_env()
                if not config.enabled:
                    return None
                _TRACER_PROVIDER = _build_trace_provider(config)
                _TRACER = _TRACER_PROVIDER.get_tracer("rl_lens", VERSION)
            return _TRACER
        except Exception as error:
            _TRACER_INITIALIZATION_FAILED = True
            _TRACER = None
            if _TRACER_PROVIDER is not None:
                try:
                    _TRACER_PROVIDER.shutdown()
                except Exception:
                    pass
                _TRACER_PROVIDER = None
            try:
                _logger.error("Trace initialization failed in process %s: %s", pid, error)
            except Exception:
                pass
            return None


class Stage:
    """A live RL operation with inline JSON and explicit member children."""

    def __init__(
        self,
        name: str,
        *,
        step: int | None = None,
        level: int | None = None,
        attributes: dict[str, Any] | None = None,
        links: list[dict[str, Any]] | None = None,
        start_time: int | None = None,
        active: bool = True,
        end_on_exit: bool = True,
        collapse_same_name: bool = False,
        inherit_step: bool = True,
        parent: Stage | None = _DEFAULT_PARENT,
        parent_headers: dict[str, str] | None = None,
        role: str | None = None,
        group: str | None = None,
        span_name: str | None = None,
    ) -> None:
        self.name = name
        self.start_time = start_time if start_time is not None else time.time_ns()
        self.span: Any = None
        self._links: set[tuple[int, int]] = set()
        self._ended = False
        self._end_on_exit = end_on_exit
        self._operation_end_time: int | None = None
        self._collapsed = False
        self._entered = False
        self._entry_depth = 0
        self._context_token: Token[Stage | None] | None = None
        if not active:
            return
        try:
            tracer = _get_tracer()
            if tracer is None:
                return
            if parent is _DEFAULT_PARENT:
                parent = None if parent_headers else current_stage()
            if collapse_same_name and not parent_headers and parent is not None and parent.name == name:
                self._collapsed = True
                return
            from opentelemetry.context import Context
            from opentelemetry.trace import set_span_in_context

            attrs = {
                "rl.run.id": tracer.resource.attributes["rl.run.id"],
                "rl.timing.clock": "host_wall",
                "rl.timing.scope": "operation",
                **(iteration_attributes(step) if inherit_step else {}),
                "rl.process.role": process_role(),
                "rl.process.group": process_group(),
            }
            process_attributes = _PROCESS_ATTRIBUTES
            if process_attributes is not None and process_attributes[0] == os.getpid():
                attrs.update(process_attributes[1])
            attrs.update(attributes or {})
            if role is not None:
                attrs["rl.process.role"] = role
            if group is not None:
                attrs["rl.process.group"] = group
            if level is not None:
                attrs["rl.level"] = level
            elif attrs.get("rl.level") is None:
                attrs["rl.level"] = 2
            if start_time is None:
                self.start_time = time.time_ns()
            context = set_span_in_context(parent.span, Context()) if parent and parent.span else Context()
            if parent_headers:
                from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

                context = TraceContextTextMapPropagator().extract(parent_headers, context=Context())
            self.span = tracer.start_span(
                span_name or name,
                context=context,
                attributes={k: v for k, v in attrs.items() if v is not None},
                start_time=self.start_time,
            )
            for link in links or []:
                self.add_link(link)
        except Exception as error:
            report_error(f"span unavailable: {name}", error)

    def __enter__(self) -> Stage:
        if self._collapsed:
            return self
        if self._entered and self._entry_depth == 0:
            return self
        self._entry_depth += 1
        if not self._entered:
            self._entered = True
            try:
                self._context_token = _CURRENT.set(self)
            except Exception as error:
                report_error("stage context unavailable", error)
        return self

    def __exit__(self, exc_type: Any, error: BaseException | None, traceback: Any) -> None:
        if self._entry_depth == 0:
            return
        self._entry_depth -= 1
        if self._entry_depth:
            return
        token = self._context_token
        self._context_token = None
        try:
            if self._end_on_exit:
                self.end(error)
            elif error is not None:
                self.mark_error(error)
        finally:
            if token is not None:
                _CURRENT.reset(token)

    @contextmanager
    def as_otel_parent(self) -> Iterator[None]:
        """Make this stage the current parent for native OpenTelemetry spans.

        Restore the previous context on exit. The stage owns its end time and
        error status. A stage without a span preserves the current parent.
        """
        if self.span is None:
            yield
            return

        from opentelemetry.trace import use_span

        with use_span(self.span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
            yield

    @best_effort
    def set(self, key: str, value: Any) -> None:
        if self.span is not None and value is not None and not self._ended:
            self.span.set_attribute(key, value)

    def data(self, key: str, value: Any) -> None:
        """Store full structured content directly in the exported span."""
        if self.span is None or self._ended:
            return
        try:
            self.set(key, json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        except Exception as error:
            report_error(f"structured data write failed: {key}", error)

    @best_effort
    def headers(self) -> dict[str, str]:
        if self.span is None:
            return {}
        from opentelemetry.context import Context
        from opentelemetry.trace import set_span_in_context
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        carrier = {}
        TraceContextTextMapPropagator().inject(carrier, context=set_span_in_context(self.span, Context()))
        return carrier

    def child_attributes(self) -> dict[str, Any]:
        if self.span is None:
            return {}
        return {
            key: value
            for key, value in self.span.attributes.items()
            if key
            in (
                "rl.run.id",
                "rl.batch.id",
                "rl.step.id",
                "rl.purpose",
                "rl.model.name",
                "rl.backend.name",
                "rl.model.version",
                "rl.rollout.mode",
                "rl.reward.name",
                "rl.reward.type",
                "rl.filter.name",
                "rl.advantage.estimator",
                "rl.algorithm.name",
                "rl.transfer.target",
                "rl.transfer.target.step_id",
            )
        }

    @best_effort
    def result_detail(
        self, key: str, row: dict[str, Any], *, name: str | None = None, links: list[dict] | None = None
    ) -> Stage | None:
        """Legacy explicit result-span helper, retained for API compatibility.

        Built-in 0.11 instrumentation stores member rows with data() instead.
        """
        if self.span is None or self._ended:
            return None
        timestamp = time.time_ns()
        attrs = {**self.child_attributes(), "rl.sample.timing": "result"}
        for source, target in (
            ("export_id", "rl.export.id"),
            ("sample_index", "rl.sample.index"),
            ("sample_id", "rl.sample.id"),
            ("update_id", "rl.update.id"),
        ):
            if source in row:
                attrs[target] = str(row[source])
        child = Stage(
            name or self.name + ".sample",
            parent=self,
            attributes=attrs,
            inherit_step=False,
            start_time=timestamp,
            links=links,
        )
        value = {"uses": [row]} if key == "rl.train.results" else [row]
        child.data(key, value)
        error = RuntimeError(row.get("reason", "member operation failed")) if row.get("status") == "error" else None
        child.end(error, end_time=timestamp)
        return child

    @best_effort
    def context(self) -> dict[str, Any] | None:
        if self.span is None:
            return None
        context = self.span.get_span_context()
        return {
            "trace_id": f"{context.trace_id:032x}",
            "span_id": f"{context.span_id:016x}",
            "trace_flags": int(context.trace_flags),
        }

    def add_link(self, carrier: dict[str, Any] | None) -> None:
        if self.span is None or self._ended or not carrier:
            return
        from opentelemetry.trace import SpanContext, TraceFlags

        try:
            trace_id, span_id, flags = _parse_context(carrier)
            identity = (trace_id, span_id)
            if identity not in self._links:
                self.span.add_link(SpanContext(*identity, is_remote=True, trace_flags=TraceFlags(flags)))
                self._links.add(identity)
        except (ValueError, TypeError, AttributeError) as error:
            report_error("ignored invalid source context", error)

    def freeze_end(self, end_time: int | None = None) -> int:
        """Latch the operation boundary before observation-only result work."""
        if self._operation_end_time is None:
            self._operation_end_time = time.time_ns() if end_time is None else end_time
        return self._operation_end_time

    @best_effort
    def mark_error(self, error: BaseException) -> None:
        if self.span is not None and not self._ended:
            from opentelemetry.trace import Status, StatusCode

            self.span.set_status(Status(StatusCode.ERROR, f"{type(error).__name__}: {str(error)[:512]}"))

    @best_effort
    def end(self, error: BaseException | None = None, *, end_time: int | None = None) -> None:
        if self.span is None or self._ended:
            return
        if error is not None:
            self.mark_error(error)
        self._ended = True
        self.span.end(end_time=end_time if end_time is not None else self._operation_end_time)


def stage(name: str, **kwargs: Any) -> Stage:
    return Stage(name, **kwargs)


def current_stage() -> Stage | None:
    return _CURRENT.get()


def current_headers() -> dict[str, str]:
    """Return W3C headers for the current Stage, or an empty carrier."""
    span = current_stage()
    return span.headers() if span is not None else {}


@best_effort
def flush() -> None:
    with _TRACER_LOCK:
        provider = _TRACER_PROVIDER if _TRACER_PID == os.getpid() else None
    if provider is not None:
        provider.force_flush(timeout_millis=1000)


def _parse_context(carrier: dict[str, Any]) -> tuple[int, int, int]:
    if type(carrier) is not dict or carrier.keys() != {"trace_id", "span_id", "trace_flags"}:
        raise ValueError("expected trace_id, span_id and trace_flags")
    values = []
    for key, width in (("trace_id", 32), ("span_id", 16)):
        value = carrier[key]
        if type(value) is not str or len(value) != width or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("expected fixed-width lowercase hex identity")
        parsed = int(value, 16)
        if not parsed:
            raise ValueError("zero identity")
        values.append(parsed)
    flags = carrier["trace_flags"]
    if type(flags) is not int or not 0 <= flags < 256:
        raise ValueError("invalid trace_flags")
    return values[0], values[1], flags


atexit.register(flush)
