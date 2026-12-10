# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The new process tracer is independent of the legacy instrumentation path."""

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import rl_lens.tracing as tracing
from rl_lens import RLTracer, Stage, flush, process_attributes, set_process_attribute, stage
from rl_lens.semconv import VERSION


tracer = RLTracer()


@pytest.fixture(autouse=True)
def process_environment(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("RL_LENS_", "OTEL_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tracing.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracing, "_PROCESS_ATTRIBUTES", None)
    monkeypatch.setattr(tracing, "_TRACER_PID", None)
    monkeypatch.setattr(tracing, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(tracing, "_TRACER", None)
    monkeypatch.setattr(tracing, "_TRACER_INITIALIZATION_FAILED", False)
    yield
    if tracing._TRACER_PROVIDER is not None:
        tracing._TRACER_PROVIDER.shutdown()


def resources(root):
    flush()
    return [
        resource
        for path in root.rglob("*.jsonl")
        for line in path.read_text().splitlines()
        for resource in json.loads(line)["resourceSpans"]
    ]


def records(root):
    return [span for resource in resources(root) for scope in resource["scopeSpans"] for span in scope["spans"]]


def attributes(record):
    return {item["key"]: next(iter(item["value"].values())) for item in record["attributes"]}


def configure(monkeypatch):
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_RUN_ID", "shared-run")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")


@pytest.mark.parametrize("custom_directory", [False, True])
def test_get_tracer_concurrent_initialization_and_resource_export(monkeypatch, tmp_path, custom_directory):
    configure(monkeypatch)
    output_root = tmp_path / "custom" if custom_directory else tmp_path / "rl-lens-traces"
    if custom_directory:
        monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(output_root))
    working_dir = tmp_path / "working"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=custom-training,team=rl")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tracers = list(pool.map(lambda _: tracing._get_tracer(), range(8)))
    assert tracers[0] is not None
    assert all(tracer is tracers[0] for tracer in tracers)
    with stage("custom.operation") as operation:
        assert operation.span is not None
        assert "traceparent" in operation.headers()
        with stage("custom.child", parent=operation) as child:
            assert child.span is not None
    exported_resources = resources(tmp_path)
    files = list(tmp_path.rglob("*.jsonl"))
    assert len(files) == 1
    assert files[0].parent == output_root / "shared-run"
    assert not list(working_dir.iterdir())
    spans = records(tmp_path)
    assert {span["name"] for span in spans} == {"custom.operation", "custom.child"}
    span = next(span for span in spans if span["name"] == "custom.operation")
    child = next(span for span in spans if span["name"] == "custom.child")
    assert child["parentSpanId"] == span["spanId"]
    assert child["traceId"] == span["traceId"]
    assert exported_resources[0]["scopeSpans"][0]["scope"] == {"name": "rl_lens", "version": VERSION}
    resource_attributes = attributes(exported_resources[0]["resource"])
    assert resource_attributes["service.name"] == "custom-training"
    assert resource_attributes["host.name"] == tracing.socket.gethostname()
    assert resource_attributes["service.instance.id"] == files[0].stem
    assert "rl.timing" not in resource_attributes
    assert resource_attributes["team"] == "rl"
    assert resource_attributes["process.pid"] == str(os.getpid())
    assert resource_attributes["rl.run.id"] == "shared-run"


def test_get_tracer_disabled(monkeypatch, tmp_path, caplog):
    assert tracing._get_tracer() is None
    assert not caplog.records
    assert not list(tmp_path.iterdir())


def test_get_tracer_missing_configuration_logs_once(monkeypatch, caplog):
    missing = "RL_LENS_RUN_ID"
    configure(monkeypatch)
    monkeypatch.delenv(missing)
    with caplog.at_level(logging.ERROR, logger="rl_lens.tracing"):
        assert tracing._get_tracer() is None
        assert tracing._get_tracer() is None
    assert len(caplog.records) == 1
    assert missing in caplog.text
    assert missing not in os.environ


def test_get_tracer_exporter_initialization_failure(monkeypatch, tmp_path, caplog):
    configure(monkeypatch)
    (tmp_path / "rl-lens-traces").write_text("not a directory")
    with caplog.at_level(logging.ERROR, logger="rl_lens.tracing"):
        assert tracing._get_tracer() is None
        assert tracing._get_tracer() is None
    assert len(caplog.records) == 1
    assert "Trace initialization failed" in caplog.text


def test_get_tracer_without_optional_otel_dependencies(tmp_path):
    package = Path(tracing.__file__).parent
    shutil.copytree(package, tmp_path / "rl_lens", ignore=shutil.ignore_patterns("__pycache__"))
    code = """
import os, sys, warnings
sys.path.insert(0, sys.argv[1])
from rl_lens import Stage
from rl_lens.tracing import _get_tracer
os.environ.update(RL_LENS_ENABLED="false", RL_LENS_RUN_ID="disabled-run")
assert _get_tracer() is None
with warnings.catch_warnings(record=True) as emitted:
    warnings.simplefilter("always")
    for _ in range(2):
        with Stage("disabled-operation") as operation, operation.as_otel_parent():
            assert operation.span is None
    assert not emitted
assert not any(name.startswith("opentelemetry") for name in sys.modules)
os.environ.update(RL_LENS_ENABLED="true", RL_LENS_EXPORTER="file", RL_LENS_RUN_ID="no-otel")
assert _get_tracer() is None
assert _get_tracer() is None
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Trace initialization failed") == 1


def test_get_tracer_initializes_independently_in_child_process(monkeypatch, tmp_path):
    configure(monkeypatch)
    parent = tracing._get_tracer()
    with parent.start_as_current_span("parent"):
        pass
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
from rl_lens.tracing import _get_tracer
tracer = _get_tracer()
assert tracer is not None
with tracer.start_as_current_span("child"):
    pass
""",
        ],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert {span["name"] for span in records(tmp_path)} == {"parent", "child"}
    exported = [attributes(resource["resource"]) for resource in resources(tmp_path)]
    assert len({resource["process.pid"] for resource in exported}) == 2
    assert {resource["rl.run.id"] for resource in exported} == {"shared-run"}


@pytest.mark.parametrize("exporter", [None, "both"])
def test_get_tracer_otlp_exports_protobuf_and_resource(monkeypatch, tmp_path, exporter):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, self.headers, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.end_headers()

        def log_message(self, *_args):
            pass

    if exporter is not None:
        monkeypatch.setenv("RL_LENS_EXPORTER", exporter)
    monkeypatch.setenv("RL_LENS_RUN_ID", "otlp-run")
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=otlp-training,team=rl")
    with HTTPServer(("127.0.0.1", 0), Collector) as server:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"http://127.0.0.1:{server.server_port}/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-test-key=local-test")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tracer = tracing._get_tracer()
            assert tracer is not None
            assert tracing._get_tracer() is not None
            with stage("otlp.operation") as operation:
                assert operation.span is not None
            flush()
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert len(received) == 1
    path, headers, body = received[0]
    assert path == "/v1/traces"
    assert headers["x-test-key"] == "local-test"
    payload = ExportTraceServiceRequest.FromString(body)
    resource = payload.resource_spans[0]
    assert resource.scope_spans[0].spans[0].name == "otlp.operation"
    attributes = {attribute.key: attribute.value for attribute in resource.resource.attributes}
    assert attributes["service.name"].string_value == "otlp-training"
    assert attributes["team"].string_value == "rl"
    assert attributes["rl.run.id"].string_value == "otlp-run"
    assert attributes["process.pid"].int_value == os.getpid()
    if exporter == "both":
        files = list((tmp_path / "rl-lens-traces" / "otlp-run").glob("*.jsonl"))
        assert len(files) == 1
        span = records(tmp_path)[0]
        assert span["name"] == "otlp.operation"
        assert span["traceId"] == resource.scope_spans[0].spans[0].trace_id.hex()
    else:
        assert not (tmp_path / "rl-lens-traces").exists()


def test_live_snapshots_use_the_otlp_endpoint_and_preserve_the_completed_span(monkeypatch):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from requests import Response, Session

    endpoint = "http://localhost:4318/v1/traces"
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_RUN_ID", "live-run")
    monkeypatch.setenv("RL_LENS_LIVE_SPANS", "rl.rollout.generate")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "60000")
    received = []
    delivered = threading.Event()
    caller = threading.get_ident()

    def capture(_session, request, **_options):
        received.append((threading.get_ident(), request.url, ExportTraceServiceRequest.FromString(request.body)))
        delivered.set()
        response = Response()
        response.status_code = 200
        return response

    def exported_spans():
        return [
            span
            for _, _, payload in received
            for resource in payload.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        ]

    monkeypatch.setattr(Session, "send", capture)
    with stage("rl.rollout.generate.other"):
        with tracer.rollout_generate(step=7) as operation:
            assert delivered.wait(timeout=3)
            (snapshot,) = exported_spans()
            assert operation.span.is_recording()
            assert "rl.span.snapshot" not in operation.span.attributes
            assert snapshot.name == "rl.rollout.generate"
            assert snapshot.end_time_unix_nano == snapshot.start_time_unix_nano
            initial = {attribute.key: attribute.value for attribute in snapshot.attributes}
            assert initial["rl.span.snapshot"].string_value == "started"
            assert initial["rl.step.id"].int_value == 7
            operation.freeze_end(end_time=snapshot.start_time_unix_nano + 123)
            operation.set("rl.batch.size", 16)
    flush()

    _, completed, unmatched = exported_spans()
    assert completed.trace_id == snapshot.trace_id == unmatched.trace_id
    assert completed.span_id == snapshot.span_id
    assert completed.parent_span_id == snapshot.parent_span_id == unmatched.span_id
    assert completed.end_time_unix_nano == snapshot.start_time_unix_nano + 123
    final = {attribute.key: attribute.value for attribute in completed.attributes}
    assert "rl.span.snapshot" not in final
    assert final["rl.batch.size"].int_value == 16
    assert "rl.span.snapshot" not in {attribute.key for attribute in unmatched.attributes}
    assert [url for _, url, _ in received] == [endpoint, endpoint]
    assert received[0][0] != caller


def test_live_snapshot_processor_on_external_provider():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from rl_lens import LiveSnapshotProcessor

    snapshots = InMemorySpanExporter()
    completed = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(completed))
    provider.add_span_processor(LiveSnapshotProcessor(snapshots, span_names={"external"}, schedule_delay_millis=60000))
    try:
        with provider.get_tracer("external").start_as_current_span("external") as span:
            assert provider.force_flush()
            (snapshot,) = snapshots.get_finished_spans()
            assert snapshot.context == span.get_span_context()
            assert snapshot.attributes["rl.span.snapshot"] == "started"
            assert not completed.get_finished_spans()
        (final,) = completed.get_finished_spans()
        assert final.context == snapshot.context
        assert "rl.span.snapshot" not in final.attributes
    finally:
        provider.shutdown()


@pytest.mark.parametrize("factory", [Stage, stage])
def test_operation_without_config_uses_process_provider(monkeypatch, tmp_path, factory):
    configure(monkeypatch)
    with factory("without-config") as operation:
        assert operation.span is not None
        assert operation.span.attributes["rl.run.id"] == "shared-run"
    files = list((tmp_path / "rl-lens-traces" / "shared-run").glob("*.jsonl"))
    assert len(files) == 1
    assert records(tmp_path)[0]["name"] == "without-config"


def test_operation_missing_configuration_is_noop(monkeypatch, caplog):
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    with caplog.at_level(logging.ERROR, logger="rl_lens.tracing"):
        with tracer.actor_train() as operation:
            assert operation.span is None
            assert operation.headers() == {}
    assert "RL_LENS_RUN_ID" in caplog.text


def test_process_attributes_apply_only_to_new_spans_and_explicit_values_win(monkeypatch):
    configure(monkeypatch)
    with Stage("existing") as existing:
        set_process_attribute("worker.rank", 3)
        set_process_attribute("worker.group", "actor")
        with Stage("inherited") as inherited:
            assert inherited.span.attributes["worker.rank"] == 3
            assert inherited.span.attributes["worker.group"] == "actor"
        with stage("explicit", attributes={"worker.rank": 0}) as explicit:
            assert explicit.span.attributes["worker.rank"] == 0
            assert explicit.span.attributes["worker.group"] == "actor"
        set_process_attribute("worker.rank", 4)
        set_process_attribute("worker.group", None)
        with stage("updated") as updated:
            assert updated.span.attributes["worker.rank"] == 4
            assert "worker.group" not in updated.span.attributes
        assert "worker.rank" not in existing.span.attributes
        assert inherited.span.attributes["worker.rank"] == 3
        assert "worker.rank" not in existing.span.resource.attributes


def test_process_attributes_allow_explicit_semantic_parameter_overrides(monkeypatch):
    configure(monkeypatch)
    set_process_attribute("rl.process.role", "default-role")
    set_process_attribute("rl.process.group", "default-group")
    set_process_attribute("rl.level", 3)
    with Stage("defaults") as defaults:
        assert defaults.span.attributes["rl.process.role"] == "default-role"
        assert defaults.span.attributes["rl.process.group"] == "default-group"
        assert defaults.span.attributes["rl.level"] == 3
    with Stage("explicit", role="driver", group="training", level=1) as explicit:
        assert explicit.span.attributes["rl.process.role"] == "driver"
        assert explicit.span.attributes["rl.process.group"] == "training"
        assert explicit.span.attributes["rl.level"] == 1


def test_train_rank_uses_process_identity_and_allows_attribute_overrides(monkeypatch):
    configure(monkeypatch)
    set_process_attribute("rl.parallel.global.rank", 3)
    set_process_attribute("rl.parallel.global.world_size", 8)
    with tracer.train_rank("actor") as rank:
        assert rank.span.attributes["rl.parallel.global.rank"] == 3
        assert rank.span.attributes["rl.parallel.global.world_size"] == 8
    with tracer.train_rank(
        "actor", attributes={"rl.parallel.global.rank": 0, "rl.parallel.global.world_size": 1}
    ) as rank:
        assert rank.span.attributes["rl.parallel.global.rank"] == 0
        assert rank.span.attributes["rl.parallel.global.world_size"] == 1


def test_process_attributes_are_pid_scoped_and_do_not_initialize_provider(monkeypatch, tmp_path):
    configure(monkeypatch)
    set_process_attribute("parent.rank", 1)
    snapshot = process_attributes()
    assert snapshot["parent.rank"] == 1
    snapshot["parent.rank"] = 99
    assert process_attributes()["parent.rank"] == 1
    assert tracing._TRACER_PROVIDER is None
    assert not (tmp_path / "rl-lens-traces").exists()
    pid = os.getpid()
    with monkeypatch.context() as child:
        child.setattr(tracing.os, "getpid", lambda: pid + 1)
        assert "parent.rank" not in process_attributes()
        set_process_attribute("child.rank", 2)
        assert process_attributes()["child.rank"] == 2
    with Stage("parent") as span:
        assert "parent.rank" not in span.span.attributes
        assert "child.rank" not in span.span.attributes
    set_process_attribute("parent.rank", 3)
    with Stage("registered") as span:
        assert span.span.attributes["parent.rank"] == 3
        assert "child.rank" not in span.span.attributes


@pytest.mark.parametrize(
    "service_name,resource_name,expected",
    [
        (None, None, "rl-training"),
        (None, "resource-service", "resource-service"),
        ("environment-service", "resource-service", "environment-service"),
    ],
)
def test_service_name_uses_environment_then_sdk_default(monkeypatch, service_name, resource_name, expected):
    configure(monkeypatch)
    if service_name is not None:
        monkeypatch.setenv("OTEL_SERVICE_NAME", service_name)
    if resource_name is not None:
        monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", f"service.name={resource_name}")
    with Stage("service-name") as operation:
        assert operation.span.resource.attributes["service.name"] == expected
        assert operation.span.resource.attributes["rl.run.id"] == "shared-run"


def test_semantic_children_record_when_environment_sampler_is_off(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    tracer = RLTracer()
    with tracer.rollout_generate() as parent:
        with tracer.rollout_sample(parent=parent) as child:
            assert child.span.is_recording()
            assert child.span.parent.span_id == parent.span.get_span_context().span_id


def test_training_span_preserves_large_source_link_set(monkeypatch):
    configure(monkeypatch)
    links = [{"trace_id": f"{i:032x}", "span_id": f"{i:016x}", "trace_flags": 1} for i in range(1, 257)]
    with RLTracer().actor_train(links=links) as operation:
        assert {link.context.span_id for link in operation.span.links} == set(range(1, 257))
        assert operation.span.dropped_links == 0


@pytest.mark.parametrize("exporter", ["file", "otlp"])
def test_batching_honors_environment_batch_size(monkeypatch, exporter):
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    batches = []
    delivered = threading.Event()

    class RecordingExporter(SpanExporter):
        def __init__(self, **_options):
            pass

        def export(self, spans):
            batches.append([span.name for span in spans])
            if sum(len(batch) for batch in batches) >= 2:
                delivered.set()
            return SpanExportResult.SUCCESS

    configure(monkeypatch)
    monkeypatch.setenv("RL_LENS_EXPORTER", exporter)
    monkeypatch.setenv("OTEL_BSP_MAX_QUEUE_SIZE", "8")
    monkeypatch.setenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "1")
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "60000")
    target = (
        "opentelemetry.exporter.otlp.json.file.FileSpanExporter"
        if exporter == "file"
        else "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter"
    )
    monkeypatch.setattr(target, RecordingExporter)
    with Stage("first"):
        pass
    with Stage("second"):
        pass
    assert delivered.wait(timeout=3)
    assert batches == [["first"], ["second"]]


def test_file_export_runs_in_background_and_flush_drains_queue(monkeypatch, tmp_path):
    from opentelemetry.exporter.otlp.json.file import FileSpanExporter

    configure(monkeypatch)
    monkeypatch.setenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "1")
    entered = threading.Event()
    release = threading.Event()
    exported_in = []
    original_export = FileSpanExporter.export

    def blocked_export(self, spans):
        exported_in.append(threading.get_ident())
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("File exporter was not released")
        return original_export(self, spans)

    monkeypatch.setattr(FileSpanExporter, "export", blocked_export)
    try:
        with Stage("background-file"):
            pass
        assert entered.wait(timeout=3)
        assert exported_in[0] != threading.get_ident()
    finally:
        release.set()
    assert [span["name"] for span in records(tmp_path)] == ["background-file"]


def test_get_tracer_reuses_initial_configuration_and_honors_live_switches(monkeypatch, caplog):
    configure(monkeypatch)
    initialized = tracing._get_tracer()
    assert initialized is not None
    monkeypatch.setenv("RL_LENS_EXPORTER", "changed-after-initialization")
    assert tracing._get_tracer() is initialized
    monkeypatch.setenv("RL_LENS_ENABLED", "0")
    assert tracing._get_tracer() is None
    monkeypatch.setenv("RL_LENS_ENABLED", "1")
    assert tracing._get_tracer() is initialized
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    assert tracing._get_tracer() is None
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    assert tracing._get_tracer() is initialized
    with Stage("cached-provider") as operation:
        assert operation.span is not None
        assert operation.span.resource.attributes["rl.run.id"] == "shared-run"
    assert not caplog.records
