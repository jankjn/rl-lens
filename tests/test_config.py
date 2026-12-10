# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Entrypoint configuration and worker environment propagation."""

import os

import pytest

from rl_lens import TraceConfig, get_runtime_envs, initialize_run


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("RL_LENS_", "OTEL_")):
            monkeypatch.delenv(name)


def test_initialize_run_materializes_defaults_without_provider_or_otel_imports():
    assert initialize_run("application-run") is None
    assert get_runtime_envs() == {
        "RL_LENS_RUN_ID": "application-run",
        "RL_LENS_ENABLED": "false",
        "RL_LENS_EXPORTER": "otlp",
        "RL_LENS_JOB_ID": "",
    }
    assert TraceConfig.from_env() == TraceConfig("application-run")


def test_live_span_defaults_can_be_overridden_or_disabled(monkeypatch):
    initialize_run("run")
    assert TraceConfig.from_env().live_span_names == {
        "rl.rollout.step",
        "rl.rollout.generate",
        "rl.rollout.sample",
        "rl.actor.step",
        "rl.actor.train_step",
    }
    monkeypatch.setenv("RL_LENS_LIVE_SPANS", "rl.actor.train_step")
    assert TraceConfig.from_env().live_span_names == {"rl.actor.train_step"}
    monkeypatch.setenv("RL_LENS_LIVE_SPANS", "")
    assert TraceConfig.from_env().live_span_names == frozenset()


def test_initialize_run_normalizes_options_and_accepts_new_id(monkeypatch):
    monkeypatch.setenv("RL_LENS_ENABLED", "1")
    monkeypatch.setenv("RL_LENS_EXPORTER", " both ")
    initialize_run("first")
    assert TraceConfig.from_env() == TraceConfig("first", True, "both")
    assert os.environ["RL_LENS_ENABLED"] == "true"
    assert os.environ["RL_LENS_EXPORTER"] == "both"
    initialize_run("second")
    assert os.environ["RL_LENS_RUN_ID"] == "second"


@pytest.mark.parametrize("run_id", ["", " ", None, 123])
def test_initialize_run_warns_invalid_id_without_environment_changes(run_id, recwarn):
    before = dict(os.environ)
    assert initialize_run(run_id) is None
    assert any("RL_LENS_RUN_ID" in str(warning.message) for warning in recwarn)
    assert dict(os.environ) == before


@pytest.mark.parametrize("name,value", [("RL_LENS_ENABLED", "yes"), ("RL_LENS_EXPORTER", "unsupported")])
def test_initialize_run_warns_invalid_configuration_before_writing(monkeypatch, name, value, recwarn):
    monkeypatch.setenv(name, value)
    before = dict(os.environ)
    assert initialize_run("run") is None
    assert any(name in str(warning.message) for warning in recwarn)
    assert dict(os.environ) == before


def test_runtime_envs_snapshot_preserves_resource_and_exporter_configuration(monkeypatch):
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "team=rl")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://localhost:4318/v1/traces")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-test=example")
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "500")
    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", "trace-output")
    live_spans = " rl.rollout.generate, ,rl.actor.train_step,rl.rollout.generate "
    monkeypatch.setenv("RL_LENS_LIVE_SPANS", live_spans)
    monkeypatch.setenv("UNRELATED", "value")
    monkeypatch.setenv("RL_LENS_JOB_ENV", " JOB_PLATFORM, , JOB_NUMBER,JOB_PLATFORM ")
    monkeypatch.setenv("JOB_PLATFORM", "q,s:%")
    monkeypatch.setenv("JOB_NUMBER", "2434400")
    initialize_run("run")
    snapshot = get_runtime_envs()
    assert snapshot["OTEL_RESOURCE_ATTRIBUTES"] == "team=rl"
    assert snapshot["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] == "http://localhost:4318/v1/traces"
    assert snapshot["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] == "x-test=example"
    assert snapshot["OTEL_BSP_SCHEDULE_DELAY"] == "500"
    assert snapshot["OTEL_EXPORTER_FILE_DIR"] == "trace-output"
    assert snapshot["RL_LENS_LIVE_SPANS"] == live_spans
    assert TraceConfig.from_env().live_span_names == {"rl.rollout.generate", "rl.actor.train_step"}
    assert "UNRELATED" not in snapshot
    assert snapshot["RL_LENS_JOB_ID"] == "JOB_PLATFORM,JOB_NUMBER:q%2Cs%3A%25,2434400"
    assert "RL_LENS_JOB_ENV" not in snapshot
    assert "JOB_PLATFORM" not in snapshot
    assert "JOB_NUMBER" not in snapshot
    snapshot["RL_LENS_RUN_ID"] = "changed-copy"
    assert os.environ["RL_LENS_RUN_ID"] == "run"


def test_runtime_envs_does_not_initialize_missing_configuration():
    before = dict(os.environ)
    assert get_runtime_envs() == {}
    assert dict(os.environ) == before
    with pytest.raises(ValueError, match="RL_LENS_RUN_ID"):
        TraceConfig.from_env()


@pytest.mark.parametrize(
    "enabled,sdk_disabled,expected",
    [("false", "false", False), ("1", "false", True), (" TRUE ", "false", True), ("true", " TRUE ", False)],
)
def test_is_enabled_checks_switches_without_run_configuration(monkeypatch, enabled, sdk_disabled, expected):
    monkeypatch.setenv("RL_LENS_ENABLED", enabled)
    monkeypatch.setenv("OTEL_SDK_DISABLED", sdk_disabled)
    assert TraceConfig.is_enabled() is expected


def test_initialize_run_refreshes_and_clears_job_identity(monkeypatch):
    monkeypatch.setenv("RL_LENS_JOB_ENV", "JOB_NUMBER")
    monkeypatch.setenv("JOB_NUMBER", "first")
    initialize_run("first-run")
    assert os.environ["RL_LENS_JOB_ID"] == "JOB_NUMBER:first"
    monkeypatch.setenv("JOB_NUMBER", "second")
    assert get_runtime_envs()["RL_LENS_JOB_ID"] == "JOB_NUMBER:first"
    initialize_run("second-run")
    assert os.environ["RL_LENS_JOB_ID"] == "JOB_NUMBER:second"
    monkeypatch.delenv("RL_LENS_JOB_ENV")
    initialize_run("third-run")
    assert get_runtime_envs()["RL_LENS_JOB_ID"] == ""
