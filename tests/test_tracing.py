# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Framework-independent span behavior, propagation and optional dependencies."""

import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
from contextvars import copy_context
from functools import partial
from pathlib import Path

import pytest

import rl_lens
from rl_lens import (
    RLTracer,
    current_headers,
    current_stage,
    get_runtime_envs,
    initialize_run,
    iteration_attributes,
    iteration_context,
    stage,
    traced,
)
from rl_lens import tracing as sdk_tracing


tracer = RLTracer()


@pytest.fixture(autouse=True)
def process_environment(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("RL_LENS_", "OTEL_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(sdk_tracing.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(sdk_tracing, "_TRACER_PID", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_INITIALIZATION_FAILED", False)
    monkeypatch.setattr(sdk_tracing, "_PROCESS_ROLE", None)
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    initialize_run("test-run")
    yield
    if sdk_tracing._TRACER_PROVIDER is not None:
        sdk_tracing._TRACER_PROVIDER.shutdown()


def records(root):
    sdk_tracing.flush()
    return [
        span
        for path in root.rglob("*.jsonl")
        for line in path.read_text().splitlines()
        for resource in json.loads(line)["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]


def attributes(span):
    result = {}
    for item in span["attributes"]:
        value = item["value"]
        result[item["key"]] = int(value["intValue"]) if "intValue" in value else next(iter(value.values()))
    return result


def test_sdk_rollout_and_remote_rank_preserve_ownership_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_LENS_JOB_ENV", "JOB_PLATFORM,JOB_NUMBER,MISSING_JOB_VALUE")
    monkeypatch.setenv("JOB_PLATFORM", "qs")
    monkeypatch.setenv("JOB_NUMBER", "2434400")
    monkeypatch.delenv("MISSING_JOB_VALUE", raising=False)
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "rl.job.id=ignored")
    initialize_run("shared-run")
    with tracer.rollout_generate(step=3, model_name="policy", mode="agentic") as rollout:
        with tracer.rollout_sample(
            parent=rollout,
            sample_index=1,
            attributes={"rl.prompt.id": "p1", "rl.model.name": "sampling-policy"},
        ) as sample:
            sample.data("rl.sample.response", [{"export_id": "e1", "text": "answer"}])
        with tracer.reward_batch(
            parent=rollout, attributes={"rl.reward.name": "math", "rl.model.name": "judge"}
        ) as reward:
            with tracer.reward_score(
                parent=reward, reward_name="math", links=[sample.context()], attributes={"rl.model.name": "scorer"}
            ) as score:
                score.data("rl.reward.results", [{"export_id": "e1", "value": 1.0}])
    code = """
import json, sys
from rl_lens import RLTracer, set_process_attribute
tracer = RLTracer()
set_process_attribute("rl.parallel.global.rank", 1)
set_process_attribute("rl.parallel.global.world_size", 2)
with tracer.train_rank("actor", parent_headers=json.loads(sys.argv[1])):
    pass
assert not any(name in sys.modules for name in ("relax", "ray", "torch", "megatron", "sglang"))
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, json.dumps(rollout.headers())],
        cwd=tmp_path,
        env={
            **{
                name: value
                for name, value in os.environ.items()
                if name not in ("RL_LENS_JOB_ENV", "JOB_PLATFORM", "JOB_NUMBER", "RL_LENS_JOB_ID")
            },
            **get_runtime_envs(),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    spans = {span["name"]: span for span in records(tmp_path)}
    assert len(spans) == 5
    parent = spans["rl.rollout.generate"]
    assert attributes(parent)["rl.model.name"] == "policy"
    assert attributes(parent)["rl.step.id"] == 3
    assert attributes(parent)["rl.batch.id"]
    assert attributes(spans["rl.rollout.sample"])["rl.batch.id"] == attributes(parent)["rl.batch.id"]
    assert attributes(spans["rl.rollout.sample"])["rl.model.name"] == "sampling-policy"
    assert "rl.iteration.index" not in attributes(spans["rl.rollout.sample"])
    for name in ("rl.rollout.sample", "rl.reward.batch", "rl.actor.train_rank"):
        assert spans[name]["parentSpanId"] == parent["spanId"]
        assert spans[name]["traceId"] == parent["traceId"]
    assert spans["rl.reward.score"]["parentSpanId"] == spans["rl.reward.batch"]["spanId"]
    score_attrs = attributes(spans["rl.reward.score"])
    assert "rl.batch.id" not in score_attrs
    assert "rl.sample.timing" not in score_attrs
    assert score_attrs["rl.reward.name"] == "math"
    assert score_attrs["rl.model.name"] == "scorer"
    assert "rl.batch.size" not in score_attrs
    assert spans["rl.reward.score"]["links"][0]["spanId"] == spans["rl.rollout.sample"]["spanId"]
    assert attributes(spans["rl.actor.train_rank"])["rl.parallel.global.rank"] == 1
    assert len(list((tmp_path / "rl-lens-traces" / "shared-run").glob("*.jsonl"))) == 2
    for path in (tmp_path / "rl-lens-traces" / "shared-run").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            for resource in json.loads(line)["resourceSpans"]:
                assert attributes(resource["resource"])["rl.job.id"] == (
                    "JOB_PLATFORM,JOB_NUMBER,MISSING_JOB_VALUE:qs,2434400,"
                )


def test_sdk_runs_without_frameworks_or_otel(tmp_path):
    source = Path(rl_lens.__file__).resolve().parent
    shutil.copytree(source, tmp_path / "rl_lens", ignore=shutil.ignore_patterns("__pycache__"))
    code = '\nimport os, sys, warnings\nsys.path.insert(0, sys.argv[1])\nfrom rl_lens import RLTracer, stage, initialize_run\ntracer = RLTracer()\nos.environ["RL_LENS_ENABLED"] = "false"\nassert initialize_run("run") is None\nwith stage("disabled-from-env") as disabled:\n    assert disabled.span is None\nwith tracer.rollout_generate() as span:\n    assert span.span is None\n    assert span.headers() == {}\n    span.data("rl.sample.input", object())\nassert "opentelemetry" not in sys.modules\n# Even warning-as-error policies cannot turn an unavailable exporter into a failure.\nwarnings.simplefilter("error")\nos.environ["RL_LENS_ENABLED"] = "true"\nwith tracer.actor_train() as span:\n    assert span.span is None\nassert not any(name in sys.modules for name in ("relax", "ray", "torch"))\n'
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(tmp_path)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert records(tmp_path) == []


def test_sdk_concurrent_operations_restore_context_and_preserve_cancellation(tmp_path, monkeypatch):
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    failure = asyncio.CancelledError("cancelled by caller")

    async def run(index):
        with iteration_context(index), tracer.rollout_generate() as parent:
            await asyncio.sleep(0)
            assert current_stage() is parent
            with tracer.actor_train(attributes={"rl.algorithm.name": "grpo"}):
                if index == 1:
                    raise failure

    async def both():
        return await asyncio.gather(run(0), run(1), return_exceptions=True)

    assert isinstance(asyncio.run(both())[1], asyncio.CancelledError)
    assert current_stage() is None
    spans = records(tmp_path)
    failed = [span for span in spans if span.get("status", {}).get("code") == 2]
    assert len(spans) == 4
    assert len(failed) == 2
    rollouts = {row["spanId"]: attributes(row)["rl.step.id"] for row in spans if row["name"] == "rl.rollout.generate"}
    assert sorted(rollouts.values()) == [0, 1]
    for row in spans:
        if row["name"] == "rl.actor.train":
            assert attributes(row)["rl.step.id"] == rollouts[row["parentSpanId"]]
    assert iteration_attributes() == {}
    assert all((attributes(span)["rl.step.id"] == 1 for span in failed))
    with pytest.raises(asyncio.CancelledError) as raised, tracer.actor_train():
        raise failure
    assert raised.value is failure


def test_process_identity_parameters_do_not_conflict_with_operation_roles(tmp_path, monkeypatch):
    from rl_lens import Stage, tracing

    monkeypatch.setattr(tracing, "_PROCESS_ROLE", None)
    tracing.set_process_role("registered")
    observations = [
        Stage("direct", role="driver", group="driver"),
        stage("custom", role="agent", group="rollout"),
        tracer.train_step("actor", attributes={"rl.process.role": "actor_service"}, group="actor"),
        tracer.train_rank("critic", attributes={"rl.process.role": "critic_rank", "rl.process.group": "critic"}),
        tracer.reference_log_probs(attributes={"rl.process.role": "actor_rank", "rl.process.group": "actor"}),
        tracer.actor_train(attributes={"rl.process.role": "actor_rank", "rl.process.group": "actor"}),
        tracer.service_operation(
            "start",
            attributes={"rl.service.role": "rollout", "rl.process.role": "driver", "rl.process.group": "driver"},
        ),
    ]
    expected = [
        ("driver", "driver"),
        ("agent", "rollout"),
        ("actor_service", "actor"),
        ("critic_rank", "critic"),
        ("actor_rank", "actor"),
        ("actor_rank", "actor"),
        ("driver", "driver"),
    ]
    for operation, (role, group) in zip(observations, expected):
        with operation:
            assert operation.span.attributes["rl.process.role"] == role
            assert operation.span.attributes["rl.process.group"] == group
    assert observations[-1].span.attributes["rl.service.role"] == "rollout"
    with stage("parent", role="actor_rank", group="actor") as parent:
        with stage("child", parent=parent) as child:
            assert child.span.attributes["rl.process.role"] == "registered"
            assert "rl.process.group" not in child.span.attributes
    exported = records(tmp_path)
    assert len(exported) == len(observations) + 2
    assert all(("rl.process.role" in attributes(row) for row in exported))
    assert (
        attributes(next((row for row in exported if row["name"] == "rl.actor.train_step")))["rl.process.group"]
        == "actor"
    )


def test_process_group_defaults_are_overridden_reset_and_scoped_to_pid(tmp_path, monkeypatch):
    from rl_lens import process_group, process_role, set_process_role, tracing

    monkeypatch.setattr(tracing, "_PROCESS_ROLE", None)
    assert process_role() == "framework"
    assert process_group() is None
    set_process_role("actor_rank", group="actor")
    assert process_role() == "actor_rank"
    assert process_group() == "actor"
    with tracer.actor_train():
        pass
    with stage("parent", role="agent", group="rollout") as parent:
        with stage("child", parent=parent):
            pass
    with stage("role_override", role="critic_rank"):
        pass
    with stage("group_override", group="critic"):
        pass
    with stage("attribute_override", attributes={"rl.process.role": "custom", "rl.process.group": "custom"}):
        pass
    with stage(
        "parameter_override",
        role="driver",
        group="driver",
        attributes={"rl.process.role": "custom", "rl.process.group": "custom"},
    ):
        pass

    pid = os.getpid()
    with monkeypatch.context() as other_process:
        other_process.setattr(tracing.os, "getpid", lambda: pid + 1)
        assert process_role() == "framework"
        assert process_group() is None
    assert process_group() == "actor"
    set_process_role("driver")
    assert process_group() is None
    with stage("reset"):
        pass
    exported = {row["name"]: attributes(row) for row in records(tmp_path)}
    expected = {
        "rl.actor.train": ("actor_rank", "actor"),
        "parent": ("agent", "rollout"),
        "child": ("actor_rank", "actor"),
        "role_override": ("critic_rank", "actor"),
        "group_override": ("actor_rank", "critic"),
        "attribute_override": ("custom", "custom"),
        "parameter_override": ("driver", "driver"),
        "reset": ("driver", None),
    }
    assert set(exported) == set(expected)
    for name, (role, group) in expected.items():
        assert exported[name]["rl.process.role"] == role
        if group is None:
            assert "rl.process.group" not in exported[name]
        else:
            assert exported[name]["rl.process.group"] == group


def test_semantic_levels_distinguish_overview_detail_and_request_spans(tmp_path):
    from rl_lens import Stage, stage

    cases = [
        (lambda: Stage("direct"), 2),
        (lambda: stage("helper"), 2),
        (lambda: stage("custom"), 2),
        (partial(tracer.rollout_step, step=0), 1),
        (partial(tracer.actor_step, step=0), 1),
        (tracer.rollout_generate, 1),
        (tracer.reward_batch, 3),
        (tracer.actor_log_probs, 1),
        (tracer.advantage_compute, 1),
        (tracer.actor_train, 1),
        (
            lambda: tracer.train_step(
                "actor",
            ),
            1,
        ),
        (
            lambda: tracer.train_rank(
                "actor",
            ),
            1,
        ),
        (tracer.weight_sync, 1),
        (tracer.actor_publish_weights, 1),
        (tracer.rollout_load_weights, 1),
        (tracer.data_filter, 1),
        (tracer.data_transfer, 1),
        (lambda: tracer.service_operation("start"), 1),
        (tracer.rollout_sample, 3),
        (tracer.reward_score, 3),
        (tracer.agent_run, 3),
    ]
    for create, expected in cases:
        with create() as operation:
            assert operation.span.attributes["rl.level"] == expected
    assert [attributes(row)["rl.level"] for row in records(tmp_path)] == [level for (_, level) in cases]


def test_level_priority_preserves_explicit_values_without_parent_inheritance(tmp_path):
    from rl_lens import Stage

    with tracer.rollout_generate(attributes={"rl.level": 3}) as parent:
        with stage("custom", parent=parent) as custom:
            assert custom.span.attributes["rl.level"] == 2
        with tracer.actor_train(parent=parent) as train:
            assert train.span.attributes["rl.level"] == 1
        with tracer.rollout_sample(parent=parent) as request:
            assert request.span.attributes["rl.level"] == 3
        with tracer.reward_score(parent=request, attributes={"rl.level": 1}) as score:
            assert score.span.attributes["rl.level"] == 1
        with tracer.actor_train(attributes={"rl.level": 2}) as override:
            assert override.span.attributes["rl.level"] == 2
        with Stage("direct_override", level=1, attributes={"rl.level": 3}) as direct:
            assert direct.span.attributes["rl.level"] == 1
        with stage("attribute_override", attributes={"rl.level": 1}):
            pass
    exported = records(tmp_path)
    assert [attributes(row)["rl.level"] for row in exported] == [2, 1, 3, 1, 2, 1, 1, 3]


@pytest.mark.parametrize(
    "create,expected_name",
    [
        (partial(tracer.rollout_step, step=0), "rl.rollout.step"),
        (partial(tracer.actor_step, step=0), "rl.actor.step"),
        (tracer.rollout_generate, "rl.rollout.generate"),
        (tracer.rollout_sample, "rl.rollout.sample"),
        (tracer.rollout_load_weights, "rl.rollout.load_weights"),
        (tracer.reward_batch, "rl.reward.batch"),
        (tracer.reward_score, "rl.reward.score"),
        (tracer.actor_log_probs, "rl.actor.log_probs"),
        (tracer.actor_train, "rl.actor.train"),
        (partial(tracer.train_step, "actor"), "rl.actor.train_step"),
        (partial(tracer.train_rank, "actor"), "rl.actor.train_rank"),
        (tracer.actor_publish_weights, "rl.actor.publish_weights"),
        (tracer.critic_train, "rl.critic.train"),
        (partial(tracer.train_step, "critic"), "rl.critic.train_step"),
        (partial(tracer.train_rank, "critic"), "rl.critic.train_rank"),
        (tracer.reference_log_probs, "rl.reference.log_probs"),
        (tracer.teacher_log_probs, "rl.teacher.log_probs"),
        (tracer.advantage_compute, "rl.advantage.compute"),
        (tracer.weight_sync, "rl.weight.sync"),
        (tracer.data_filter, "rl.data.filter"),
        (tracer.data_transfer, "rl.data.transfer"),
        (tracer.agent_run, "rl.agent.run"),
        (partial(tracer.log_probs, "reference"), "rl.reference.log_probs"),
        (partial(tracer.train, "critic"), "rl.critic.train"),
        (partial(tracer.service_operation, "start"), "rl.service.start"),
    ],
)
def test_rltracer_helpers_emit_semconv_names_and_common_parameters(create, expected_name):
    with create(attributes={"rl.model.name": "policy", "rl.process.role": "worker", "custom.key": 5}) as operation:
        assert operation.name == expected_name
        assert operation.span is not None
        assert operation.span.attributes["rl.model.name"] == "policy"
        assert operation.span.attributes["rl.process.role"] == "worker"
        assert operation.span.attributes["custom.key"] == 5


@pytest.mark.parametrize(
    "create,options,expected",
    [
        (
            tracer.rollout_generate,
            dict(
                step=3,
                mode="agentic",
                purpose="training",
                model_name="policy",
                backend_name="sglang",
                batch_size=2,
            ),
            {
                "rl.step.id": 3,
                "rl.rollout.mode": "agentic",
                "rl.purpose": "training",
                "rl.model.name": "policy",
                "rl.backend.name": "sglang",
                "rl.batch.size": 2,
            },
        ),
        (
            partial(tracer.train_step, "actor"),
            dict(
                step=3,
                attributes={"rl.process.role": "actor_service", "rl.parallel.global.world_size": 2},
                group="actor",
                execution_side="training",
                backend_name="megatron",
            ),
            {
                "rl.step.id": 3,
                "rl.process.role": "actor_service",
                "rl.process.group": "actor",
                "rl.execution.side": "training",
                "rl.backend.name": "megatron",
                "rl.parallel.global.world_size": 2,
            },
        ),
        (
            partial(tracer.train_rank, "actor"),
            dict(
                step=3,
                execution_side="training",
                backend_name="megatron",
                attributes={"rl.parallel.global.rank": 1, "rl.parallel.global.world_size": 2},
            ),
            {
                "rl.step.id": 3,
                "rl.execution.side": "training",
                "rl.backend.name": "megatron",
                "rl.parallel.global.rank": 1,
                "rl.parallel.global.world_size": 2,
                "rl.timing.scope": "operation",
            },
        ),
        (
            tracer.advantage_compute,
            dict(
                step=3,
                role="advantages_service",
                group="advantages",
                attributes={"rl.advantage.estimator": "grpo"},
            ),
            {
                "rl.step.id": 3,
                "rl.process.role": "advantages_service",
                "rl.process.group": "advantages",
                "rl.advantage.estimator": "grpo",
            },
        ),
        (
            tracer.teacher_log_probs,
            dict(
                level=3,
                attributes={"rl.execution.side": "rollout"},
            ),
            {"rl.level": 3, "rl.execution.side": "rollout"},
        ),
    ],
)
def test_helper_preserves_parameters_used_by_relax(create, options, expected):
    with create(**options) as operation:
        assert operation.span is not None
        for key, value in expected.items():
            assert operation.span.attributes[key] == value


@pytest.mark.parametrize("factory", [sdk_tracing.Stage, stage, tracer.service_operation])
def test_default_parent_and_explicit_root_restore_nested_context(tmp_path, factory):
    with stage("outer") as outer:
        with factory("child") as child:
            assert current_stage() is child
        assert current_stage() is outer
        with factory("root", parent=None):
            pass
        detached = factory("explicit", parent=child)
        detached.end()
    assert current_stage() is None
    rows = {row["name"]: row for row in records(tmp_path)}
    prefix = "rl.service." if "rl.service.child" in rows else ""
    assert rows[prefix + "child"]["parentSpanId"] == rows["outer"]["spanId"]
    assert "parentSpanId" not in rows[prefix + "root"]
    assert rows[prefix + "explicit"]["parentSpanId"] == rows[prefix + "child"]["spanId"]


def test_implicit_member_parent_inherits_metadata_and_remote_headers_take_priority(tmp_path):
    remote = stage("remote", parent=None)
    with tracer.rollout_generate(step=4) as local:
        with tracer.rollout_sample() as member:
            assert member.child_attributes()["rl.batch.id"] == local.child_attributes()["rl.batch.id"]
        with tracer.train_rank("actor", parent_headers=remote.headers()):
            pass
    remote.end()
    rows = {row["name"]: row for row in records(tmp_path)}
    assert rows["rl.rollout.sample"]["parentSpanId"] == rows["rl.rollout.generate"]["spanId"]
    assert rows["rl.actor.train_rank"]["parentSpanId"] == rows["remote"]["spanId"]
    assert rows["rl.actor.train_rank"]["traceId"] == rows["remote"]["traceId"]


@pytest.mark.parametrize(
    "create",
    [
        tracer.rollout_step,
        tracer.actor_step,
        tracer.rollout_generate,
        tracer.rollout_sample,
        tracer.rollout_load_weights,
        tracer.reward_batch,
        tracer.reward_score,
        tracer.actor_log_probs,
        tracer.actor_train,
        partial(tracer.train_step, "actor"),
        partial(tracer.train_rank, "actor"),
        tracer.actor_publish_weights,
        tracer.critic_train,
        partial(tracer.train_step, "critic"),
        partial(tracer.train_rank, "critic"),
        tracer.reference_log_probs,
        tracer.teacher_log_probs,
        tracer.advantage_compute,
        tracer.weight_sync,
        tracer.data_filter,
        tracer.data_transfer,
        tracer.agent_run,
    ],
)
def test_every_helper_accepts_explicit_step(tmp_path, create):
    with create(step=0, inherit_step=True):
        pass
    (row,) = records(tmp_path)
    assert type(attributes(row)["rl.step.id"]) is int
    assert attributes(row)["rl.step.id"] == 0
    assert "rl.iteration.index" not in attributes(row)


def test_custom_stage_and_stage_constructor_accept_step(tmp_path):
    with stage("custom", step=2):
        with sdk_tracing.Stage("direct", step=3):
            pass
    rows = {row["name"]: row for row in records(tmp_path)}
    assert attributes(rows["custom"])["rl.step.id"] == 2
    assert attributes(rows["direct"])["rl.step.id"] == 3
    assert rows["direct"]["parentSpanId"] == rows["custom"]["spanId"]


def test_iteration_context_restores_after_nested_exception(tmp_path):
    failure = ValueError("business failure")
    assert iteration_attributes() == {}
    with iteration_context(step=4):
        with stage("implicit"):
            pass
        with pytest.raises(ValueError) as caught:
            with iteration_context(5), tracer.actor_train():
                raise failure
        assert caught.value is failure
        assert iteration_attributes() == {"rl.step.id": 4}
        assert iteration_attributes(step=0) == {"rl.step.id": 0}
        with iteration_context(None), sdk_tracing.Stage("cleared"):
            pass
        with stage("restored"):
            pass
    assert iteration_attributes() == {}
    rows = {row["name"]: row for row in records(tmp_path)}
    assert attributes(rows["implicit"])["rl.step.id"] == 4
    assert attributes(rows["rl.actor.train"])["rl.step.id"] == 5
    assert "rl.step.id" not in attributes(rows["cleared"])
    assert attributes(rows["restored"])["rl.step.id"] == 4
    assert all("rl.iteration.index" not in attributes(row) for row in rows.values())


def test_step_override_and_inheritance_opt_out(tmp_path):
    with iteration_context(9), tracer.reward_batch(step=3) as parent:
        with tracer.reward_score(parent=parent, step=0, span_name="explicit"):
            pass
        with tracer.reward_score(parent=parent, inherit_step=False, span_name="excluded"):
            pass
        with tracer.rollout_sample(parent=parent):
            pass
        with tracer.rollout_sample(parent=parent, inherit_step=True, span_name="sample_included"):
            pass
        with stage("disabled", step=6, inherit_step=False):
            pass
        with stage("attribute", step=6, attributes={"rl.step.id": 2}):
            pass
        detail = parent.result_detail("rl.reward.results", {"sample_id": "s"}, name="result")
        assert detail is not None
    rows = {row["name"]: row for row in records(tmp_path)}
    assert attributes(rows["rl.reward.batch"])["rl.step.id"] == 3
    assert attributes(rows["explicit"])["rl.step.id"] == 0
    for name in ("excluded", "rl.rollout.sample", "disabled"):
        assert "rl.step.id" not in attributes(rows[name])
        assert rows[name]["parentSpanId"] == rows["rl.reward.batch"]["spanId"]
    assert attributes(rows["sample_included"])["rl.step.id"] == 9
    assert attributes(rows["attribute"])["rl.step.id"] == 2
    assert attributes(rows["result"])["rl.step.id"] == 3


def test_traced_methods_bind_step_and_create_a_fresh_stage_per_call(tmp_path):
    class Trainer:
        @traced(tracer.actor_train, step="rollout_id")
        def train(self, rollout_id: int = 0, *, value: str = "ok") -> str:
            """Train one step."""
            assert current_stage().span.attributes["rl.step.id"] == rollout_id
            return value

    trainer = Trainer()
    assert sdk_tracing._TRACER_PROVIDER is None
    assert trainer.train.__name__ == "train"
    assert trainer.train.__doc__ == "Train one step."
    assert str(inspect.signature(trainer.train)) == "(rollout_id: int = 0, *, value: str = 'ok') -> str"
    with stage("parent") as parent:
        assert trainer.train() == "ok"
        assert trainer.train(1, value="first") == "first"
        assert trainer.train(rollout_id=2) == "ok"
        assert current_stage() is parent
    rows = records(tmp_path)
    children = [row for row in rows if row["name"] == "rl.actor.train"]
    assert [attributes(row)["rl.step.id"] for row in children] == [0, 1, 2]
    assert len({row["spanId"] for row in children}) == 3
    assert all(row["parentSpanId"] == parent.context()["span_id"] for row in children)


def test_traced_custom_async_calls_preserve_context_results_errors_and_cancellation(tmp_path):
    failure = RuntimeError("business failure")
    cancelled = asyncio.CancelledError("cancelled")

    @traced("custom.prepare", step="rollout_id")
    async def prepare(rollout_id: int, error: BaseException | None = None) -> int:
        observation = current_stage()
        await asyncio.sleep(0)
        assert current_stage() is observation
        assert observation.span.attributes["rl.step.id"] == rollout_id
        if error is not None:
            raise error
        return rollout_id

    assert inspect.iscoroutinefunction(prepare)

    async def run_calls():
        with stage("parent") as parent:
            results = await asyncio.gather(
                prepare(1), prepare(2, failure), prepare(3, cancelled), return_exceptions=True
            )
            assert results[0] == 1
            assert results[1] is failure
            assert isinstance(results[2], asyncio.CancelledError)
            assert current_stage() is parent
        assert current_stage() is None

    asyncio.run(run_calls())
    rows = records(tmp_path)
    parent = next(row for row in rows if row["name"] == "parent")
    children = [row for row in rows if row["name"] == "custom.prepare"]
    assert len(children) == 3
    assert all(row["parentSpanId"] == parent["spanId"] for row in children)
    assert sum(row["status"].get("code", 0) == 2 for row in children) == 2


def test_traced_sync_errors_propagate_when_enabled_or_disabled(tmp_path, monkeypatch):
    failure = ValueError("business failure")

    @traced("custom.fail", step="step_id")
    def fail(*, step_id: int = 7):
        raise failure

    with pytest.raises(ValueError) as caught:
        fail()
    assert caught.value is failure
    assert current_stage() is None
    (row,) = records(tmp_path)
    assert attributes(row)["rl.step.id"] == 7
    assert row["status"]["code"] == 2
    monkeypatch.setenv("RL_LENS_ENABLED", "false")
    with pytest.raises(ValueError) as caught:
        fail(step_id=8)
    assert caught.value is failure
    assert len(records(tmp_path)) == 1


def test_traced_invalid_configuration_and_generators_degrade_without_blocking_business(tmp_path, recwarn, monkeypatch):
    @traced(tracer.actor_train, step="missing")
    def missing(rollout_id):
        return rollout_id

    @traced("generator")
    def generated():
        yield 1

    @traced("async.generator")
    async def async_generated():
        yield 2

    @traced(tracer.actor_train, step="rollout_id")
    def numeric(rollout_id):
        return rollout_id

    assert missing(3) == 3
    assert list(generated()) == [1]

    async def collect():
        return [value async for value in async_generated()]

    assert asyncio.run(collect()) == [2]
    assert numeric("not a number") == "not a number"
    monkeypatch.setenv("RL_LENS_ENABLED", "false")
    assert numeric("still not a number") == "still not a number"
    assert records(tmp_path) == []
    assert any("not a named parameter" in str(warning.message) for warning in recwarn)
    assert any("generator functions" in str(warning.message) for warning in recwarn)
    assert any("must be an int" in str(warning.message) for warning in recwarn)


def test_batch_id_failure_runs_business_once_and_preserves_its_exception(monkeypatch, recwarn):
    from rl_lens import api

    def unavailable():
        raise OSError("random source unavailable")

    monkeypatch.setattr(api.uuid, "uuid4", unavailable)
    calls = []
    with tracer.rollout_generate() as observation:
        calls.append("success")
        assert observation.span is None
        assert observation.headers() == {}
    failure = ValueError("business failure")
    with pytest.raises(ValueError) as caught:
        with tracer.rollout_generate():
            calls.append("failure")
            raise failure
    assert caught.value is failure
    assert calls == ["success", "failure"]
    assert current_stage() is None
    assert any("batch ID unavailable: random source unavailable" in str(warning.message) for warning in recwarn)


@pytest.mark.parametrize(
    "create,error",
    [
        (partial(tracer.log_probs, "unknown"), KeyError),
        (partial(tracer.actor_train, attributes=1), TypeError),
        (partial(tracer.span, "custom", unsupported=True), TypeError),
    ],
)
def test_tracer_invalid_arguments_raise(create, error):
    with pytest.raises(error):
        create()


@pytest.mark.parametrize("fail", [False, True])
def test_stage_can_restore_context_before_manual_end(tmp_path, fail):
    failure = ValueError("business failed")
    with stage("parent") as parent:
        try:
            with tracer.advantage_compute(end_on_exit=False) as span:
                assert current_stage() is span
                end_time = span.freeze_end()
                if fail:
                    raise failure
        except ValueError as caught:
            assert caught is failure
        assert current_stage() is parent
        assert span.span.is_recording()
        assert span.span.status.status_code.name == ("ERROR" if fail else "UNSET")
        assert records(tmp_path) == []
        span.data("rl.advantage.results", [{"sample_index": "1", "mean": 0.5}])
        span.end()
        span.end()
    assert current_stage() is None
    emitted = records(tmp_path)
    assert len(emitted) == 2
    result = next(row for row in emitted if row["name"] == "rl.advantage.compute")
    assert int(result["endTimeUnixNano"]) == end_time
    assert json.loads(attributes(result)["rl.advantage.results"]) == [{"sample_index": "1", "mean": 0.5}]


def test_stage_as_otel_parent_restores_context_without_ending_or_marking_span(tmp_path):
    from opentelemetry.trace import get_current_span

    previous = get_current_span()
    with stage("outer") as outer, outer.as_otel_parent():
        assert get_current_span() is outer.span
        with stage("inner") as inner:
            with pytest.raises(ValueError, match="business error"), inner.as_otel_parent():
                assert get_current_span() is inner.span
                with stage("disabled", active=False).as_otel_parent():
                    assert get_current_span() is inner.span
                raise ValueError("business error")
            assert get_current_span() is outer.span
            assert inner.span.is_recording()
    assert get_current_span() is previous
    (inner_record,) = [span for span in records(tmp_path) if span["name"] == "inner"]
    assert inner_record.get("status", {}).get("code", 0) == 0
    assert not inner_record.get("events")


def test_stage_restores_context_when_end_raises(monkeypatch):
    observation = stage("failure", active=False)
    failure = OSError("span end unavailable")

    def broken_end(*args, **kwargs):
        raise failure

    monkeypatch.setattr(observation, "end", broken_end)
    with stage("parent", active=False) as parent:
        with pytest.raises(OSError) as caught:
            with observation:
                pass
        assert caught.value is failure
        assert current_stage() is parent
    assert current_stage() is None


@pytest.mark.parametrize("phase", ["create", "enter", "exit"])
def test_traced_observer_failures_never_retry_or_suppress_business(phase, recwarn):
    calls = []
    failures = []

    class Observer:
        def __enter__(self):
            if phase == "enter":
                raise OSError("enter failed")
            return self

        def __exit__(self, exc_type, error, traceback):
            failures.append(error)
            if phase == "exit":
                raise OSError("exit failed")
            return True  # Even an observer asking to suppress must not swallow business errors.

    def factory(**options):
        if phase == "create":
            raise OSError("create failed")
        return Observer()

    @traced(factory, step="rollout_id")
    def business(rollout_id, error=None):
        calls.append(rollout_id)
        if error is not None:
            raise error
        return rollout_id

    assert business(1) == 1
    failure = ValueError("business failure")
    with pytest.raises(ValueError) as caught:
        business(2, failure)
    assert caught.value is failure
    assert calls == [1, 2]
    assert any(f"{phase} failed" in str(warning.message) for warning in recwarn)


def test_traced_external_cancellation_survives_observer_cleanup_failure(recwarn):
    calls = []
    cancellation = []
    observed_errors = []

    class Observer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, error, traceback):
            observed_errors.append(error)
            raise OSError("cleanup unavailable")

    async def scenario():
        started = asyncio.Event()

        @traced(lambda **options: Observer(), step="rollout_id")
        async def business(rollout_id):
            calls.append(rollout_id)
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as error:
                cancellation.append(error)
                raise

        task = asyncio.create_task(business(3))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel("requested by caller")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value is cancellation[0]
        assert observed_errors == cancellation
        assert task.cancelled()

    asyncio.run(scenario())
    assert calls == [3]
    assert any("cleanup unavailable" in str(warning.message) for warning in recwarn)


def test_traced_async_preparation_failure_still_executes_and_propagates_business_error(recwarn):
    calls = []
    failure = RuntimeError("async business failure")

    def broken_factory(**kwargs):
        raise OSError("factory unavailable")

    @traced(broken_factory, step="rollout_id")
    async def business(rollout_id, error=None):
        calls.append(rollout_id)
        await asyncio.sleep(0)
        if error is not None:
            raise error
        return rollout_id

    async def scenario():
        assert await business(1) == 1
        with pytest.raises(RuntimeError) as caught:
            await business(2, failure)
        assert caught.value is failure

    asyncio.run(scenario())
    assert calls == [1, 2]
    assert any("factory unavailable" in str(warning.message) for warning in recwarn)


def test_duplicate_stage_entry_does_not_mask_business_failure():
    observation = stage("reentered", active=False)
    failure = ValueError("business failure")
    with pytest.raises(ValueError) as caught:
        with observation:
            with observation:
                raise failure
    assert caught.value is failure
    assert current_stage() is None


def test_broken_diagnostic_warning_does_not_block_business(monkeypatch):
    import warnings

    def broken_warning(*args, **kwargs):
        raise OSError("warning unavailable")

    monkeypatch.setattr(warnings, "warn", broken_warning)

    @traced("business", step="missing")
    def business():
        return 5

    assert business() == 5


def test_stage_context_activation_failure_is_reported(monkeypatch, recwarn):
    current = sdk_tracing._CURRENT

    class BrokenContext:
        def get(self):
            return current.get()

        def set(self, value):
            raise OSError("context activation unavailable")

    monkeypatch.setattr(sdk_tracing, "_CURRENT", BrokenContext())
    with stage("enter failure"):
        pass
    assert current_stage() is None
    assert any("context activation unavailable" in str(warning.message) for warning in recwarn)


def test_span_backend_failures_preserve_existing_error_boundaries(recwarn):
    class BrokenSpan:
        @property
        def attributes(self):
            raise OSError("attributes unavailable")

        def get_span_context(self):
            raise OSError("context unavailable")

        def set_attribute(self, *args):
            raise OSError("attribute write unavailable")

        def add_link(self, *args, **kwargs):
            raise OSError("link unavailable")

        def set_status(self, *args):
            raise OSError("status unavailable")

        def end(self, **kwargs):
            raise OSError("export unavailable")

    observation = sdk_tracing.Stage("broken", active=False)
    observation.span = BrokenSpan()
    assert observation.headers() == {}
    assert observation.context() is None
    with pytest.raises(OSError, match="attributes unavailable"):
        observation.child_attributes()
    observation.set("key", "value")
    observation.data("payload", {"key": "value"})
    with pytest.raises(OSError, match="link unavailable"):
        observation.add_link({"trace_id": "1" * 32, "span_id": "2" * 16, "trace_flags": 1})
    failure = ValueError("business failure")
    with pytest.raises(ValueError) as caught:
        with observation:
            raise failure
    assert caught.value is failure
    assert current_stage() is None
    assert any("export unavailable" in str(warning.message) for warning in recwarn)


@pytest.mark.parametrize(
    "create,options,expected",
    [
        (
            tracer.rollout_sample,
            dict(sample_index=0, group_index=2, session_id="s", group_id="g", type="agentic", purpose="training"),
            {
                "rl.sample.index": 0,
                "rl.group.index": 2,
                "rl.session.id": "s",
                "rl.group.id": "g",
                "rl.sample.generate.type": "agentic",
                "rl.purpose": "training",
            },
        ),
        (
            tracer.reward_batch,
            dict(reward_name="math", reward_type="rule"),
            {"rl.reward.name": "math", "rl.reward.type": "rule"},
        ),
        (
            tracer.reward_score,
            dict(reward_name="judge", reward_type="model"),
            {"rl.reward.name": "judge", "rl.reward.type": "model"},
        ),
        (tracer.advantage_compute, dict(estimator="grpo"), {"rl.advantage.estimator": "grpo"}),
        (partial(tracer.train, "critic"), dict(algorithm="ppo"), {"rl.algorithm.name": "ppo"}),
        (tracer.actor_train, dict(algorithm="grpo"), {"rl.algorithm.name": "grpo"}),
        (tracer.actor_publish_weights, dict(transfer_id="w1"), {"rl.weight.transfer.id": "w1"}),
        (
            tracer.rollout_load_weights,
            dict(transfer_id="w1", target_id="engine1"),
            {"rl.weight.transfer.id": "w1", "rl.weight.target.id": "engine1"},
        ),
        (tracer.data_filter, dict(filter_name="length"), {"rl.filter.name": "length"}),
        (
            tracer.data_transfer,
            dict(target="actor", target_step_id="2"),
            {"rl.transfer.target": "actor", "rl.transfer.target.step_id": "2"},
        ),
        (
            tracer.agent_run,
            dict(agent_name="agent", session_id="session", group_id="g"),
            {"rl.agent.name": "agent", "rl.session.id": "session", "rl.group.id": "g"},
        ),
        (partial(tracer.service_operation, "start"), dict(service_role="rollout"), {"rl.service.role": "rollout"}),
    ],
)
def test_rltracer_helpers_preserve_semantic_parameters(tmp_path, create, options, expected):
    with create(**options, batch_id="batch", model_version="v1", step=3, inherit_step=True) as operation:
        assert operation.span is not None
    (row,) = records(tmp_path)
    assert (
        attributes(row).items()
        >= {
            **expected,
            "rl.batch.id": "batch",
            "rl.model.version": "v1",
            "rl.step.id": 3,
        }.items()
    )


def test_member_semantic_parameters_and_attributes_override_parent_defaults(tmp_path):
    with tracer.reward_batch(reward_name="parent", reward_type="rule") as batch:
        with tracer.reward_score(
            parent=batch, reward_name="child", reward_type="model", attributes={"rl.reward.type": "custom"}
        ):
            pass
    rows = {row["name"]: row for row in records(tmp_path)}
    assert attributes(rows["rl.reward.score"])["rl.reward.name"] == "child"
    assert attributes(rows["rl.reward.score"])["rl.reward.type"] == "custom"


@pytest.mark.parametrize(
    "create", [tracer.data_filter, tracer.data_transfer, tracer.reward_score, tracer.advantage_compute]
)
def test_operation_inherits_parent_attributes_and_preserves_overrides(create):
    with (
        iteration_context(9),
        tracer.rollout_generate(
            step=3,
            purpose="evaluation",
            batch_id="parent",
            model_name="policy",
            attributes={"rl.reward.name": "parent", "rl.reward.type": "rule"},
        ),
    ):
        with create() as span:
            assert span.span.attributes["rl.step.id"] == 3
            assert span.span.attributes["rl.purpose"] == "evaluation"
            assert "rl.batch.id" not in span.span.attributes
            assert "rl.model.name" not in span.span.attributes
            assert "rl.reward.name" not in span.span.attributes
            assert "rl.reward.type" not in span.span.attributes
        with create(step=0, purpose="training") as span:
            assert span.span.attributes["rl.step.id"] == 0
            assert span.span.attributes["rl.purpose"] == "training"
        with create(attributes={"rl.step.id": 2, "rl.purpose": "custom"}) as span:
            assert span.span.attributes["rl.step.id"] == 2
            assert span.span.attributes["rl.purpose"] == "custom"
        with create(inherit_step=False) as span:
            assert "rl.step.id" not in span.span.attributes
            assert span.span.attributes["rl.purpose"] == "evaluation"


@pytest.mark.parametrize("create,expected_side", [(tracer.weight_sync, None), (tracer.advantage_compute, "training")])
def test_operations_inherit_parent_step_without_copying_rank_metadata(create, expected_side):
    with (
        iteration_context(9),
        tracer.train_rank(
            "actor",
            step=3,
            attributes={"rl.parallel.global.rank": 2},
            backend_name="megatron",
            execution_side="training",
        ) as parent,
    ):
        with create() as outer:
            assert outer.span.attributes["rl.step.id"] == 3
            assert outer.span.parent.span_id == parent.span.get_span_context().span_id
            assert outer.span.attributes.get("rl.execution.side") == expected_side
            for name in ("rl.parallel.global.rank", "rl.backend.name"):
                assert name not in outer.span.attributes
            with create() as inner:
                assert inner.span.attributes["rl.step.id"] == 3
                assert inner.span.attributes.get("rl.execution.side") == expected_side
                assert inner.span.parent.span_id == outer.span.get_span_context().span_id
        with create(step=0, execution_side="rollout") as explicit:
            assert explicit.span.attributes["rl.step.id"] == 0
            assert explicit.span.attributes["rl.execution.side"] == "rollout"
        with create(inherit_step=False) as excluded:
            assert "rl.step.id" not in excluded.span.attributes


def test_operation_attribute_inheritance_uses_selected_parent():
    with stage(
        "source",
        step=2,
        attributes={"rl.purpose": "evaluation", "custom.category": "distillation", "custom.tag": "selected"},
    ) as source:
        pass
    with tracer.rollout_generate(step=7, purpose="training") as local:
        with tracer.data_filter(parent=source) as span:
            assert span.span.attributes["rl.step.id"] == 2
            assert span.span.attributes["rl.purpose"] == "evaluation"
        with tracer.data_filter(parent_headers=source.headers()) as span:
            assert "rl.step.id" not in span.span.attributes
            assert "rl.purpose" not in span.span.attributes
            assert span.span.parent.span_id == source.span.get_span_context().span_id
        with tracer.data_filter(parent=local, parent_headers=source.headers()) as span:
            assert span.span.attributes["rl.step.id"] == 7
            assert span.span.attributes["rl.purpose"] == "training"
            assert span.span.parent.span_id == source.span.get_span_context().span_id
        with tracer.data_filter(parent=None) as span:
            assert "rl.step.id" not in span.span.attributes
            assert "rl.purpose" not in span.span.attributes
        with tracer.actor_log_probs(
            parent=source, inherit_attributes=("custom.tag", "custom.category", "missing")
        ) as span:
            assert span.span.attributes["custom.tag"] == "selected"
            assert span.span.attributes["custom.category"] == "distillation"
            assert "rl.purpose" not in span.span.attributes
            assert "missing" not in span.span.attributes


def test_stage_ignores_nested_and_later_entries(tmp_path):
    with stage("parent") as parent:
        observation = stage("once")
        with observation:
            with observation:
                assert current_stage() is observation
            assert current_stage() is observation
            assert observation.span.is_recording()
            with stage("other") as other:
                with observation:
                    assert current_stage() is other
                assert current_stage() is other
            assert current_stage() is observation
            assert observation.span.is_recording()
        assert current_stage() is parent
        assert not observation.span.is_recording()
        with observation:
            assert current_stage() is parent
        assert current_stage() is parent
    assert current_stage() is None
    assert {row["name"] for row in records(tmp_path)} == {"parent", "once", "other"}


def test_stage_lifetimes_do_not_accumulate_context_bindings():
    with stage("warm", active=False):
        pass
    bindings = len(copy_context())
    for _ in range(1000):
        with stage("disabled", active=False):
            pass
    assert len(copy_context()) == bindings


@pytest.mark.parametrize("asynchronous", [False, True])
def test_traced_extracts_remote_parent_headers(tmp_path, asynchronous):
    assert current_headers() == {}
    with stage("remote") as remote_span:
        headers = current_headers()
    result = object()

    def execute(rollout_id=3, *, trace_headers=None):
        assert current_stage().span.attributes["rl.step.id"] == rollout_id
        return result

    async def async_execute(rollout_id=3, *, trace_headers=None):
        return execute(rollout_id, trace_headers=trace_headers)

    observed = traced(tracer.rollout_generate, step="rollout_id", parent_headers="trace_headers")(
        async_execute if asynchronous else execute
    )
    with stage("local") as local_span:
        call = observed(trace_headers=headers)
        assert (asyncio.run(call) if asynchronous else call) is result
        assert current_stage() is local_span
    row = next(row for row in records(tmp_path) if row["name"] == "rl.rollout.generate")
    assert row["traceId"] == remote_span.context()["trace_id"]
    assert row["parentSpanId"] == remote_span.context()["span_id"]
    assert headers == remote_span.headers()
    assert current_headers() == {}


@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_same_name_stage_can_collapse_without_owning_parent(tmp_path, collapse, fail):
    failure = ValueError("inner failed")
    with tracer.weight_sync() as parent:
        try:
            with tracer.weight_sync(collapse_same_name=collapse) as span:
                assert current_stage() is (parent if collapse else span)
                assert (span.span is None) is collapse
                span.set("inner.only", True)
                with stage("child") as child:
                    child_parent = parent if collapse else span
                    assert child.span.parent.span_id == child_parent.span.get_span_context().span_id
                if fail:
                    raise failure
        except ValueError as caught:
            assert caught is failure
        assert current_stage() is parent
        assert parent.span.is_recording()
        assert "inner.only" not in parent.span.attributes
    assert current_stage() is None
    emitted = records(tmp_path)
    assert len([row for row in emitted if row["name"] == "rl.weight.sync"]) == (1 if collapse else 2)


@pytest.mark.parametrize("parent_kind", ["root", "remote", "different"])
def test_same_name_collapse_respects_parent_boundaries(tmp_path, parent_kind):
    with stage("outer") as parent:
        options = {"parent": None} if parent_kind == "root" else {}
        if parent_kind == "remote":
            options["parent_headers"] = parent.headers()
        name = "different" if parent_kind == "different" else "outer"
        with stage(name, collapse_same_name=True, **options) as span:
            assert current_stage() is span
            assert span.span is not None
        assert current_stage() is parent
    assert len(records(tmp_path)) == 2


@pytest.mark.parametrize("asynchronous", [False, True])
def test_traced_same_name_collapse_preserves_context(tmp_path, asynchronous):
    operation = partial(tracer.weight_sync, collapse_same_name=True)

    @traced(operation)
    def inner():
        assert current_stage() is parent
        return 7

    @traced(operation)
    async def async_inner():
        await asyncio.sleep(0)
        return inner()

    with tracer.weight_sync() as parent:
        assert (asyncio.run(async_inner()) if asynchronous else inner()) == 7
        assert parent.span.is_recording()
    assert len(records(tmp_path)) == 1
