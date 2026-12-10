# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Semantic operations shared by post-training frameworks."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from . import semconv
from ._diagnostics import report_error
from .tracing import _DEFAULT_PARENT, Stage, current_stage


class RLTracer:
    """A lightweight factory; providers and live spans stay in the worker.

    Methods start a span immediately. Use ``with`` for ordinary calls, or
    ``freeze_end()`` / ``end()`` when an asynchronous operation owns its
    lifetime. Parentage defaults to the current Stage; use parent=None
    for an independent operation.
    """

    def span(
        self,
        name: str,
        *,
        batch_id: str | None = None,
        batch_size: int | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        backend_name: str | None = None,
        purpose: str | None = None,
        execution_side: str | None = None,
        role: str | None = None,
        group: str | None = None,
        level: int | None = None,
        attributes: dict[str, Any] | None = None,
        **options: Any,
    ) -> Stage:
        """Escape hatch for extensions; standard fields remain optional."""
        attrs = {
            "rl.batch.id": batch_id,
            "rl.batch.size": batch_size,
            "rl.model.name": model_name,
            "rl.model.version": model_version,
            "rl.backend.name": backend_name,
            "rl.purpose": purpose,
            "rl.execution.side": execution_side,
            **(attributes or {}),
        }
        return Stage(
            name,
            role=role,
            group=group,
            level=level,
            attributes={k: v for k, v in attrs.items() if v is not None},
            **options,
        )

    def _operation(
        self,
        name: str,
        fields: dict[str, Any] | None = None,
        *,
        batch: bool = False,
        default_level: int = 1,
        inherit_attributes: Sequence[str] = (),
        **options: Any,
    ) -> Stage:
        inherited = self._parent_attributes(options, inherit_attributes) if inherit_attributes else {}
        attributes = {
            **inherited,
            **{key: value for key, value in (fields or {}).items() if value is not None},
            **(options.pop("attributes", None) or {}),
        }
        if attributes.get("rl.level") is None:
            attributes["rl.level"] = default_level
        if batch and "rl.batch.id" not in attributes and options.get("batch_id") is None:
            try:
                options["batch_id"] = uuid.uuid4().hex
            except Exception as error:
                report_error("batch ID unavailable", error)
                return Stage("rl.unavailable", active=False)
        return self.span(name, attributes=attributes, **options)

    def _parent_attributes(self, options: dict[str, Any], keys: Sequence[str] | None = None) -> dict[str, Any]:
        parent = options.get("parent", _DEFAULT_PARENT)
        if parent is _DEFAULT_PARENT:
            parent = None if options.get("parent_headers") else current_stage()
        if keys is None:
            inherited = parent.child_attributes() if parent is not None else {}
        else:
            source = parent.span.attributes if parent is not None and parent.span is not None else {}
            inherited = {key: source[key] for key in keys if key in source}
        if options.get("step") is not None or options.get("inherit_step") is False:
            inherited.pop("rl.step.id", None)
        for field in (
            "batch_id",
            "batch_size",
            "model_name",
            "model_version",
            "backend_name",
            "purpose",
            "execution_side",
        ):
            if options.get(field) is not None:
                inherited.pop("rl." + field.replace("_", "."), None)
        return inherited

    def rollout_step(self, *, step: int, **options: Any) -> Stage:
        return self._operation(semconv.ROLLOUT_STEP, step=step, **options)

    def actor_step(self, *, step: int, **options: Any) -> Stage:
        return self._operation(semconv.ACTOR_STEP, step=step, **options)

    def rollout_generate(self, *, mode: str | None = None, **options: Any) -> Stage:
        """One complete rollout invocation, including the operations it
        owns."""
        return self._operation(semconv.ROLLOUT_GENERATE, {"rl.rollout.mode": mode}, batch=True, **options)

    def rollout_sample(
        self,
        *,
        sample_index: int | None = None,
        group_index: int | None = None,
        session_id: str | None = None,
        group_id: str | None = None,
        type: str | None = None,
        purpose: str | None = None,
        **options: Any,
    ) -> Stage:
        inherited = self._parent_attributes(options)
        inherited.pop("rl.step.id", None)
        options.setdefault("inherit_step", False)
        return self._operation(
            semconv.ROLLOUT_SAMPLE,
            {
                **inherited,
                "rl.sample.index": sample_index,
                "rl.group.index": group_index,
                "rl.session.id": session_id,
                "rl.group.id": group_id,
                "rl.sample.generate.type": type,
                "rl.purpose": purpose,
                "rl.sample.timing": "operation",
            },
            default_level=3,
            **options,
        )

    def reward_batch(self, *, reward_name: str | None = None, reward_type: str | None = None, **options: Any) -> Stage:
        return self._operation(
            semconv.REWARD_BATCH,
            {"rl.reward.name": reward_name, "rl.reward.type": reward_type},
            batch=True,
            default_level=3,
            **options,
        )

    def reward_score(self, *, reward_name: str | None = None, reward_type: str | None = None, **options: Any) -> Stage:
        return self._operation(
            semconv.REWARD_SCORE,
            {"rl.reward.name": reward_name, "rl.reward.type": reward_type},
            inherit_attributes=("rl.step.id", "rl.purpose"),
            default_level=3,
            **options,
        )

    def log_probs(self, model_role: str, **options: Any) -> Stage:
        name = {
            "actor": semconv.ACTOR_LOG_PROBS,
            "reference": semconv.REFERENCE_LOG_PROBS,
            "teacher": semconv.TEACHER_LOG_PROBS,
        }[model_role]
        return self._operation(name, **options)

    def actor_log_probs(self, **options: Any) -> Stage:
        return self.log_probs("actor", **options)

    def reference_log_probs(self, **options: Any) -> Stage:
        return self.log_probs("reference", **options)

    def teacher_log_probs(self, **options: Any) -> Stage:
        return self.log_probs("teacher", **options)

    def advantage_compute(self, *, estimator: str | None = None, **options: Any) -> Stage:
        return self._operation(
            semconv.ADVANTAGE_COMPUTE,
            {"rl.advantage.estimator": estimator},
            inherit_attributes=("rl.step.id", "rl.purpose", "rl.execution.side"),
            **options,
        )

    def train(self, model_role: str, *, algorithm: str | None = None, **options: Any) -> Stage:
        name = {"actor": semconv.ACTOR_TRAIN, "critic": semconv.CRITIC_TRAIN}[model_role]
        return self._operation(name, {"rl.algorithm.name": algorithm}, **options)

    def actor_train(self, **options: Any) -> Stage:
        return self.train("actor", **options)

    def critic_train(self, **options: Any) -> Stage:
        return self.train("critic", **options)

    def train_step(self, model_role: str, **options: Any) -> Stage:
        name = {"actor": semconv.ACTOR_TRAIN_STEP, "critic": semconv.CRITIC_TRAIN_STEP}[model_role]
        return self._operation(name, **options)

    def train_rank(self, model_role: str, **options: Any) -> Stage:
        name = {"actor": semconv.ACTOR_TRAIN_RANK, "critic": semconv.CRITIC_TRAIN_RANK}[model_role]
        return self._operation(name, **options)

    def weight_sync(self, **options: Any) -> Stage:
        return self._operation(semconv.WEIGHT_SYNC, inherit_attributes=("rl.step.id",), **options)

    def actor_publish_weights(self, *, transfer_id: str | None = None, **options: Any) -> Stage:
        return self._operation(semconv.ACTOR_PUBLISH_WEIGHTS, {"rl.weight.transfer.id": transfer_id}, **options)

    def rollout_load_weights(
        self, *, transfer_id: str | None = None, target_id: str | None = None, **options: Any
    ) -> Stage:
        return self._operation(
            semconv.ROLLOUT_LOAD_WEIGHTS,
            {"rl.weight.transfer.id": transfer_id, "rl.weight.target.id": target_id},
            **options,
        )

    def data_filter(self, *, filter_name: str | None = None, **options: Any) -> Stage:
        return self._operation(
            semconv.DATA_FILTER,
            {"rl.filter.name": filter_name},
            inherit_attributes=("rl.step.id", "rl.purpose"),
            **options,
        )

    def data_transfer(self, *, target: str | None = None, target_step_id: str | None = None, **options: Any) -> Stage:
        return self._operation(
            semconv.DATA_TRANSFER,
            {"rl.transfer.target": target, "rl.transfer.target.step_id": target_step_id},
            inherit_attributes=("rl.step.id", "rl.purpose"),
            **options,
        )

    def agent_run(
        self,
        *,
        agent_name: str | None = None,
        session_id: str | None = None,
        group_id: str | None = None,
        **options: Any,
    ) -> Stage:
        return self._operation(
            semconv.AGENT_RUN,
            {"rl.agent.name": agent_name, "rl.session.id": session_id, "rl.group.id": group_id},
            default_level=3,
            **options,
        )

    def service_operation(self, operation: str, *, service_role: str | None = None, **options: Any) -> Stage:
        return self._operation(f"rl.service.{operation}", {"rl.service.role": service_role}, **options)
