# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Function decorators sharing the existing stage factories."""

from __future__ import annotations

import inspect
import sys
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Iterator, TypeVar, cast

from ._diagnostics import report_error
from .tracing import Stage, stage


_F = TypeVar("_F", bound=Callable[..., Any])


def traced(
    operation: str | Callable[..., Stage], *, step: str | None = None, parent_headers: str | None = None
) -> Callable[[_F], _F]:
    """Trace each sync/async call with a fresh stage.

    ``step`` names a function parameter, resolved from positional arguments,
    keyword arguments or its default. ``parent_headers`` names the parameter
    carrying W3C headers from a remote caller. Pass a stage factory, not a live Stage.
    Unsupported generators or invalid tracing configuration are reported and
    left unwrapped. Observer failures never suppress business exceptions.
    """

    def decorate(function: _F) -> _F:
        try:
            if not isinstance(operation, str) and not callable(operation):
                raise TypeError("traced expects a stage name or stage factory")
            parameters = {
                key: name for key, name in (("step", step), ("parent_headers", parent_headers)) if name is not None
            }
            if any(not isinstance(name, str) for name in parameters.values()):
                raise TypeError("traced bindings must name function parameters")
            if inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function):
                raise TypeError("traced does not support generator functions")
            signature = inspect.signature(function) if parameters else None
            for option, name in parameters.items():
                parameter = signature.parameters.get(name)
                if parameter is None or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                    raise ValueError(f"traced {option} parameter {name!r} is not a named parameter")
        except Exception as error:
            report_error("traced disabled", error)
            return function

        @contextmanager
        def observation(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Iterator[None]:
            observed = None
            try:
                options: dict[str, Any] = {}
                if signature is not None:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    options = {option: bound.arguments[name] for option, name in parameters.items()}
                    if options.get("step") is not None and type(options["step"]) is not int:
                        raise TypeError(f"traced step parameter {step!r} must be an int or None")
                observed = stage(operation, **options) if isinstance(operation, str) else operation(**options)
                observed.__enter__()
            except Exception as error:
                report_error("traced observation unavailable", error)
            try:
                yield
            finally:
                if observed is not None:
                    try:
                        observed.__exit__(*sys.exc_info())
                    except Exception as error:
                        report_error("traced observation cleanup failed", error)

        if inspect.iscoroutinefunction(function):

            @wraps(function)
            async def async_call(*args: Any, **kwargs: Any) -> Any:
                with observation(args, kwargs):
                    return await function(*args, **kwargs)

            return cast(_F, async_call)

        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            with observation(args, kwargs):
                return function(*args, **kwargs)

        return cast(_F, call)

    return decorate
