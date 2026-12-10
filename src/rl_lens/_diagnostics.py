# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Observer failures must never replace application exceptions."""

from __future__ import annotations

import warnings
from functools import wraps
from typing import Callable, ParamSpec, TypeVar


_P = ParamSpec("_P")
_R = TypeVar("_R")


def report_error(message: str, error: Exception) -> None:
    try:
        warnings.warn(f"rl_lens: {message}: {error}", RuntimeWarning, stacklevel=2)
    except Exception:
        # Includes applications which configure warnings as errors.
        pass


def best_effort(function: Callable[_P, _R]) -> Callable[_P, _R | None]:
    @wraps(function)
    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R | None:
        try:
            return function(*args, **kwargs)
        except Exception as error:
            report_error(function.__name__, error)
            return None

    return call
