from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _clamp_color_output(result: Any) -> Any:
    if isinstance(result, str):
        return result
    if isinstance(result, np.ndarray):
        if result.ndim == 2 and result.shape[1] == 3 and result.dtype.kind in "fiu":
            arr = result.astype(np.float64, copy=False)
            if np.all(np.isfinite(arr)):
                return np.clip(arr, 0.0, 1.0)
        return result
    if isinstance(result, (tuple, list)) and len(result) == 3:
        if all(
            isinstance(c, (int, float, np.number))
            and not isinstance(c, bool)
            and math.isfinite(float(c))
            for c in result
        ):
            return tuple(_clamp01(float(c)) for c in result)
    return result


def install_color_bounds(
    sand3d_module: Any,
    *,
    max_functions: int = 64,
    max_evals: int = 250_000,
) -> None:
    orig_material = sand3d_module.material
    materials_mod = sand3d_module.materials
    eval_counter = [0]

    def wrap_callable(fn: Any) -> Any:
        if len(materials_mod.FUNCTIONS) >= max_functions:
            raise RuntimeError(f"material color function limit ({max_functions}) exceeded")
        materials_mod.arity(fn)

        @functools.wraps(fn)
        def bounded(*args: Any) -> Any:
            first = args[0] if args else None
            step = int(first.shape[0]) if isinstance(first, np.ndarray) and first.ndim >= 1 else 1
            eval_counter[0] += max(1, step)
            if eval_counter[0] > max_evals:
                raise RuntimeError(f"material color evaluation budget ({max_evals}) exceeded")
            return _clamp_color_output(fn(*args))

        return bounded

    @functools.wraps(orig_material)
    def bounded_material(*args: Any, **kwargs: Any) -> Any:
        arg_list = list(args)
        if len(arg_list) >= 3 and arg_list[2] is not None:
            if callable(arg_list[2]):
                arg_list[2] = wrap_callable(arg_list[2])
            else:
                arg_list[2] = _clamp_color_output(arg_list[2])
        elif "color" in kwargs and kwargs["color"] is not None:
            if callable(kwargs["color"]):
                kwargs["color"] = wrap_callable(kwargs["color"])
            else:
                kwargs["color"] = _clamp_color_output(kwargs["color"])
        return orig_material(*arg_list, **kwargs)

    sand3d_module.material = bounded_material
