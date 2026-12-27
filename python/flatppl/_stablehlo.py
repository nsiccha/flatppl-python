"""Link a FlatPPL export into a JAX program without differentiating its IR."""

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import jax
import numpy as np
from jax.core import ShapedArray
from jax.extend import core
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func
from jax.interpreters import ad, batching, mlir, xla

# JAX 0.12 leaves primitive callbacks and MLIR operation results untyped.
_call = core.Primitive("flatppl")
_call.multiple_results = True
_call.def_impl(partial(xla.apply_primitive, _call))  # pyright: ignore[reportUnknownMemberType]


@_call.def_abstract_eval  # pyright: ignore[reportUnknownMemberType]
def _abstract(*args: Any, source: str, results: tuple[Any, ...]) -> tuple[Any, ...]:
    return results


def _lower(
    ctx: mlir.LoweringRuleContext, *args: Any, source: str, results: tuple[Any, ...]
) -> Any:
    module = ctx.module_context
    name = mlir.merge_mlir_modules(
        module.module, "flatppl", ir.Module.parse(source), module.symbol_table
    )
    types = [mlir.aval_to_ir_type(module, value) for value in ctx.avals_out]
    return func.CallOp(types, name, list(args)).results  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]


mlir.register_lowering(_call, _lower)  # pyright: ignore[reportUnknownMemberType]


def execute(
    source: str, outputs: tuple[tuple[tuple[int, ...], str], ...], *args: jax.Array
) -> tuple[jax.Array, ...]:
    """Bind the physical results in query ABI order, including device status."""
    results = tuple(ShapedArray(shape, np.dtype(dtype)) for shape, dtype in outputs)
    return tuple(_call.bind(*args, source=source, results=results))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


# A directional derivative is linear in its directions. JAX can transpose
# that part using Rust's VJP without forming a dense Jacobian. Passing the
# primal arguments explicitly lets JAX differentiate the products again.
type _Arrays = tuple[jax.Array, ...]
type _Tangents = tuple[jax.Array | ad.Zero, ...]
type _Product = Callable[[_Arrays, _Arrays], _Arrays]

_product = core.Primitive("flatppl_direction")
_product.multiple_results = True


def _apply(*args: jax.Array, count: int, push: _Product, **_: Any) -> _Arrays:
    return push(args[:count], args[count:])


_product.def_impl(_apply)  # pyright: ignore[reportUnknownMemberType]


@_product.def_abstract_eval  # pyright: ignore[reportUnknownMemberType]
def _product_shape(
    *args: Any, results: tuple[ShapedArray, ...], **_: Any
) -> tuple[ShapedArray, ...]:
    return results


mlir.register_lowering(_product, mlir.lower_fun(_apply, multiple_results=True))  # pyright: ignore[reportUnknownMemberType]


def _instantiate(values: _Tangents) -> _Arrays:
    return tuple(
        cast(jax.Array, ad.instantiate_zeros(value))  # pyright: ignore[reportUnknownMemberType]
        for value in values
    )


def _transpose(
    bars: _Tangents, *args: Any, count: int, pull: _Product, **_: Any
) -> tuple[Any, ...]:
    weights = _instantiate(bars)
    cotangents = pull(args[:count], weights)
    # A partially active record also has known zero directions.
    return (
        (None,) * count
        + tuple(
            value if ad.is_undefined_primal(arg) else None  # pyright: ignore[reportUnknownMemberType]
            for arg, value in zip(args[count:], cotangents, strict=True)
        )
    )


def _jvp(
    primals: _Arrays, tangents: _Tangents, **params: Any
) -> tuple[_Arrays, _Arrays]:
    return jax.jvp(  # pyright: ignore[reportUnknownMemberType]
        partial(_apply, **params), primals, _instantiate(tangents)
    )


def _batch(
    args: _Arrays,
    dims: tuple[int | None, ...],
    *,
    count: int,
    push: _Product,
    pull: _Product,
    results: tuple[ShapedArray, ...],
) -> tuple[_Arrays, tuple[int, ...]]:
    size = next(
        arg.shape[d] for arg, d in zip(args, dims, strict=True) if d is not None
    )
    # Broadcast the directions outside the linear call. Transposition then
    # sums the contributions to shared inputs. Keep shared primal data fixed.
    directions = tuple(  # pyright: ignore[reportUnknownVariableType]
        batching.bdim_at_front(arg, d, size)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        for arg, d in zip(args[count:], dims[count:], strict=True)
    )
    axes = (dims[:count], 0)
    outputs = tuple(ShapedArray((size, *a.shape), a.dtype) for a in results)
    values = product(
        args[:count],
        directions,  # pyright: ignore[reportUnknownArgumentType]
        jax.vmap(push, axes),
        jax.vmap(pull, axes),
        outputs,
    )
    return values, (0,) * len(outputs)


ad.primitive_transposes[_product] = _transpose  # pyright: ignore[reportUnknownMemberType]
ad.primitive_jvps[_product] = _jvp  # pyright: ignore[reportUnknownMemberType]
batching.primitive_batchers[_product] = _batch


def product(
    primals: _Arrays,
    directions: _Arrays,
    push: _Product,
    pull: _Product,
    results: tuple[ShapedArray, ...],
) -> _Arrays:
    return tuple(
        _product.bind(  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            *primals,
            *directions,
            count=len(primals),
            push=push,
            pull=pull,
            results=results,
        )
    )
