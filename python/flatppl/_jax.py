"""Pack query inputs and register the JAX batching and derivative rules."""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from math import prod
from types import MappingProxyType
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray, Tracer
from jax.custom_batching import custom_vmap
from jax.custom_derivatives import SymbolicZero
from jax.experimental import checkify
from jax.typing import DTypeLike
from numpy.typing import NDArray

from ._frozen import freeze
from ._schema import Export, Schema, TensorSchema
from ._stablehlo import execute, product
from ._tables import columns as table_columns

type Axes = tuple[tuple[int | None, ...], ...]
type Batch = tuple[tuple[int, ...], Axes]
type ExportBatch = Callable[[tuple[int, ...], Axes], Export]
type Derivatives = tuple[tuple[str, tuple[str, ...]], ...]
type ExportDerivative = Callable[[Derivatives, Batch | None], Export]
type _Call = Callable[..., tuple[jax.Array, ...]]

# JAX 0.12.0.1 types its transforms with a bare Callable, and jaxlib 0.12.0.1 ships
# no stub for Device, so pyright sees Unknown at the JAX calls marked in this
# module. Retry without the ignores after each JAX bump.

# Jitted programs shared by every compiled function in the process, keyed by
# StableHLO text, batch axes, shared summary count and compiler flags. The least
# recently used program goes first. A cached program keeps the module that built it
# alive, because its batching rule exports from that module.
PROGRAM_CACHE_SIZE = 256
_OPERATION = re.compile(r'(?:= |^\s+)"?stablehlo\.([a-z_]+)', re.MULTILINE)
_programs: OrderedDict[tuple[str, Axes, int, bool, bool, bool], _Call] = OrderedDict()


def float_dtype(dtype: DTypeLike) -> str:
    dtype = jnp.dtype(dtype)
    if dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("dtype must be float32 or float64")
    if dtype == jnp.dtype("float64") and not jax.config.x64_enabled:
        raise ValueError(
            "float64 needs JAX x64: call "
            'jax.config.update("jax_enable_x64", True) before compiling'
        )
    return dtype.name


def lowering_target(target: str | None = None) -> Literal["cpu", "gpu"]:
    """Resolve the lowering profile, following the JAX backend by default."""
    if target is None:
        return "cpu" if jax.default_backend() == "cpu" else "gpu"
    if target not in ("cpu", "gpu"):
        raise ValueError('target must be "cpu", "gpu" or None')
    return target


def _leaves(schema: Schema) -> Iterator[TensorSchema]:
    if schema["kind"] == "tensor":
        yield schema
    elif schema["kind"] == "tuple":
        for item in schema["items"]:
            yield from _leaves(item)
    else:
        for item in schema["fields"]:
            yield from _leaves(item["value"])


def pack_tensor(
    value: Any, dtype_name: str, path: str, *, copy_host: bool = False
) -> jax.Array:
    """Convert a tensor without silently narrowing integers or discarding complex parts."""
    dtype = jnp.dtype(dtype_name)
    if (
        isinstance(value, jax.Array)
        and value.dtype == dtype
        and not value.weak_type
        and dtype == jax.dtypes.canonicalize_dtype(dtype)
    ):
        return value
    if dtype.kind in "iu" and not any(
        isinstance(leaf, (jax.Array, Tracer)) for leaf in jax.tree.leaves(value)
    ):
        host = np.asarray(value)
        if host.dtype.kind not in "iu":
            raise TypeError(f"{path} requires {dtype}, got {host.dtype}")
        if host.size and not np.can_cast(host.dtype, dtype, casting="safe"):
            limits = np.iinfo(dtype)
            if int(host.min()) < limits.min or int(host.max()) > limits.max:
                raise ValueError(
                    f"{path} contains integers outside the range of {dtype}"
                )
        value = host.astype(dtype, copy=False)
    supplied_dtype = getattr(value, "dtype", None)
    if supplied_dtype is not None:
        supplied = jnp.dtype(supplied_dtype)
        if (supplied.kind == "c" and dtype.kind != "c") or (
            dtype.kind not in "fc" and supplied != dtype
        ):
            raise TypeError(f"{path} requires {dtype}, got {supplied_dtype}")
    elif dtype.kind == "f" and any(
        jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(value)
    ):
        raise TypeError(f"{path} requires real values")
    if copy_host and not any(
        isinstance(leaf, (jax.Array, Tracer)) for leaf in jax.tree.leaves(value)
    ):
        value = np.array(value, copy=True)
    array = jnp.asarray(value, dtype=dtype if dtype.kind in "fc" else None)  # pyright: ignore[reportUnknownMemberType]
    if dtype.kind in "biu" and array.dtype != dtype:
        raise TypeError(f"{path} requires {dtype}, got {array.dtype}")
    return array.astype(dtype)


def _pack(
    schema: Schema,
    value: Any,
    leaves: list[jax.Array | None],
    path: str,
    *,
    copy_host: bool = False,
) -> None:
    if schema["kind"] == "tensor":
        array = pack_tensor(value, schema["dtype"], path, copy_host=copy_host)
        if array.shape != tuple(schema["shape"]):
            raise ValueError(
                f"{path} requires shape {tuple(schema['shape'])}, got {array.shape}"
            )
        leaves[schema["index"]] = array
    elif schema["kind"] == "tuple":
        components = (
            cast(Sequence[Any], value) if isinstance(value, (tuple, list)) else None
        )
        if components is None or len(components) != len(schema["items"]):
            raise TypeError(f"{path} requires {len(schema['items'])} tuple components")
        for index, (child, item) in enumerate(
            zip(schema["items"], components, strict=True)
        ):
            _pack(child, item, leaves, f"{path}[{index}]", copy_host=copy_host)
    else:
        if not isinstance(value, Mapping):
            columns = table_columns(value)
            if columns is not None:
                value = columns
        names = {item["name"] for item in schema["fields"]}
        fields = cast(
            Iterable[Any],
            value if isinstance(value, Mapping) else getattr(value, "columns", ()),
        )
        if set(fields) != names:
            raise TypeError(f"{path} requires fields {sorted(names)}")
        for item in schema["fields"]:
            name = item["name"]
            _pack(
                item["value"],
                value[name],
                leaves,
                f"{path}.{name}",
                copy_host=copy_host,
            )


def snapshot_value(schema: Schema, value: Any, path: str) -> Any:
    """Validate and bind one immutable input, copying host buffers once."""
    size = max(leaf["index"] for leaf in _leaves(schema)) + 1
    leaves: list[jax.Array | None] = [None] * size
    _pack(schema, value, leaves, path, copy_host=True)
    return _unpack(schema, cast(tuple[jax.Array, ...], tuple(leaves)))


def _unpack(schema: Schema, leaves: tuple[jax.Array, ...]) -> Any:
    if schema["kind"] == "tensor":
        return leaves[schema["index"]]
    if schema["kind"] == "tuple":
        return tuple(_unpack(item, leaves) for item in schema["items"])
    return {item["name"]: _unpack(item["value"], leaves) for item in schema["fields"]}


@custom_vmap
def _status_for_check(status: jax.Array) -> jax.Array:
    return status


@_status_for_check.def_vmap
def _batch_status_for_check(
    size: int, in_batched: tuple[bool], status: jax.Array
) -> tuple[jax.Array, bool]:
    # Checkify selects a failing lane even from an empty map. No call ran there.
    # Recurse through outer maps without combining the nonempty lanes.
    if size == 0:
        shape = status.shape[1:] if in_batched[0] else status.shape
        return jnp.zeros(shape, dtype=status.dtype), False  # pyright: ignore[reportUnknownMemberType]
    return _status_for_check(status), in_batched[0]


def _split_complex(values: Iterable[jax.Array]) -> tuple[jax.Array, ...]:
    return tuple(
        component
        for value in values
        for component in (
            (value.real, value.imag) if value.dtype.kind == "c" else (value,)
        )
    )


def _join_complex(
    values: Iterable[jax.Array], mask: tuple[bool, ...]
) -> tuple[jax.Array, ...]:
    parts = iter(values)
    return tuple(
        jax.lax.complex(next(parts), next(parts)) if is_complex else next(parts)
        for is_complex in mask
    )


def _complex_derivative_call(
    source: str, primals: tuple[jax.Array, ...], output_mask: tuple[bool, ...]
) -> _Call:
    """Keep Enzyme's transpose on real tensors, with JAX handling the complex ABI."""
    from enzyme_ad.jax import enzyme_call, hlo_call

    input_mask = tuple(value.dtype.kind == "c" for value in primals)

    def real_boundary(*components: jax.Array) -> tuple[jax.Array, ...]:
        values = _join_complex(components, input_mask)
        return _split_complex(hlo_call(*values, source=source))

    abstract: list[jax.ShapeDtypeStruct] = []
    for value in primals:
        dtype = value.dtype
        if dtype.kind == "c":
            dtype = jnp.dtype("float32" if dtype.itemsize == 8 else "float64")
            abstract.extend((jax.ShapeDtypeStruct(value.shape, dtype),) * 2)
        else:
            abstract.append(jax.ShapeDtypeStruct(value.shape, dtype))
    module = jax.jit(real_boundary).lower(*abstract).compiler_ir(dialect="stablehlo")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    pipeline = "inline,canonicalize,lower-complex-operations{concat-dimension=last},canonicalize,cse"
    message = (
        "the complex query uses operations without a real-tensor derivative lowering"
    )
    try:
        _, lowered = cast(
            tuple[str, str], enzyme_call.run_pass_pipeline([], str(module), pipeline)
        )
    except ValueError as exc:
        raise TypeError(message) from exc
    if "complex<" in lowered or "unrealized_conversion_cast" in lowered:
        raise TypeError(message)
    # The pass runner privatizes its entry for inlining. Import it as a module again.
    lowered = lowered.replace("func.func private @main(", "func.func public @main(", 1)

    def evaluate(*values: jax.Array) -> tuple[jax.Array, ...]:
        parts = hlo_call(*_split_complex(values), source=lowered)
        return _join_complex(parts, output_mask)

    return evaluate


def _execute(
    source: str, cell: Export, batch: tuple[int, ...], *args: jax.Array
) -> tuple[jax.Array, ...]:
    # The physical batch axes precede every result, including the status.
    outputs = [
        (batch + tuple(leaf["shape"]), leaf["dtype"])
        for leaf in _leaves(cell["output"])
    ]
    if status := cell.get("runtime_status"):
        outputs.append((batch, status["dtype"]))
    return execute(source, tuple(outputs), *args)


def _compiled_call(
    exported: Export,
    export_batch: ExportBatch,
    autodiff: bool,
    optimize_forward: bool,
    prepared_count: int,
    gpu: bool,
) -> _Call:
    input_sizes = {
        leaf["index"]: prod(leaf["shape"])
        for item in exported["inputs"]
        for leaf in _leaves(item["value"])
    }

    def specialize(shape: tuple[int, ...], input_axes: Axes) -> _Call:
        specialization = exported if not shape else export_batch(shape, input_axes)
        source = specialization["stablehlo"]
        # An explicit score may have the same source and allow its summary
        # arguments to be mapped. A fixed-data score shares them across cells.
        key = (source, input_axes, prepared_count, autodiff, optimize_forward, gpu)
        cached = _programs.get(key)
        if cached is not None:
            _programs.move_to_end(key)
            return cached
        has_complex = "complex<" in source
        gpu_loop = gpu and "stablehlo.while" in source

        @jax.jit  # pyright: ignore[reportUnknownMemberType]
        def raw(*args: jax.Array) -> tuple[jax.Array, ...]:
            # A sensitivity-controlled ODE uses Enzyme inside the solve even
            # when the caller has disabled differentiation of the query.
            if not autodiff and "enzyme.fwddiff" not in source:
                return _execute(source, exported, shape, *args)
            from enzyme_ad.jax import hlo_call

            return tuple(hlo_call(*args, source=source))

        forward = raw
        # Enzyme's optional loop optimizer does not preserve all counter types.
        if optimize_forward and "stablehlo.while" not in source:
            from enzyme_ad.jax import hlo_call, optimization_passes

            passes = optimization_passes(enable_loop_raising_passes=False)

            @jax.jit  # pyright: ignore[reportUnknownMemberType]
            def forward(*args: jax.Array) -> tuple[jax.Array, ...]:
                return tuple(hlo_call(*args, source=source, passes=passes))

        mapped = custom_vmap(forward)

        @mapped.def_vmap
        def batch(
            size: int, in_batched: tuple[bool, ...], *args: jax.Array
        ) -> tuple[tuple[jax.Array, ...], tuple[bool, ...]]:
            axes = tuple(
                (
                    0 if mapped else None,
                    *(None if axis is None else axis + int(mapped) for axis in old),
                )
                for mapped, old in zip(in_batched, input_axes, strict=True)
            )
            # JAX maps the outer result mask over the batched return values.
            result = specialize((size, *shape), axes)(None, *args)
            return result, tuple(True for _ in result)

        call = jax.custom_jvp(mapped)
        real_boundary: _Call | None = None

        @partial(call.defjvp, symbolic_zeros=True)
        def derivative(
            primals: tuple[jax.Array, ...], tangents: tuple[Any, ...]
        ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array | NDArray[np.void], ...]]:
            nonlocal real_boundary
            if not autodiff:
                raise TypeError("query was compiled with autodiff=False")
            evaluate = raw
            if has_complex:
                if real_boundary is None:
                    output_mask = tuple(
                        leaf["dtype"] in ("complex64", "complex128")
                        for leaf in _leaves(specialization["output"])
                    )
                    if specialization.get("runtime_status") is not None:
                        output_mask += (False,)
                    real_boundary = _complex_derivative_call(
                        source, primals, output_mask
                    )
                evaluate = real_boundary
            active = tuple(
                i
                for i, tangent in enumerate(tangents)
                if not isinstance(tangent, SymbolicZero)
            )

            def differentiate(*values: jax.Array) -> tuple[jax.Array, ...]:
                args = list(primals)
                for i, value in zip(active, values, strict=True):
                    args[i] = value
                return evaluate(*args)  # pyright: ignore[reportUnknownVariableType]

            directions = tuple(tangents[i] for i in active)
            if gpu_loop:
                # Packing reductions from a loop beside a vector can serialize
                # their work in one GPU block. Straight-line kernels fuse well.
                sizes = [input_sizes[i] for i in active if i in input_sizes]
                if 1 in sizes and max(sizes) >= 32:
                    directions = jax.lax.optimization_barrier(directions)  # pyright: ignore[reportUnknownMemberType]
            outputs, derivatives = jax.jvp(  # pyright: ignore[reportUnknownMemberType]
                differentiate,
                tuple(primals[i] for i in active),
                directions,
            )
            # Discrete results, including device status, have no tangent space.
            # Enzyme returns integer zeros; JAX custom JVPs require float0.
            return outputs, tuple(
                derivative
                if jnp.issubdtype(output.dtype, jnp.inexact)
                else np.zeros(output.shape, dtype=jax.dtypes.float0)
                for output, derivative in zip(outputs, derivatives, strict=True)
            )

        def evaluate(
            status_index: int | None, *args: jax.Array
        ) -> tuple[jax.Array, ...]:
            values = call(*args)
            return (
                values
                if status_index is None
                else _mask_parameters(values, status_index)
            )

        program: _Call = jax.jit(evaluate, static_argnums=0)  # pyright: ignore[reportUnknownMemberType]
        _programs[key] = program
        if len(_programs) > PROGRAM_CACHE_SIZE:
            _programs.popitem(last=False)
        return program

    return specialize((), ((),) * (len(input_sizes) + prepared_count))


def _source_ad(
    forward: _Call,
    exported: Export,
    export_derivative: ExportDerivative,
    nan_index: int | None,
    prepared_count: int,
    gpu: bool,
    steps: Derivatives = (),
) -> _Call:
    """Differentiate the live query, reusing its fixed inputs and status."""
    call = jax.custom_jvp(partial(forward, nan_index))
    outputs = tuple(_leaves(exported["output"]))
    primal_status = exported.get("runtime_status")

    def continuous(field: TensorSchema) -> bool:
        return np.dtype(field["dtype"]).kind in "fc"

    active_outputs = tuple(x for x in outputs if continuous(x))
    n_inputs = sum(1 for field in exported["inputs"] for _ in _leaves(field["value"]))

    # JAX types both halves alike, but its status tangent is a NumPy float0.
    @partial(call.defjvp, symbolic_zeros=True)  # pyright: ignore[reportArgumentType]
    def derivative(
        primals: tuple[jax.Array, ...], tangents: tuple[Any, ...]
    ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array | NDArray[np.void], ...]]:
        names: list[str] = []
        indices: list[int] = []
        for item in exported["inputs"]:
            leaves = tuple(_leaves(item["value"]))
            if all(isinstance(tangents[x["index"]], SymbolicZero) for x in leaves):
                continue
            active = [x["index"] for x in leaves if continuous(x)]
            if active:
                names.append(item["name"])
                indices.extend(active)

        def evaluate(
            mode: str, args: tuple[jax.Array, ...], directions: tuple[jax.Array, ...]
        ) -> tuple[jax.Array, ...]:
            path = (*steps, (mode, tuple(names)))
            joint = export_derivative(path, None)

            def batch(shape: tuple[int, ...], axes: Axes) -> Export:
                return export_derivative(path, (shape, axes))

            program = _compiled_call(joint, batch, False, False, prepared_count, gpu)
            status = joint.get("runtime_status")
            mask = status["index"] if nan_index is not None and status else None
            evaluate_joint = _source_ad(
                program,
                joint,
                export_derivative,
                mask,
                prepared_count,
                gpu,
                path,
            )
            # Product inputs precede any shared summaries in the physical ABI.
            values = evaluate_joint(*args[:n_inputs], *directions, *args[n_inputs:])
            if mode != "gradient" or not primal_status:
                return values
            codes = set(primal_status.get("codes", ()))
            if status and codes.issubset(status.get("codes", ())):
                return values
            # The joint export can prove a bound that the primal checks at
            # runtime. Read only the primal's discrete status before masking.
            primal = forward(None, *jax.lax.stop_gradient(args))
            code = primal[primal_status["index"]]
            if status:
                code = jnp.where(values[-1] != 0, values[-1], code)
                values = values[:-1]
            values = (*values, code)
            if nan_index is not None:
                return _mask_parameters(values, len(values) - 1)
            return values

        # Scalar scores share the primal computation with the gradient.
        # JAX transposes just the inner product.
        if (
            exported["output"]["kind"] == "tensor"
            and np.dtype(outputs[0]["dtype"]).kind == "f"
            and not outputs[0]["shape"]
            and names
        ):
            values = evaluate("gradient", primals, ())
            tangent = jnp.zeros_like(values[0])  # pyright: ignore[reportUnknownMemberType]
            for i, grad in zip(indices, values[1 : 1 + len(indices)], strict=True):
                direction = tangents[i]
                if not isinstance(direction, SymbolicZero):
                    tangent = tangent + jnp.sum((grad.conj() * direction).real)
            if not primal_status:
                return (values[0],), (tangent,)
            if len(values) != 2 + len(indices):
                raise TypeError("source AD lost the query runtime status")
            code = values[-1]
            return (values[0], code), (
                tangent,
                np.zeros(code.shape, dtype=jax.dtypes.float0),
            )

        def push(
            args: tuple[jax.Array, ...], directions: tuple[jax.Array, ...]
        ) -> tuple[jax.Array, ...]:
            return evaluate("jvp", args, directions)[
                len(outputs) : len(outputs) + len(active_outputs)
            ]

        def pull(
            args: tuple[jax.Array, ...], weights: tuple[jax.Array, ...]
        ) -> tuple[jax.Array, ...]:
            # Rust uses Re(conj(bar) * dx), JAX uses Re(bar * dx).
            bars = tuple(x.conj() for x in weights)
            result = evaluate("vjp", args, bars)
            return tuple(
                x.conj() for x in result[len(outputs) : len(outputs) + len(indices)]
            )

        values = call(*primals)
        directions = tuple(
            jnp.zeros_like(primals[i])  # pyright: ignore[reportUnknownMemberType]
            if isinstance(tangents[i], SymbolicZero)
            else tangents[i]
            for i in indices
        )
        shapes = tuple(
            ShapedArray(tuple(x["shape"]), np.dtype(x["dtype"])) for x in active_outputs
        )
        products = iter(
            product(primals, directions, push, pull, shapes) if names and shapes else ()
        )
        return values, tuple(
            (next(products) if names else jnp.zeros_like(value))  # pyright: ignore[reportUnknownMemberType]
            if jnp.issubdtype(value.dtype, jnp.inexact)
            else np.zeros(value.shape, dtype=jax.dtypes.float0)
            for value in values
        )

    return call


def run_preparation(preparation: Export) -> tuple[jax.Array, ...] | None:
    """Execute the zero-input program and return its summaries on the device."""

    @jax.jit  # pyright: ignore[reportUnknownMemberType]
    def run() -> tuple[jax.Array, ...]:
        return _execute(preparation["stablehlo"], preparation, ())

    results = cast(tuple[jax.Array, ...], run())
    if (status := preparation.get("runtime_status")) and int(
        jax.device_get(results[status["index"]])
    ):
        return None
    return tuple(results[leaf["index"]] for leaf in _leaves(preparation["output"]))


#: Device status for a distribution parameter outside its declared value set.
PARAMETER_OUTSIDE_SET = 9


def _nan_where(invalid: jax.Array, leaf: jax.Array) -> jax.Array:
    """``leaf`` with NaN in the calls ``invalid`` marks; other kinds unchanged."""
    if not jnp.issubdtype(leaf.dtype, jnp.inexact):
        return leaf
    mask = jnp.reshape(invalid, invalid.shape + (1,) * (leaf.ndim - invalid.ndim))
    return jnp.where(mask, jnp.nan, leaf)


def _mask_parameters(
    values: tuple[jax.Array, ...], status_index: int
) -> tuple[jax.Array, ...]:
    invalid = values[status_index] == PARAMETER_OUTSIDE_SET
    return tuple(
        jnp.where(invalid, 0, value)
        if i == status_index
        else _nan_where(invalid, value)
        for i, value in enumerate(values)
    )


def _check_status(error: jax.Array) -> None:
    checkify.check(jnp.all(error != 1), "FlatPPL index out of range")  # pyright: ignore[reportUnknownMemberType]
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 2),
        "FlatPPL integer conversion exceeds the target width",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 3), "FlatPPL quantile probability must be in [0, 1]"
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 4),
        "FlatPPL linear solve requires a nonsingular matrix",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 5), "FlatPPL uniform variate must be in [0, 1]"
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 6), "FlatPPL RNG seed is outside its valid range"
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 7),
        "FlatPPL categorical probabilities need finite, nonnegative values "
        "with a positive total",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 8), "FlatPPL bin edges must be strictly increasing"
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != PARAMETER_OUTSIDE_SET),
        "FlatPPL distribution parameter is outside its declared value set",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 10), "FlatPPL numerical algorithm did not converge"
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 11),
        "FlatPPL eigenvalue extrema require a nonempty real spectrum",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all(error != 12),
        "FlatPPL numeric function arguments are outside their declared domain",
    )
    checkify.check(  # pyright: ignore[reportUnknownMemberType]
        jnp.all((error >= 0) & (error <= 12)),
        "Unknown FlatPPL runtime error",
    )


@dataclass(frozen=True, eq=False, init=False)
class CompiledFunction:
    """A compiled query as a JAX function.

    :meth:`flatppl.Module.compile` returns instances. Calls take the query's inputs
    and return its outputs as described in :doc:`/values`. The function works
    under ``jax.jit``, ``jax.grad``, ``jax.vmap`` and sharding; see
    :doc:`/jax`. Queries with runtime checks other than parameter value sets
    require ``checkify.checkify`` around the staged computation before
    ``jax.jit``, as does ``checks="raise"``.

    Attributes:
        stablehlo: The emitted StableHLO text of the unbatched query.
        preparation_stablehlo: The zero-input program used to prepare fixed
            data, or ``None`` when the query scores directly.
        schema: A read-only description of the interface with the keys
            ``entry_point``, ``inputs`` (entries with ``name`` and ``value``),
            ``output``, ``multiple_outputs`` and ``output_names``. Each value
            schema has a ``kind`` of ``tensor`` (with ``index``, ``dtype``,
            ``shape`` and ``value_type``), ``record`` or ``table`` (with
            ``fields``, and ``rows`` for a table), or ``tuple`` (with
            ``items``).
    """

    stablehlo: str
    preparation_stablehlo: str | None
    schema: Mapping[str, Any]
    _call: _Call = field(repr=False)
    _input_count: int = field(repr=False)
    _requires_x64: bool = field(repr=False)
    _gradient: bool = field(repr=False)
    _check_index: int | None = field(repr=False)
    _summaries: tuple[jax.Array, ...] = field(repr=False)

    def __init__(
        self,
        exported: Export,
        *,
        autodiff: bool,
        export_batch: ExportBatch,
        export_derivative: ExportDerivative | None = None,
        target: Literal["cpu", "gpu"] = "cpu",
        summaries: tuple[jax.Array, ...] = (),
        optimize_forward: bool = False,
        gradient: bool = False,
        checks: Literal["nan", "raise"] = "nan",
    ) -> None:
        if checks not in ("nan", "raise"):
            raise ValueError('checks must be "nan" or "raise"')
        if exported["entry_point"] != "main":
            raise ValueError("JAX requires an export with entry point main")
        source = exported["stablehlo"]
        preparation = exported.get("preparation")
        schema = freeze(
            {k: v for k, v in exported.items() if k not in ("stablehlo", "preparation")}
        )
        inputs = [
            leaf for item in exported["inputs"] for leaf in _leaves(item["value"])
        ]
        outputs = tuple(_leaves(exported["output"]))
        prepared = () if preparation is None else tuple(_leaves(preparation["output"]))
        requires_x64 = any(
            leaf["dtype"] in ("float64", "complex128", "int64", "uint64")
            for leaf in (*inputs, *outputs, *prepared)
        )
        if requires_x64 and not jax.config.x64_enabled:
            raise ValueError(
                "enable JAX x64 to represent this query's 64-bit ABI values"
            )

        call = _compiled_call(
            exported,
            export_batch,
            autodiff,
            optimize_forward,
            len(summaries),
            target == "gpu",
        )
        nan_index = check_index = None
        if status := exported.get("runtime_status"):
            codes = set(status.get("codes", range(1, 10)))
            if checks == "nan" and PARAMETER_OUTSIDE_SET in codes:
                nan_index = status["index"]
                codes.remove(PARAMETER_OUTSIDE_SET)
            if codes:
                check_index = status["index"]

        object.__setattr__(self, "stablehlo", source)
        object.__setattr__(
            self,
            "preparation_stablehlo",
            None if preparation is None else preparation["stablehlo"],
        )
        object.__setattr__(self, "schema", schema)
        if export_derivative is not None:
            evaluate = _source_ad(
                call,
                exported,
                export_derivative,
                nan_index,
                len(summaries),
                target == "gpu",
            )
        else:
            evaluate = partial(call, nan_index)
        object.__setattr__(self, "_call", evaluate)
        object.__setattr__(self, "_input_count", len(inputs))
        object.__setattr__(self, "_requires_x64", requires_x64)
        object.__setattr__(self, "_gradient", gradient)
        object.__setattr__(self, "_check_index", check_index)
        object.__setattr__(self, "_summaries", summaries)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the query.

        Args:
            *args: Inputs in declared order.
            **kwargs: Inputs by name, after the positional ones.

        Returns:
            An array, or a dict or tuple of arrays, as the query's outputs
            declare. A query built with ``gradient=True`` returns
            ``(outputs, jacobian)`` instead, with the Jacobian of the outputs
            with respect to the first input.

        Raises:
            TypeError: An input is missing, repeated or unknown, a record or
                table has other fields, or a value has the wrong element type.
            ValueError: An array has the wrong shape, an integer does not fit
                its type, or the query needs JAX x64.
        """
        if self._requires_x64 and not jax.config.x64_enabled:
            raise ValueError("this compiled query requires JAX x64")
        fields = self.schema["inputs"]
        if len(args) > len(fields):
            raise TypeError(
                f"expected {len(fields)} inputs, got {len(args)} positional arguments"
            )
        names = [item["name"] for item in fields]
        values = dict(zip(names, args, strict=False))
        for name, value in kwargs.items():
            if name not in names:
                raise TypeError(f"unknown input {name!r}")
            if name in values:
                raise TypeError(f"input {name!r} was supplied twice")
            values[name] = value
        missing = [name for name in names if name not in values]
        if missing:
            raise TypeError(f"missing inputs: {', '.join(missing)}")
        if not self._gradient:
            return self._evaluate(values)
        first = names[0]

        def evaluate(value: Any) -> tuple[Any, Any]:
            outputs = self._evaluate({**values, first: value})
            return outputs, outputs

        jacobian, outputs = jax.jacrev(evaluate, has_aux=True)(values[first])  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return outputs, jacobian

    def _evaluate(self, values: Mapping[str, Any]) -> Any:
        leaves: list[jax.Array | None] = [None] * self._input_count
        for item in self.schema["inputs"]:
            _pack(item["value"], values[item["name"]], leaves, item["name"])
        result = self._call(*leaves, *self._summaries)
        if self._check_index is not None:
            _check_status(_status_for_check(result[self._check_index]))
        return _unpack(self.schema["output"], result)

    def stats(self) -> Mapping[str, int]:
        """Count the operations of the unbatched StableHLO program.

        Returns:
            The number of operations of each kind, such as ``"multiply"`` or
            ``"dot_general"``, sorted by name, and their ``"total"``.

        Example:
            >>> from flatppl import flatppl
            >>> function = flatppl('''
            ... x = elementof(reals)
            ... inputs = x
            ... outputs = 2.0 * x
            ... ''').compile()
            >>> function.stats()["multiply"]
            1
        """
        counts = Counter(_OPERATION.findall(self.stablehlo))
        return MappingProxyType(
            dict(sorted(counts.items())) | {"total": counts.total()}
        )

    def example_input(self, fill: float = 0.0) -> dict[str, Any]:
        """Build inputs of the right structure, shapes and dtypes.

        The result maps each input name to arrays filled with ``fill``, in the
        layout a call takes: records and tables as dicts, tuples as tuples.
        Use it as a starting point for a sampler, a ``jax.vmap`` template or a
        test value.

        Args:
            fill: The value of every element, cast to each element's dtype.

        Returns:
            The inputs by name, so ``function(**function.example_input())`` runs.

        Example:
            >>> from flatppl import flatppl
            >>> query = flatppl('''
            ... p = elementof(cartprod(mu = reals, x = cartpow(reals, 3)))
            ... inputs = p
            ... outputs = p.mu + sum(p.x)
            ... ''').compile()
            >>> point = query.example_input(1.0)
            >>> point["p"]["x"].shape, float(query(**point))
            ((3,), 4.0)
        """
        return {
            item["name"]: _filled(item["value"], fill) for item in self.schema["inputs"]
        }

    def __repr__(self) -> str:
        inputs = ", ".join(
            f"{item['name']}: {_describe(item['value'])}"
            for item in self.schema["inputs"]
        )
        outputs = _describe(self.schema["output"])
        if self._gradient:
            outputs = f"({outputs}, jacobian)"
        return f"<CompiledFunction ({inputs}) -> {outputs}>"


def _filled(schema: Any, fill: float) -> Any:
    if schema["kind"] == "tensor":
        return jnp.full(tuple(schema["shape"]), fill, dtype=schema["dtype"])  # pyright: ignore[reportUnknownMemberType]
    if schema["kind"] == "tuple":
        return tuple(_filled(item, fill) for item in schema["items"])
    return {item["name"]: _filled(item["value"], fill) for item in schema["fields"]}


def _describe(schema: Any) -> str:
    if schema["kind"] == "tensor":
        return f"{schema['dtype']}{list(schema['shape'])}"
    if schema["kind"] == "tuple":
        return "(" + ", ".join(_describe(item) for item in schema["items"]) + ")"
    fields = ", ".join(
        f"{item['name']}: {_describe(item['value'])}" for item in schema["fields"]
    )
    rows = f"table[{schema['rows']}]" if schema["kind"] == "table" else ""
    return f"{rows}{{{fields}}}"
