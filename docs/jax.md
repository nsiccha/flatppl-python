# JAX and differentiation

`Module.compile()` emits StableHLO through the bundled Rust compiler and returns
a JAX callable. JAX/XLA compiles and executes it.

## Source differentiation

For a scalar score, `autodiff="source"` asks Rust for a single query that
returns the value and the derivatives of the requested inputs. JAX links
the resulting StableHLO directly. This path does not invoke Enzyme.

```python
import jax
import jax.numpy as jnp
from flatppl import flatppl

query = flatppl("""
    mu = elementof(reals)
    inputs = mu
    outputs = logdensityof(Normal(mu, 1.0), 2.0)
""")
score = query.compile(autodiff="source")
value, slope = jax.jit(jax.value_and_grad(score))(jnp.float32(0.5))
# The derivative with respect to mu is 2.0 - 0.5.
```

Pass `score` directly to BlackJAX. For constrained parameters, use
`query.compile_transformed(logdensity=True, autodiff="source").unconstrained`.
Fixed summaries stay outside the differentiated inputs. A batch maps the joint
query over the requested axes.

For a vector or structured result, use `jax.jvp` or `jax.vjp`. Rust emits
the requested product directly. For example, a direction of `2` at
`x = 3` gives the derivatives `(2, 12)` of `(x, x²)`.

```python
pair = flatppl("x = elementof(reals)\ninputs = x\noutputs = (x, x*x)")
f = pair.compile(autodiff="source")
values, slopes = jax.jvp(f, (jnp.float32(3),), (jnp.float32(2),))
```

Source AD accepts real and complex inputs. Complex cotangents follow the JAX
convention. Higher derivatives require a rule for each operation in the
derivative query. Missing rules raise an error. The default `autodiff=True`
uses Enzyme. `optimize_forward=True` requests Enzyme passes and is incompatible
with `autodiff="source"`.

## Supported transformations

The table covers the default Enzyme backend with JAX/jaxlib 0.12.0.1 and
our `0.0.15+flatppl.23` alpha wheels. See [installation](installation.md).

| Operation | Current status |
| --- | --- |
| Direct calls and `jax.jit` | Tested |
| `jax.grad` and `jax.value_and_grad` for scalar density outputs | Tested for the package's examples |
| `jax.lax.scan` around BlackJAX steps | Tested by the NUTS example |
| `jax.vmap` | Nested maps, shared inputs, nonleading axes, structured outputs, and first derivatives |
| `jax.shard_map` and sharded `jax.jit` | Values and gradients, including shared-parameter reductions |
| `jax.pmap` | Compatible; prefer `shard_map` for new code |
| Second derivatives | Tested for scalar programs and nested scans through the fork's joint derivative path |
| Gradients through multiple outputs | Tested for pure static tensor programs |
| `jax.checkpoint` | Tested through matrix solves, determinant queries and higher derivatives |
| GPU execution | Tested on NVIDIA A100 with CUDA 12, and GH200 and GB10 with CUDA 13 |

Support also depends on the operations in the query. The default
`compile(autodiff=True)` selects the Rust emitter's Enzyme compatibility mode.
It preserves the tested first-gradient rules for products and selections,
including products containing zero.

This mode rejects known unsupported AD operations, including sampling, `probit`,
and real `cumprod`. Batching does not add derivative rules for these operations.

FlatPPL `scan` lowers to a native loop with fixed state shapes. Its body stays
compact as the input length grows. Record and array states are supported.
For pure static tensor programs, the Enzyme fork shares forward work between
values and pullbacks. `jax.jit(jax.value_and_grad(f))` reuses saved residuals
instead of repeating the forward scan. Unsupported joint derivatives, effectful
programs, and retained module symbols use the existing differentiation path.
Higher derivatives remain limited by the operations and differentiation path.

Use `module.compile(optimize_forward=True)` to apply extra Enzyme optimization
passes to forward calls. This can reduce GPU kernel work, but the benefit depends
on the model and device. Benchmark your workload before enabling it.
Programs containing loops, including scans and numerical integration, retain
their existing forward path while Enzyme's loop optimizer has counter-type limits.
The option leaves differentiation and shared `value_and_grad` work unchanged.
Forward and differentiated primal values can differ slightly through rounding.

The compiler picks a CPU or GPU lowering profile from `jax.default_backend()`.
The profiles differ only in how equivalent operations are lowered, so there is
nothing to configure. Pass `target="cpu"` or `target="gpu"` to override it.
The GPU profile expands short matrix loops to reduce launch overhead in small
multivariate models. This leaves the model's precision unchanged.

General real metric contractions support runtime indefinite matrices, repeated
indices, batches, and raised outputs. Complex scalar and array values use
`complex64` with `dtype="float32"` and `complex128` with `dtype="float64"`.
Enzyme differentiates supported complex expressions through real and imaginary
components. Both `jax.jvp` and `jax.vjp` support scans with complex inputs and
state, and conditional branches that return complex values. A branch can return
a complex literal. Under `jax.vmap`, each batch element can take a different
branch. JAX supplies its usual gradients for real outputs. A derivative request
that needs unsupported complex tensor operations raises `TypeError`.
For BlackJAX, use the [Cartesian coordinates for complex parameters](transforms.md#complex-parameters-with-blackjax).

For numerical scalar marginals and normalizers, enable
[integration](integration.md) explicitly. These support first derivatives of
smooth integrands and explicit scalar breakpoints, subject to the documented
ordering restrictions. The quadrature error estimate does not bound gradient error.

## Exact polynomial bin masses

`BinnedPoissonProcess` integrates polynomial intensities exactly over each bin.
For intensity `1 + a*x` on `[0, 1]` and edges `[0, 0.5, 1]`, the two Poisson
rates are `0.5 + a/8` and `0.5 + 3*a/8`. At `a = 2`, they are `0.75` and `1.25`.
This query scores observed counts `[1, 2]` and differentiates with respect to `a`:

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl

bin_score = flatppl(r"""
    flatppl_compat = "0.1"
    a = external(nonnegreals)
    weight(x, a) = polynomial([1.0, a], x)
    intensity = weighted(weight, Lebesgue(interval(0.0, 1.0)), a)
    inputs = a
    outputs = logdensityof(BinnedPoissonProcess([0.0, 0.5, 1.0], intensity), [1, 2])
""").compile()
value, slope = jax.jit(jax.value_and_grad(bin_score))(jnp.float32(2))
print(f"{float(value):.6f}, {float(slope):.6f}")
```

```{testoutput}
-2.534542, 0.266667
```

Write the weight using `polynomial` as above. This exact rule requires a fixed
coefficient-vector length, a statically known finite support intersection and
finite static bin edges in one dimension. Coefficients can remain runtime inputs
independent of `x`; interval truncations intersect the support before each bin is
integrated. Other direct function weights can use
[explicit numerical integration](integration.md#numerical-bin-masses).
That path is limited to scalar `weighted` or `logweighted` Lebesgue intensities
with finite static interval bounds and fixed finite bin edges.

## Runtime checks

Queries check dynamic indices, real-to-integer conversions, quantile
probabilities, singular linear solves, inverse-uniform transport inputs, RNG
seeds and `bincounts` bin edges, which must be strictly increasing, on the device. Invalid values raise descriptive errors on direct calls.
A valid density of `-inf` remains a normal result. Quantiles propagate NaN
probabilities; inverse-uniform transports reject NaN uniform variates.

Queries also check each distribution parameter against the value set the spec
declares for it, such as `sigma = elementof(posreals)` for `Normal`. The
`checks` option of {meth}`~flatppl.Module.compile` selects how a parameter
outside its set reports:

- `checks="nan"` (the default) makes that call's floating-point results NaN.
  It needs no `checkify`, and an MCMC sampler rejects the point as a proposal.
- `checks="raise"` reports it through `checkify` like the other checks.

NaN parameters propagate in both modes. A parameter that a transform keeps in
its set, such as `exp(a)` for a scale, or a constant needs no runtime check.

```{testcode}
import jax
from flatppl import flatppl
from jax.experimental import checkify

normal = flatppl(r"""
    sigma = external(reals)
    x = external(reals)
    inputs = (sigma, x)
    outputs = logdensityof(Normal(0.0, sigma), x)
""")
print(float(jax.jit(normal.compile())(-1.0, 0.5)))
checked = jax.jit(checkify.checkify(normal.compile(checks="raise")))
error, _ = checked(-1.0, 0.5)
print("outside its declared value set" in error.get())
```

```{testoutput}
nan
True
```

Before `jax.jit`, wrap the whole computation with JAX's
[`checkify.checkify`](https://docs.jax.dev/en/latest/debugging/checkify_guide.html).
It carries errors as device values. Raise the error once, after the compiled call:

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl
from jax.experimental import checkify

select = flatppl(r"""
    values = external(cartpow(reals, 3))
    index = external(integers)
    inputs = (values, index)
    outputs = get(values, index)
""").compile()
checked_select = jax.jit(checkify.checkify(select))
error, value = checked_select(jnp.array([2.0, 4.0, 8.0]), jnp.int32(2))
error.throw()
print(float(value))
```

```{testoutput}
4.0
```

The same pattern wraps gradients, mapped calls, or a complete sampling loop.
For BlackJAX, wrap the function containing initialization and all steps, then
call `error.throw()` after it returns. Do not consume outputs from a failed call.
Checks add no Python callbacks inside the compiled computation.

For batched BlackJAX chains, checkify each complete chain before mapping:
`jax.jit(jax.vmap(checkify.checkify(run_chain)))`. NUTS contains `while` loops,
which checkify cannot enclose after batching. Call `error.throw()` on the returned
error after the compiled call, as in the
[complete regression workflow](examples/regression_workflow.rst).

Plain `jax.jit(select)` cannot stage an unhandled check. Queries without runtime
checks, or whose only checks are parameter value sets in the default
`checks="nan"` mode, need no `checkify` wrapper.

JAX 0.12.0.1 cannot reduce errors from some empty nested maps when differentiation
encloses the map. Handle an empty batch before that composition, or map the
differentiated function with `vmap(grad(function))`.

## Order statistics, transports and seeds

`median(xs)` and `quantile(xs, p)` support real arrays and first derivatives.
Quantiles linearly interpolate adjacent order statistics for `p` in `[0, 1]`.
Derivatives follow the selected ordering; ties and changes of interpolation
interval need not be differentiable. A constant valid probability, including
the median's `0.5`, requires no runtime check.

The supported closed-form transports are `builtin_tonormal` and
`builtin_fromnormal` for `Normal`, and `builtin_fromuniform` for `Cauchy`,
`Exponential` and `Logistic`. These support first derivatives. Inverse-uniform
transports accept both endpoints, including infinite results where required by
the distribution. Other transport/kernel combinations raise a compiler error.

With `compile(autodiff=False)`, `rnginit(seed)` accepts a runtime nonnegative
integer or a nonempty byte vector with integer elements in `[0, 255]`. An integer
seed denotes its eight-byte little-endian encoding. Scalar inputs are signed
integers of the selected ABI width; use byte vectors for seeds outside that
range. RNG states use `uint64` and require JAX x64 even for float32 queries.
Pass the state returned by `rand` to the next draw to advance the sequence.

## Batch calls with vmap

Use standard JAX axes. `None` shares an input across calls:

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl

density = flatppl(r"""
    x = elementof(reals)
    scale = elementof(reals)
    inputs = (x, scale)
    outputs = -0.5*scale*x*x
""").compile()
points = jnp.array([-1.0, 0.0, 2.0])
batched = jax.jit(jax.vmap(density, in_axes=(0, None)))
print(batched(points, jnp.float32(2)).tolist())
values, gradients = jax.jit(
    jax.vmap(jax.value_and_grad(density), in_axes=(0, None))
)(points, jnp.float32(2))
print(gradients.tolist())
```

```{testoutput}
[-1.0, -0.0, -4.0]
[2.0, -0.0, -4.0]
```

Nested maps, nonleading axes, empty batches, and record or tuple results work.
Use positional arguments for explicit `in_axes`; JAX maps keyword arguments over
their leading axis. Both `vmap(grad(f))` and gradients of reduced `vmap(f)` results
work. A shared parameter's gradient sums contributions from the reduced calls.
BlackJAX remains a separate consumer. Its `init` and `step` functions can be
mapped over independent chains with distinct JAX random keys.

The Rust StableHLO emitter owns batch shapes and lowering. Other host languages
can request the same exports through `flatppl_host::BatchSpec` and
`LoadedModule::compile_batched`. Python translates JAX axes into this API.
Batch axes remain separate from a query's authored cell dimensions, so
`lengthof` and reductions keep their original meaning. New static batch shapes
trigger compilation.

### Multivariate mixtures

`ksuperpose` broadcasts the weights and parameters together, then adds the
weighted distributions. `normalize` divides by the total broadcast weight.
This example shares one covariance
matrix between two Normal components and evaluates three points:

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl

mixture = flatppl(r"""
    weights = external(cartpow(nonnegreals, 2))
    means = external(cartpow(cartpow(reals, 2), 2))
    covariances = [rowstack([[1.0, 0.0], [0.0, 1.0]])]
    distribution = normalize(ksuperpose(MvNormal, weights, mu = means, cov = covariances))
    x = elementof(cartpow(reals, 2))
    inputs = (x, weights, means)
    outputs = logdensityof(distribution, x)
""").compile()
points = jnp.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
weights = jnp.array([1.0, 1.0])
means = jnp.array([[-1.0, 0.0], [1.0, 0.0]])
values, gradients = jax.jit(
    jax.vmap(jax.value_and_grad(mixture), in_axes=(0, None, None))
)(points, weights, means)
print(values.shape, gradients.shape)
```

```{testoutput}
(3,) (3, 2)
```

Each mean is one vector element in FlatPPL; Python still supplies a `(2, 2)`
array. The length-one covariance collection shares its matrix across components.
Each gradient is with respect to one two-dimensional point. Pass `argnums` to
`jax.value_and_grad` to differentiate weights or means instead. The compiler maps
one density body across components, preserving vector and matrix cells. This
also covers Dirichlet families. Component counts and cell shapes remain static.

## Compilation caches

A module reuses its compiled callable when the options and prepared data match.
This also applies to the canonical coordinate maps from `compile_transformed()`.
Repeated `jax.jit(query.compile())` calls can therefore share one executable.

The jitted programs live in one cache for the whole process,
keyed by StableHLO text, lowering target, batch axes, shared summary count, `autodiff` and
`optimize_forward`. A second
`compile()` of the same query, even from a new module, reuses the compiled XLA
program. The cache holds up to 256 programs, one per unbatched query and one per
batch shape, and drops the least recently used first. A cached program retains
its native module for batch compilation. Queries that `Module.query` builds
again over the same model produce the same text and share one program.

JAX's persistent compilation cache also works for these programs. Set it up
before the first compilation:

```python
import jax

jax.config.update("jax_compilation_cache_dir", "/path/to/cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
```

A second process then loads the compiled programs from disk. A 64-element
value-and-gradient query showed 3 cache hits and no misses in the second
process, and its first call fell from 0.13 s to 0.03 s on Apple M4.

The emitter batches the scalar program's typed primitive graph. Pointwise
operations, reshapes, broadcasts, slices, transposes, concatenations, gathers,
and cell reductions compose without a list of supported FlatPPL function names.
Queries built from these primitives gain tensor batching automatically.
Gathers support shared and mapped indices, including repeated selections.

Specialized paths remain available. A supported mapped scan keeps one loop over
time and processes all batch lanes together. It does not add a loop over lanes.
Record states, parameters shared across lanes, and nonleading input axes use the
same scan path. Scans followed by dotted `invlogit` and Bernoulli likelihoods,
including HGF models with Uniform interval priors, also retain one time loop.

The Enzyme fork tensorizes supported imported StableHLO derivative programs.
Both derivative orders above retain tensor batching. Values and pullbacks share
forward residuals, so a mapped value-and-gradient scan has one forward time loop
and one reverse time loop.

The fork preserves shared scan expressions during reshape propagation and
postpones loop fission until after differentiation. This avoids duplicate
gradient accumulators and unnecessary buffers across time steps. It improves
batched scan gradients on CPU; GPU gains depend on the recurrence and device.

Padding and closed scatter-update regions also batch, including gather pullbacks
with repeated indices. The fork optimizes loop-free tensor graphs after batching
to simplify newly exposed broadcasts, gathers, and reductions. It leaves existing
loops outside this extra optimization stage.

Sampling, data-dependent loops, and programs without a complete tensor batching
path retain pointwise device loops. This fallback preserves each lane's semantics,
including its RNG state. These cases can be slower than native JAX batching,
especially on GPUs.

## Compile large loops on CPU

On CPU, if you wrap a large density in `jax.lax.scan` or `jax.lax.while_loop`,
set `XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1024`
before JAX starts: JAX 0.12 can otherwise compile the loop many times slower,
worst on x86 ([openxla/xla#52122](https://github.com/openxla/xla/issues/52122)).

Batched mixtures over small matrices can run faster on CPU, notably x86, with
`XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-reduce`. The flag is
experimental and affects the whole process, so measure your workload before you
keep it.

## Shard calls across devices

Use [JAX sharding](https://docs.jax.dev/en/latest/201/sharding.html) to choose
device placement. For explicit local work, combine `shard_map` with `vmap`:

```{testcode}
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

mesh = Mesh(np.array(jax.devices()), ("devices",))
evaluate = jax.jit(jax.shard_map(
    jax.vmap(density, in_axes=(0, None)),
    mesh=mesh,
    in_specs=(P("devices"), P()),
    out_specs=P("devices"),
))
points = jnp.ones(2 * jax.device_count())
print(bool(jnp.all(evaluate(points, jnp.float32(2)) == -1)))
```

```{testoutput}
True
```

Each device receives a local batch. Its size must match the query's cell shapes
after `vmap` removes the local batch axis. Shared-input gradients include the
required cross-device sums. Keep collectives and device operations in the
surrounding JAX function.

Automatic partitioning also works with `NamedSharding` and `jax.jit`'s
`in_shardings` and `out_shardings`. When using an `AxisType.Explicit` mesh, wrap
the function in `jax.sharding.auto_axes(function, out_sharding=...)` to let XLA
partition the imported program. Direct Explicit-axis propagation is unsupported.

`pmap` remains compatible. JAX recommends
[`shard_map`](https://docs.jax.dev/en/latest/_autosummary/jax.pmap.html)
for new code. Qualification covers four logical CPU devices and two A100 GPUs.

## Run independent chains on one GPU

Batch the whole chain, including warmup, so one GPU evaluates several
trajectories per launch. Give each chain its own key, initial position and
adaptation. For a checked target, apply `checkify` to one chain before `vmap`.
This order supports the dynamic loops in BlackJAX NUTS.

```python
import jax
from jax.experimental import checkify

# starts holds four positions, stacked along the leading axis.
keys = jax.random.split(jax.random.key(42), 4)
run = jax.jit(jax.vmap(checkify.checkify(run_chain)))
errors, draws = run(keys, starts)
errors.throw()
```

Each output array has a leading chain axis.
The [four-chain example](examples/blackjax_nuts_vi.rst)
defines `run_chain`. For targets without runtime checks, use `jax.jit(jax.vmap(run_chain))`.

On a GH200, four float64 chains took 31.9 ms for a Gaussian process and
24.8 ms for a 32,768-observation mixture. Four concurrent single-chain calls
took 112.8 and 93.5 ms respectively. These warmed timings cover 16 NUTS
transitions per chain with matching integration counts. On four Grace CPU
cores, concurrent single-chain calls were faster for both models.

## Keep dynamic GPU loops on the device

XLA's default GPU execution can copy a loop-condition Boolean to the CPU and
synchronize for each dynamic loop check. This also affects native JAX programs,
including BlackJAX's NUTS trajectory loops. The emitted StableHLO is unchanged.

On supported NVIDIA GPUs, enable XLA's CUDA command-buffer loop execution before
starting Python:

```sh
XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer=+WHILE" python sample.py
```

The `+WHILE` flag adds loop support to XLA's existing command-buffer defaults.
It applies to the whole JAX process, including the outer sampler compilation.
It does not change FlatPPL's compilation API or require an Enzyme option.

This opt-in was tested with JAX 0.11.2 and CUDA 13 on GH200. A matched trace of
100 NUTS transitions per chain across four chains changed from 19,600
loop-condition transfers to none. Full Belle II
float32 sampling passed the same convergence checks. Performance gains depend on
the query and sampler. GPU arithmetic still dominates some workloads.

The flag is an XLA backend option, not a portable StableHLO guarantee. See
[XLA's command-buffer settings](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc)
and [dynamic-loop execution](https://github.com/openxla/xla/blob/main/xla/backends/gpu/runtime/while_thunk.cc).

### Tune short scoring loops on NVIDIA GPUs

XLA normally needs five eligible operations to form a CUDA graph. Shorter loops
can spend more time launching kernels than computing the score. Set the threshold
on the outermost `jax.jit`. For a scoring loop that uses `checks="raise"`, compile
the checked function.

```python
from jax.experimental import checkify

run = jax.jit(
    checkify.checkify(run_steps),
    compiler_options={"xla_gpu_graph_min_graph_size": 4},
)
```

On GH200, a four-kernel regression score with `checks="raise"` fell from 12.3 to
7.9 µs per step. The score and gradient together still took 10.3 µs. With the
default checks, compile `run_steps` directly. The same score then used three
kernels and needed a threshold of three for graph replay.
Time the warmed loop on your GPU. [XLA command-buffer tuning](https://openxla.org/xla/command_buffer_tutorial).

## Matrix derivatives

`lower_cholesky`, `MvNormal`, `Wishart`, `InverseWishart` and `LKJ` support first
derivatives through their real matrix inputs. Matrices must have fixed dimensions
and satisfy the distribution's positive-definite or correlation-matrix domain.
The compiler adds no diagonal jitter or regularization.

The default Enzyme compatibility mode uses native StableHLO Cholesky and
triangular solves. It retains arithmetic Cholesky for CPU matrices up to size 2
and arithmetic solves for those matrices with two right-hand-side columns.
GPU matrices up to size 8 retain arithmetic Cholesky and solves to avoid native
call overhead. CPU vector and wider solves remain native to share work across
batches.
Covariance gradients use a symmetric matrix extension. Both off-diagonal entries
share the derivative, so a scalar used in both entries receives their sum.
Forward-only compilation retains native Cholesky and triangular solves.

`inv`, `det`, `logabsdet` and `linsolve` accept fixed-size real square matrices
and support native FlatPPL broadcasts. Inverse and log-determinant gradients require an
invertible matrix. `det` also supports first derivatives at singular matrices,
using complete pivoting to preserve the cofactor gradient. Rank decisions use
exact zero pivots. A singular `logabsdet` returns `-inf`; its gradient is undefined.

Eligible determinant queries use native LU through Enzyme. The emitted StableHLO
keeps a portable decomposition. Singular `det` gradients retain its cofactor
fallback; higher derivatives at singular matrices retain that fallback's limits.
On GPUs, mapped queries with uniform branch choices execute one batched branch.
Mixed choices preserve lazy evaluation. CPU queries with such branches keep
the pointwise path.

`linsolve(A, b)` solves `A x = b` for a vector `b` and supports first derivatives
with respect to both inputs. Singular systems raise a runtime error; wrap JIT
and gradient computations with `checkify` as described above. The compiler adds
no regularization.

Determinant gradient checks cover finite values and cofactors representable in
the chosen precision, including singular determinants. They do not qualify
gradients after a nonsingular determinant underflows or overflows.

FlatPPL callable broadcasts, `lower_cholesky.(matrices)`, `MvNormal.(means, covs)`
and iid multivariate-normal observations support matrix cells. JAX `vmap` adds
independent host batch axes around those cells.

Independent CPU, A100 and GH200 probes cover float32 and float64, changing means,
covariances and observations, matrix right-hand sides, numerical scales and
conditioned covariances. Poor conditioning still limits floating-point accuracy.

## Evaluate without derivatives

Use `compile(autodiff=False)` for forward evaluation when the generic StableHLO
emitter supports an operation that Enzyme compatibility mode rejects.
The resulting callable supports JIT and explicitly rejects differentiation.

## Choose precision

Float32 is the default. Enable JAX x64 explicitly before compiling a float64
query. Keep it enabled while calling that query.

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl

query = flatppl(r"""
    x = elementof(reals)
    inputs = x
    outputs = (x + 1.0) - x
""")

single = query.compile()
print(float(single(jnp.float32(2**24))))

with jax.enable_x64():
    double = query.compile(dtype="float64")
    print(float(double(jnp.float64(2**24))))
```

```{testoutput}
0.0
1.0
```

The wrapper never changes global JAX settings. Real input arrays convert to the
query's precision. Use matching JAX dtypes to avoid conversions on repeated calls.

## Pass a FlatPPL random state

FlatPPL random states use `uint64[2]`, so they require JAX x64 even when sampled
values use float32. The state layout is internal to the engine. Create a state
with an `rnginit` query, and carry the returned state into the next call:

```{testcode}
with jax.enable_x64():
    seed_state = flatppl(r"""
        seed = external(nonnegintegers)
        inputs = seed
        outputs = rnginit(seed)
    """).compile(autodiff=False)
    draw = flatppl(r"""
        s = rnginit(0)
        inputs = s
        outputs = rand(Normal(mu = 0.0, sigma = 1.0), s)
    """).compile(autodiff=False)
    state = seed_state(1729)
    value, next_state = draw(state)
    print(str(value.dtype), str(next_state.dtype), next_state.shape)
```

```{testoutput}
float32 uint64 (2,)
```

`LKJ(n, eta)` draws a full correlation matrix. Keep `n` fixed in the query and
pass `eta` at runtime:

```{testcode}
import jax
import jax.numpy as jnp
from flatppl import flatppl

with jax.enable_x64():
    draw_correlation = flatppl("""
        flatppl_compat = "0.1"
        n = 3
        eta = external(posreals)
        state = rnginit(0)
        inputs = (state, eta)
        outputs = rand(LKJ(n, eta), state)
    """).compile(autodiff=False)
    correlation, state = draw_correlation(seed_state(1729), jnp.float32(2))
    print(correlation.shape)
```

```{testoutput}
(3, 3)
```

These states are distinct from JAX random keys. BlackJAX uses its own JAX keys
and does not require a FlatPPL random-state input to evaluate a density.

## Devices and compilation

The wrapper returns JAX arrays and does not select a CPU backend.
Create inputs on the desired device before calling the function.
The package tests repeated calls with JAX's transfer guard. The full package
suite also passed on an NVIDIA A100 with CUDA 12, including the analytic vector
regression and BlackJAX tests. Hosted CI continues to test CPU wheels.

For GPU setup, follow the matching version's
[JAX installation instructions](https://docs.jax.dev/en/latest/installation.html).
Keep the pinned JAX and Enzyme versions together. A working JAX backend alone
does not establish that Enzyme supports every transformation on that backend.
