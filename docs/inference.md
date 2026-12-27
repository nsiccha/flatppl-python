# Log densities for inference packages

A FlatPPL query declares `inputs` and `outputs`. Compile it with
{meth}`~flatppl.Module.compile`, or use
{meth}`~flatppl.Module.compile_transformed` for coordinate maps and an optional
Jacobian correction.

{meth}`~flatppl.Module.logdensity` is a convenience constructor for inference.
Give it a scalar query or the name of a measure or likelihood. For a name it
builds a FlatPPL query, then uses the same compiled coordinate maps. The
{class}`~flatppl.inference.LogDensity` bundles the callable, gradient, starting
point, bounds, and parameter metadata. The gallery shows how to use these fields:
[BlackJAX NUTS and variational inference](examples/blackjax_nuts_vi.rst),
[NumPyro](examples/numpyro_nuts.rst), [Optax](examples/optax_fit.rst),
[ArviZ](examples/arviz_diagnostics.rst), [iminuit](examples/iminuit_errors.rst),
[optimistix](examples/optimistix_fit.rst) and [nutpie](examples/nutpie_nuts.rst).

## From a measure

Pass a measure binding, such as a prior or a posterior, to take its log density.
The position is the measure's variate on its support. For a draw-style model
that is the record of the draws:

```{testcode}
from flatppl import flatppl

model = flatppl("""
    theta ~ Normal(mu = 0.0, sigma = 1.0)
    s ~ Exponential(rate = 1.0)
    y ~ Normal(mu = theta, sigma = s)
    prior = lawof(record(theta = theta, s = s))
    L = likelihoodof(kernelof(record(y = y), theta = theta, s = s), record(y = 1.0))
    posterior = bayesupdate(L, prior)
""")
density = model.logdensity("posterior")
print(density.names, density.flat.names)
start = density.constrain(density.init)
print({name: float(value) for name, value in start.items()})
lower, upper = density.bounds
print(float(lower["s"]), float(upper["s"]))
```

```{testoutput}
('theta', 's') ('s', 'theta')
{'theta': 0.0, 's': 1.0}
0.0 inf
```

`s` is drawn from `Exponential`, so its support is `nonnegreals` and the
unconstrained coordinate is `log(s)`. The query behind the density is ordinary
FlatPPL: `point = elementof(cartprod(theta = reals, s = nonnegreals))` and
`logdensityof(posterior, point)`.

## Exchange fits with Playground and Desktop

Use `flatppl.runs.Fit.from_module` to capture a model with its imports and
data. Supply draws on the model's support. If a sampler works in free
coordinates, use `density.constrain` on each point first. Keep the draw
axis first and use one row per joint draw. For several chains, flatten the
chain and draw axes together and supply one chain identifier per row.

The following example uses three points to illustrate the file layout.

```python
from flatppl.runs import Analysis, Fit, load

draws = {"theta": [0.2, 0.6, 0.5], "s": [0.9, 0.8, 1.1]}
fit = Fit.from_module(model, "posterior", draws, label="Python fit")
Analysis([fit]).save("example.flatpplrun.zip")
```

Pass `method`, `settings`, `seed` and `diagnostics` to record sampler details.
Specify `role="prior"` or `role="posterior"` to check the target on opening.
The default `"auto"` uses the model binding. A fit without draws represents
a pending model. A comparison can hold both pending and completed fits.
Use `log_weights` for weighted draws. A value of `-inf` assigns zero mass.
The optional `chain` and `draw` arrays hold integer identifiers.
For interleaved chains, use matching `chainId` values in `diagnostics["chainStats"]`.
Each fit stores its draws in Zstd-compressed SafeTensors blocks under
`M<id>/draws/`. The final axis holds draws on disk. In Python,
`Fit.draws` keeps the draw axis first. The reader also opens earlier
Arrow archives.

Use `flatppl.runs.load_trace(path, "a", 317)` for the trace of `a[317]`
without reading the other blocks. Indices start at one, as in FlatPPL.
Use `load_trace(path, "Q", 2, 3, model_id=7)` for `Q[2,3]` in model 7.
A scalar needs only its tensor name. The manifest lists tensor names in
`result.layout` and `result.metadata`. Complex tensors have separate
real and imaginary keys. The trace reader verifies the selected block.
Use `flatppl.runs.load(path)` to check the entire archive.

The writer stores each row of `diagnostics["samplingStats"]` with its draw.
It records missing or non-finite summary diagnostics as JSON `null`.
Large integer seeds use decimal text in JSON. Integer draws must lie within
±(2⁵³ − 1) for lossless exchange.

Use `include_draws=False` when saving to omit results. The ZIP still contains
the model inputs and any files supplied in `Fit.files`. Check them before sharing.
Opening a setup waits for an explicit sampling request.

Use `provenance` to describe how you obtained the draws. For example, a project
with separate initialization and sampling seeds can record both.

```python
fit.provenance.update(
    inference={"name": "blackjax", "algorithm": "NUTS", "version": "1.7.1"},
    seeds={"initialization": 1, "sampling": 2},
    entrypoint="analysis/fit.py",
    lockfile="uv.lock",
)
```

`Fit.from_module` records the FlatPPL engine version when available.
You can also give the repository URL and revision as `repository` and `revision`.
The viewer treats these references as text. Keep the script and environment in
the project. The saved results remain available even when a fresh fit differs.

Choose **Analysis → Open analysis…** in Playground or Desktop. Use **Inspect**
to examine a point. Choose **Add to compare** and open **Compare**.
Duplicate the branch, choose a sampler and sample the copy.
Choose **Analysis → Download comparison with draws**.

```python
comparison = load("comparison.flatpplrun.zip")
original, new = comparison.models
for result in comparison.models:
    print(result.label, result.method, result.draws["theta"].shape)
```

`load` reads the archive without evaluating its sources. Call `result.module()`
to load one saved model in a new context. Use `result.draws` and
`result.weights` with Inspect. The weights sum to one for weighted draws.
Equally weighted fits without a weight column return `None`.

## Inspect one quantity

Use the original draw columns and their linear weights. The anchor is the
joint draw nearest the weighted median of the selected quantity. With no
draws, supply `point` or let Inspect try 48 seeded draws from the named
proper prior. Set `prior_draws=500, seed=7` to change this sample.
Use `count` to choose the grid resolution independently. Selecting another
draw changes the joint anchor, including the values held fixed and the
zero for each curve. A scan never starts a fit.

```{testcode}
from flatppl.inspection import Inspector

inspector = Inspector(model, "posterior")
scan = inspector.scan(
    "theta",
    draws={"theta": [-0.5, 0.0, 0.25], "s": [0.8, 1.1, 0.9]},
    weights=[0.1, 0.6, 0.3],
    grid=[-0.5, 0.0, 0.5],
)
assert scan.index == 1
assert scan.total.delta[1] == 0
assert scan.ranked()[0].part == "likelihood"
```

`scan.x` gives the displayed coordinates. The `delta`, `slope` and
`curvature` arrays use those coordinates. Derivatives use local quadratic
interpolation. `scan.grid` keeps the input values. This scan holds other
inputs fixed. Its peak need not match the marginal posterior mode.

Use `vary="rate"` for a generated quantity such as `lifetime = 1 / rate`.
A monotone grid with a finite local Jacobian uses transformed density.
The change of variables appears under the prior. Pass `transform=False`
to keep the original density. A fold keeps the input on the horizontal axis.
Select vector components with one-based names such as `p[2]`. On a simplex,
other components retain their ratios unless `adjust` names a balancing component.

The Playground, Desktop and Python accept the same optional analysis file.
Pass its path as `analysis=Path("model.analysis.json")` or supply a mapping.
Use the binding names in `scan.terms` and one-based row numbers.

```json
{
  "labels": {"y": "Response"},
  "groups": {
    "Near": [{"binding": "y", "rows": [1, 2]}],
    "Morning": [{"binding": "y", "rows": [2, 4]}]
  }
}
```

`scan.ranked("Near")` filters the likelihood terms. Filters may overlap.
An inseparable score such as a correlated observation has `row=None`.

### Profile the other parameters

Call `inspector.profile(scan)` to maximise the total score at each
coordinate. Use `objective="likelihood"` for the likelihood alone.
Choose a reference with `point`, for example an MLE or MAP from a fit.
Pass values in `fixed` to keep them constant during both the scan and the
profile. Use one-based names for components, such as `beta[2]`.

```python
import numpy as np

q75 = np.quantile(draws["beta"], 0.75, weights=weights, method="inverted_cdf")
scan = inspector.scan("alpha", draws=draws, weights=weights, fixed={"beta": q75})
profile = inspector.profile(scan)
```

This holds `beta` at its posterior Q0.75 and refits the remaining free
parameters at each value of `alpha`. The free parameters must be
continuous. For a generated coordinate
the fit holds its displayed value fixed, including when several inputs
determine it. On a folded path, the horizontal axis stays on the input.

The returned `delta` uses the same zero as the fixed scan. A positive
change at the anchor means the other parameters can improve the fit.
Inspect `points`, `iterations` and `failures` for each local optimum.
A failed fit leaves a gap. A local maximum need not be the global one.

### Estimate the effect of a change

Prefer a fresh fit of the edited model. If the original posterior covers
the alternative, use the retained draws for an initial estimate.

```python
import numpy as np

alternative = Inspector(edited_model, "posterior")
estimate = inspector.reweight(alternative, draws, weights=weights)
print(estimate.ess, estimate.max_weight, estimate.overlap, estimate.warning)
mean = np.average(draws["theta"], weights=estimate.weights)
```

Pass linear weights. The estimate multiplies each weight by the ratio of
the new score to the old one in density units. The weight ESS ignores
chain autocorrelation. Overlap sums the smaller of the two normalised
weights at each draw. These diagnostics cannot detect missing modes or
new support outside the retained draws. Refit if coverage is uncertain.

## From a likelihood

Pass a likelihood binding to take its log density over its inputs. The position
is a record of the likelihood's interface inputs. Each one takes the support of
the value its boundary binds. In the model above, `model.logdensity("L")` takes
`theta` in `reals` and `s` in `nonnegreals`.

A converter's settings record applies to the parameters it names. A pyhf
import's likelihood then starts at pyhf's initial values. Its fixed components
leave the position and keep their initial values. With `bounds=True`, the
default, each real parameter's set narrows to its fit bounds, intersected with
its declared set:

```{testcode}
from flatppl import from_pyhf

pyhf_model = from_pyhf("""{"channels": [{"name": "c", "samples": [
    {"name": "s", "data": [5.0, 10.0],
     "modifiers": [{"name": "mu", "type": "normfactor", "data": null}]},
    {"name": "b", "data": [50.0, 60.0],
     "modifiers": [{"name": "gamma", "type": "staterror", "data": [5.0, 0.0]}]}]}],
    "observations": [{"name": "c", "data": [52.0, 63.0]}],
    "measurements": [{"name": "m", "config": {"poi": "mu", "parameters": []}}],
    "version": "1.0.0"}""")
density = pyhf_model.logdensity("likelihood", unconstrained=False)
print(sorted(density.names), density.fixed["gamma"].tolist())
lower, upper = density.bounds
print(float(lower["mu"]), float(upper["mu"]), float(density.init["mu"]))
```

```{testoutput}
['gamma', 'mu'] [False, True]
0.0 10.0 1.0
```

pyhf fixes the second `gamma` bin because its uncertainty is zero. Pass
`bounds=False` to keep the declared sets.

## A scalar query

A query with one continuous `elementof` input and a scalar log-density output
gives the density in unconstrained coordinates, with the log-Jacobian added:

```{testcode}
import jax
from flatppl import flatppl

density = flatppl("""
    rate = elementof(posreals)
    inputs = rate
    outputs = logdensityof(Gamma(2, 1), rate)
""").logdensity()
print(float(density.init), float(density.constrain(density.init)))
values = density(0.5), density.grad(0.5), density.potential(0.5)
print([round(float(v), 5) for v in values])
```

```{testoutput}
0.0 1.0
[-0.64872, 0.35128, 0.64872]
```

In free coordinates `rate = exp(u)`, so the density is `2*u - exp(u)`. The
starting point is zero in free coordinates, which is `rate = 1`.

## Records and bounds

A record input gives a dict position. A table input gives a dict of column
arrays, with nested dicts for nested tables. This query scores a pyhf
likelihood with the signal strength `mu` restricted to its fit bounds:

```{testcode}
from flatppl import Context, flatppl, from_pyhf

context = Context()
model = from_pyhf("""{"channels": [{"name": "c", "samples": [
    {"name": "s", "data": [5.0, 10.0],
     "modifiers": [{"name": "mu", "type": "normfactor", "data": null}]},
    {"name": "b", "data": [50.0, 60.0],
     "modifiers": [{"name": "gamma", "type": "shapesys", "data": [5.0, 6.0]}]}]}],
    "observations": [{"name": "c", "data": [52.0, 63.0]}],
    "measurements": [{"name": "m", "config": {"poi": "mu", "parameters": []}}],
    "version": "1.0.0"}""", context=context)
context.register("model.flatppl", model)
density = flatppl("""
    m = load_module("model.flatppl")
    point = elementof(cartprod(mu = interval(0.0, 10.0), gamma = cartpow(posreals, 2)))
    inputs = point
    outputs = logdensityof(m.likelihood, point)
""", context=context).logdensity(unconstrained=False)
print(density.names, dict(density.shapes))
print(density.flat.names)
lower, upper = density.bounds
print(float(lower["mu"]), float(upper["mu"]), lower["gamma"].tolist())
print(float(density.init["mu"]), density.init["gamma"].tolist())
```

```{testoutput}
('mu', 'gamma') {'mu': (), 'gamma': (2,)}
('gamma[1]', 'gamma[2]', 'mu')
0.0 10.0 [0.0, 0.0]
5.0 [1.0, 1.0]
```

`bounds` comes from the input's declared sets, here `interval(0.0, 10.0)` and
`posreals`. The flat view orders record fields by name, as JAX does. A finite interval takes the scaled logistic chart in unconstrained
coordinates, so a sampler sees the interval as the support of the density.

## Coordinates and the Jacobian

| Arguments | Position | Density | Use |
| --- | --- | --- | --- |
| default | free coordinates | with the log-Jacobian | sampling, variational inference |
| `jacobian=False` | free coordinates | without it | maximum likelihood or MAP without bounds |
| `unconstrained=False` | model parameters | the model's | optimisers with box projections, iminuit limits |

The log-Jacobian makes the density that of the free coordinates, which a
sampler needs. An optimiser wants the maximum in model coordinates, so it uses
the density without it. [Coordinate transforms](transforms.md) lists the chart
for each domain.

## Fields

| Field | Meaning |
| --- | --- |
| `fn`, `__call__` | Log density of a position. Jittable, differentiable, vmappable. |
| `grad` | Gradient of `fn`, jitted. |
| `potential` | Negated log density, jitted. |
| `init` | Starting position in the coordinates of `fn`. |
| `constrain`, `unconstrain` | Coordinate maps, compiled. |
| `fixed` | A likelihood's fixed components, which the position omits. |
| `names`, `shapes` | Parameter names and their shapes in model coordinates. |
| `bounds` | `(lower, upper)` pytrees with the structure of the model position. |
| `flat` | `fn`, `grad`, `potential`, `init`, `unravel` and `names` over one vector. |
| `transformed` | The four compiled functions of `compile_transformed`. |

The flat vector orders record fields and table columns as JAX does, by name.
`flat.names` labels each element with one-based indices, as in `beta[2]`.
Nested fields use dotted paths. A complex leaf of shape `S` has real bounds
of shape `S + (2,)`, with unbounded real and imaginary components on
`complexes`. When a positional product promotes a real component to complex,
its imaginary bounds are both zero. The flat vector uses the same
real/imaginary order, even with `unconstrained=False`. `flat.unravel`
reconstructs native complex arrays in model coordinates.

`init` is the point at zero free coordinates: 0 for `reals`, 1 for `posreals`,
the midpoint of a finite interval, and the uniform simplex.
