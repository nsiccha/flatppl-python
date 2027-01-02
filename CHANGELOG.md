# Changelog

This project follows [semantic versioning](https://semver.org/) from its first
tagged release.

## Unreleased

### Added

- `Module.compile(autodiff="source")` and `Module.compile_transformed(autodiff="source")`
  use the Rust compiler to differentiate queries. JAX can request a joint score
  and gradient, a Jacobian-vector product or a vector-Jacobian product.
  Enzyme remains the default.

- Portable runs store shaped draws in compressed SafeTensors blocks.
  `flatppl.runs.load_trace` reads a single component by its FlatPPL indices.
  `flatppl.runs.load` also reads earlier Arrow runs.

- FlatPPL queries can differentiate Bessel functions with respect to the order
  and the regularized incomplete beta function with respect to either shape.
  The compiler preserves real and imaginary parts through broadcasts and sums.

- Compiled queries prepare eligible fixed-data likelihood summaries and
  explicit fixed QR projections once. Scores, gradients and batches reuse
  the results. `prepare_fixed_data=False` keeps these operations in the score.

- Reverse-mode gradients, such as `LogDensity.grad`, work through `odesolve` on
  every supported target: CPython 3.12 to 3.15 on Linux x86_64, Linux ARM64 and
  macOS ARM64. Each installs an `enzyme-ad` wheel that reverses
  `stablehlo.while` loops with data-dependent trip counts, like odesolve's
  adaptive steps; the alpha 23 wheels refused such gradients. The bundled
  compiler keeps the step-size controller out of odesolve derivatives, so
  gradients follow the ODE solution rather than the solver's step choices, and
  they stay finite at a steady state. Very near an exact steady state, such as
  a Lotka-Volterra equilibrium, they are still inaccurate.

- `ode_sensitivity_control=True` on `Module.compile`, `compile_transformed`
  and `logdensity` differentiates `odesolve` the way Stan's gradient does: on
  a second solve whose step-size control includes the sensitivities. Values
  still come from the value-only steps and do not change. The default
  differentiates those value-only steps, whose error control ignores the
  sensitivities, so its gradient can miss by more than the solver tolerance,
  and by orders of magnitude at an exact steady state such as a
  Lotka-Volterra equilibrium. The option runs the second solve on every call,
  so a two-state Lotka-Volterra density takes about four times as long, value
  alone or with its gradient. It needs CPython 3.14 on Linux x86_64, whose
  `enzyme-ad` wheel loads Enzyme's MLIR dialect; the other targets' wheels
  refuse such a program. A query that draws random values keeps its draws.

- Gradients of densities that compare a Boolean array with an integer, as in
  `ifelse.(z .== 1, p, 0.0)`, are right on every supported target. The alpha
  23 wheels folded that comparison to `false` under differentiation, so
  `value_and_grad` returned `(-inf, 0)` while the plain value was right.

- `corrcholesky(n)` parameters, the Cholesky factors of correlation matrices
  that `LKJCholesky(n, eta)` is defined on, work in `Module.logdensity`,
  generated queries and measure supports. Positions use the compiler's
  `n(n - 1)/2` tanh partial-correlation coordinates, and bounds give each
  factor entry's range.

- Complex scalars and arrays can serve as query arguments, results, and fixed
  values. Supported complex queries use real component derivatives through JAX.
  Forward and reverse derivatives support scans with complex state and
  conditional branches with complex results, including literal values.
  Inference coordinate maps use real and imaginary components for complex
  parameters, including arrays and record fields.

- Table parameters use compiled column-wise coordinate maps for inference.

- Finite two-dimensional weights support numerical `totalmass`, `normalize`
  and JAX gradients through `Integration`.

- Exact normalized scores for matched conjugate posteriors and log evidence
  for all eight supported updates. Normalized densities, seeded draws and
  evidence reuse prepared IID counts or moments. Ordinary densities support
  fixed observations, and `Module.logdensity` accepts `sufficient_statistics`.

- Formula views can set selected group effects to zero or average responses
  over their fitted Gaussian distributions with Monte Carlo standard errors.

- `Module.analyze().posterior_updates` reports conjugate families and exact
  IID sampling in Rust StableHLO. Analysis errors retain available decisions.

- Formula imports support additive `mo()` terms, factor-specific smooths,
  Gaussian censoring and truncation, and nonlinear predictors for Student
  and count families. Rust retains the fitted predictor state for new rows.

- Formula views prepare posterior densities directly and report sampled, fixed
  and derived coefficients by name across sampler draws.

- Formula views evaluate batched conditional means, predictive draws and
  pointwise log likelihoods in fitted model coordinates. Opt-in prediction
  for new group levels samples their effects from the fitted population.

- Formulas support Weibull and exponential censoring, grouped Gaussian AR(1),
  monotonic interactions, cubic bivariate tensor smooths, and nonlinear scalar
  and cumulative predictors. Predictive draws support truncated Gaussian and
  hurdle count laws.

- A pair of Gaussian formulas fits two correlated outcomes. The fitted model
  exposes paired conditional means and predictive draws, plus joint row scores.

- A Gaussian and a Bernoulli formula can share correlated group effects.
  The model returns means, success probabilities, predictive draws, and joint
  row scores.

- Paired formulas retain rows with one observed outcome and score that outcome.

- Exact shared Beta and Dirichlet marginals preserve observation dependence and
  coefficients. Affine Gaussian queries support exact marginal scoring and
  conditional scoring and sampling through `disintegrate`.

- `InputCell` and `InputArray` expose scalar array reads and static dimensions.
  `ScoreExecutor.update_cell(...)` preserves unrelated term caches and complete
  gradients, with explicit zero-based coordinates and native shape validation.

- `compile_transformed(normal_coordinates=...)` composes selected scalar Normal
  maps in dependency order, preserving argument names and record siblings.
  Companions check both complete round trips. Crossed callback captures refuse.

- `Module.analyze(...)` exposes immutable Rust dependency, term, Normal-coordinate
  and reduction reports. Inspect ordinary compilation or explicit preparation,
  including disabled reductions, summary names and preparation refusals.

- `Module.prepare_incremental_score(...)` exposes Rust term queries and their
  original-order combiner. Compiled plans create explicit executors with typed
  input snapshots, checked cache revisions, record-field updates and complete
  gradients of selected real inputs. Ordinary compiled calls remain pure.
- `Module.compile_transformed(normal_coordinate=...)` selects one conditional
  Normal input or record field. Its companion bundle includes the original
  query, conditional score, forward/inverse maps and log Jacobian. Every map checks
  validity. Sibling inputs keep their original coordinates and domains.

- `standard_module("special-functions", "0.1")` `erf`, `erfc`, `digamma` and
  `polygamma(n, x)` compile, with gradients in `x`. They used to fail with
  "has no lowering to FlatPDL base operations". The new member
  `erfcx(x) = exp(x^2)*erfc(x)` compiles too, and stays finite where
  `exp(x^2)*erfc(x)` overflows or underflows.
- A Normal likelihood whose mean has an Exponential prior marginalizes in
  closed form, as the exponentially modified Gaussian. It used to need
  `integration=` and ran as quadrature.
- More sampling queries compile: `joint`, `jointchain`, and draws that read
  earlier draws directly or through a derived value.

### Changed

- Tests use pyhf 0.8.0 and pandas 3.1.2. Documentation uses MyST 5.2 and
  Sphinx 9.2, so building it now requires Python 3.13 or newer; the package
  still supports Python 3.12. The cabinetry example uses its maintained
  source with pyhf 0.8 support.

- CPython 3.14 on Linux x86-64 selects the maintained Enzyme-JAX wheel with
  nested while derivatives and bounded early-exit tapes with byte-weighted
  cache cuts. Its updated differentiation rules preserve the selected branch
  at equality for strict floating-point comparisons. Other targets retain
  their existing wheels.

- Derivatives of real symmetric `eigh` and `eigvalsh` use a closed-form rule
  instead of differentiating the Jacobi iteration. A 30 by 30 matrix's value
  and gradient take about 0.5 ms instead of about 35 ms. Values do not
  change.

- Derivatives of `eigh` eigenvectors and `svd` singular vectors are right
  where an off-diagonal entry is exactly zero, such as at a diagonal matrix
  or at orthogonal columns. The bundled compiler used to leave those pairs
  unrotated, so forward and reverse derivatives of anything built on the
  vectors came out as zero there. Eigenvalues and singular values were not
  affected.

- Regression data declared on `reals` or `posreals` get prepared summaries
  like data with bounded entries, whether loaded with `load_data` or bound
  with `Module.set`: the bundled compiler proves them finite from their
  values.

- Large fixed datasets compile in less memory: the bundled compiler holds
  fixed data as packed vectors.

- `LogDensity.grad` and `LogDensity.potential`, and their flat versions, work
  for queries with runtime checks, such as linear solves or index ranges.
  They functionalize the checks with `checkify` and raise a failed check
  after the call, instead of failing to stage.

- Categorical log densities and gradients stay finite when a softmax
  probability rounds to zero. Direct probability inputs keep their simplex
  checks.

- Source derivatives reuse the Cholesky factor of a multivariate Normal.
  CPU queries share work across repeated fixed rows. GPU queries group
  ordered scan steps and combine repeated gradient updates.

- FlatPPL calls now require the diagonal offset, triangular solve flags,
  singular value tolerances, extrapolation mode and spline order where
  applicable. Use `diag(A, 0)` for the main diagonal and
  `solve_triangular(A, b, true, false)` for a lower triangular solve using the
  diagonal stored in `A`.

- CPU queries use native convolution for bounded real windows and reuse fixed
  observed counts in float64 negative binomial scores.

- GPU queries compiled for autodiff use blocked matrix products for gradients
  of weighted renewal scans with 65–128 steps. `autodiff=False` uses the dense
  forward calculation.

- GPU derivatives of queries with loops can compute scalar reductions before
  packing their results alongside vector gradients.

- GPU queries skip later scan segments once the state has converged. The JAX
  guide shows how to batch independent chains on one GPU.
- Both negative binomial parameterizations use their exact log probability
  at zero counts. This preserves the shape derivative and speeds up GPU
  gradients for vectors of counts.

- Unconstrained log densities return `-inf` with a zero gradient when a chart
  overflows or rounds outside its declared support. Finite coordinates that
  round to a simplex boundary retain their log-Jacobian and its gradient.

- Repeated query compilation reuses JAX callables and canonical coordinate maps.
  Query calls skip redundant conversions for JAX arrays with the required dtype.

- Matrix likelihoods pair each observation with its parameter when a
  higher-order function computes that parameter.

- Compiling grouped Normal likelihoods with repeated values uses less memory.

- Normal likelihoods can pool observations with identical fixed predictor rows
  and a shared scale. Long GPU scans with compact real state can execute four
  steps per loop.

- Linear solves reuse one batched LU factorization in `vmap(value_and_grad)`.

- CPU solves avoid redundant result masks when the caller already guards
  every use with the same pivot validity check.

- The package pins Enzyme alpha 18 and the current matrix compiler. Checkpointed
  solves preserve higher derivatives. Determinant queries use native LU with
  portable singular-cofactor fallbacks. Uniform GPU branches batch together.
  Small static float32 CPU products avoid native dot setup after differentiation.

- Linear solves use faster GPU back substitution. CPU solves and inverses
  read elimination rows and columns directly. Nonfinite solve pivots now
  raise the existing runtime error.
- Tall QR queries use less memory and have faster gradients on CPU and GPU.
  Large CPU `logabsdet` queries avoid unnecessary pivot searches and swaps.

- Matrix exponentials use solve-free polynomials with faster gradients and
  GPU squaring stages. Values, gradients, batching and inference are checked
  on CPU and GPU in both precisions.

- Fixed selections can produce empty vectors during compilation, including shape observers and scan carries.

- A `#` comment and a `%` doc line now end only at a line break (spec §05).
  A `;` inside one is comment text: `x = 1.0  # one; y = 2.0` binds only `x`.
- `scan`, `markovchain` and the other callback combinators take one optional
  final parameter, passed whole (spec §04). Pack several parameters into one
  record: `scan(step, init, xs, (mu = mu, phi = phi))`.
- `flatppl.pyhf.from_pyhf` emits `ContinuedPoisson` for every channel. Values
  do not change, but a converted channel no longer samples.
- `cumsum`, `cumprod`, `cummax` and `cummin` compile inside a broadcast, and
  so does the dotted spelling `cumsum.(v)`. They used to fail with "must be a
  statically-sized rank-1 array".
- On the GPU target, a `scan` with an integer running count runs as a
  log-depth doubling scan instead of a loop, and so do the cumulative
  functions.
- Dirichlet and LKJCholesky draws compile to the same program size at any
  dimension. The same key now gives different Dirichlet, LKJ and LKJCholesky
  draws than before.
- On the GPU target, Multinomial draws count their trials without a loop. The
  draws do not change.
- Discrete draws are integers. Sampling queries over Bernoulli, Binomial,
  Categorical, Geometric, NegativeBinomial, Poisson and the other discrete
  distributions used to fail to compile with "emitted result type disagrees
  with the query schema". They now return `int32` draws under float32 and
  `int64` draws under float64.
- `jax.vmap` runs more queries as one batched program instead of a loop over
  the batch, including queries with Cholesky factors and triangular solves.
- Long `markovchain` and `kscan` chains and `BinnedPoissonProcess` densities
  compile to the same program size at any length, instead of one unrolled
  term per step or bin.
- On the GPU target, a `scan` whose carry is affine runs as a log-depth
  doubling scan instead of a loop.
- `value_and_grad` through `reduce` over six or more items no longer fails
  with "WhileOp does not have induction variable for cache removal".
- A Poisson log density takes one logarithm per element, and its gradient no
  longer overflows for tiny rates and large counts.
- More pushforwards compile: a scalar-scaled affine map over an array
  variate, with a same-shape shift spelled `+` or `.+`; a pushforward over a
  matrix-variate `iid`; a pushforward in a lambda or named-function kernel
  body; and a `bijection` with a scalar log-volume. A truncation or bin edge
  that is infinite only at run time no longer gives a NaN scale gradient.
- `bincounts` edges must be strictly increasing. Edges given as inputs are
  checked on the device, and calls with invalid edges raise "FlatPPL bin edges
  must be strictly increasing".
- Enzyme moves to alpha 14: upstream Enzyme-JAX through 2cc7c1bb, with integer
  inputs kept constant in forward mode. Linux x86-64 now needs glibc 2.28 or
  newer instead of 2.35.
- JAX and jaxlib move to 0.12.0.1 with Enzyme alpha 13. Alpha 13 changes
  only the JAX requirement of the alpha 12 wheels.
- Python 3.15 is supported. Enzyme alpha 12 adds cp315 wheels for Linux
  x86-64, Linux ARM64 and Apple silicon macOS.
- Mixtures now use `ksuperpose(K, weights, parameters...)`. Weights and
  parameters broadcast together; vector-valued parameters use nested vectors.
- The bundled compiler checks distribution parameters against the value sets
  the spec declares, such as `sigma = elementof(posreals)`. By default
  (`compile(checks="nan")`) a call with a parameter outside its set returns NaN
  results, needs no `checkify`, and an MCMC sampler rejects it as a proposal.
  `compile(checks="raise")` reports it through `checkify` instead. NaN
  parameters propagate. A constant, or a parameter that a transform such as
  `exp` keeps in its set, needs no runtime check.
- The bundled compiler samples `ksuperpose` mixtures directly. A `Categorical`
  sample with runtime probabilities, including a mixture's normalized weights,
  reports a device error for a negative or non-finite value or a zero total.
  Staged calls need JAX `checkify.checkify`.
- Enzyme alpha 12 adds native matrix derivatives and preserves shared work in
  batched calls and pullbacks. Its wheels include Clang builtin headers.
- The bundled compiler passes record elements whole to `scan`, `kscan` and
  `filter`, including additional record-valued inputs.
- Matrix densities use native StableHLO operations with target-specific
  arithmetic paths for small matrices. Shared inputs and symmetric covariance
  gradients are preserved.
- Multivariate mixture densities share one component body in StableHLO, reducing
  compilation time and GPU kernel work while preserving family cell shapes.
- Dynamic index errors and integer-width overflow now report device-side errors.
  Wrap staged computations containing these checks with JAX `checkify.checkify`
  and raise the error at the host boundary.
- The pyhf guide starts in float64, compares with pyhf to 1e-12, and fits
  through `model.logdensity("likelihood")`. The values guide shows the one
  conversion a DataFrame needs before `jax.jit`. Inline examples omit
  `flatppl_compat`; saved model files declare it.
- The bundled compiler reports a measure binding's support as its domain:
  record priors, posteriors, `joint`, `jointchain`, `markovchain`, `superpose`,
  `ksuperpose` and interval truncations carry their components' supports.
- A callable that admits one positional input receives a sole record or table
  whole. Other callables bind its fields by name. Unary likelihood adapters
  preserve the existing tutorial and converter models.
- Enzyme alpha 10 fixes broadcast and padding rewrites that could reject or
  miscompute pyhf gradients, including the Belle II model.
- Enzyme alpha 11 brings the compiler up to date with upstream Enzyme-JAX.
- Formula defaults use explicit Lebesgue priors joined to proper laws. Conditional
  prior bounds preserve density constants and parameter dependence.
- The bundled compiler removes `regression.Flat` and rejects empty calls.
- `Module.query` and parameter reprs write `ordered(n)` and `zerosum(n)`
  domains with their sizes. The flat layout holds these parameters, and an
  unbound size is refused until `Module.set` binds it.

### Added

- Two complete workloads join the gallery and run in CI: a regression from a
  model file and a Polars table to NUTS draws checked against the exact
  posterior, and the published Belle II likelihood checked against pyhf through
  fits, a profile and posterior draws. They replace the separate notebooks.
- Gallery pages for reading ROOT histograms with uproot and hist, a cabinetry
  discovery fit with its significance, profile likelihood and CLs checked
  against cabinetry and pyhf, a `jax.export` round trip that runs without
  FlatPPL, and batched toys with the CPU and GPU lowering targets and a timing
  table.
- Gallery pages for BlackJAX NUTS, mean-field VI and pathfinder, NumPyro NUTS,
  Optax MAP, maximum likelihood and profile fits, and ArviZ diagnostics. Each
  checks its result against the closed-form Normal-Gamma posterior and its
  evidence.
- Gallery pages for iminuit Hesse and Minos errors, optimistix BFGS and
  Levenberg-Marquardt fits, and nutpie NUTS, with the same closed-form checks.
- `Binding.inputs` gives a kernel's or likelihood's interface inputs, each with
  the support of the value its boundary binds.
- `Module.logdensity` returns a `flatppl.inference.LogDensity` for samplers and
  optimisers from a measure binding, such as a draw-style posterior over its
  support, from a likelihood over its inputs with converter initial values, fit
  bounds and fixed components, or from a scalar log-density query: the density, its gradient and
  negation, a starting point, the coordinate maps, parameter names, shapes and
  bounds, and a flat-vector view.
- `Context.load` accepts ZIP bundles. `Context.load_bundle` loads archive bytes,
  and `Module.pack` exports source, imports and data as a portable ZIP.
  `flatppl.load(path)` and `module.save(path)` provide direct path I/O.
  Export with `include_context=True` to retain all registered modules in the
  owning context. Modules and contexts compare by source and data content hashes.
- The bundled compiler supports positional record joints, including explicit
  reference priors joined to proper `lawof` records.
- The bundled compiler accepts `(a = x)` record literals and bare boundaries
  such as `kernelof(y, a, b)` and `functionof(expr, a, b)`.
- `Module.compile_transformed` exposes the constrained query, a target in free
  coordinates, and both coordinate transforms. Rust emits the transforms and
  optional log-density correction into StableHLO. The formula example uses
  these callables for BlackJAX NUTS without user-written Jacobians.
- `from_formula(..., dpars=...)` forwards family-parameter formulas and their
  links to Rust. The bundled frontend supports categorical predictors and
  one-dimensional thin-plate smooths with retained prediction recipes, explicit
  ordinary intercepts, hurdle families and zero-inflated beta responses.
- `flatppl.formula.from_formula` imports regression formulas and dataframe
  tables through Rust. `module.formula` exposes metadata and a retained recipe
  for preparing immutable prediction modules with the training contrasts,
  centring and prior defaults. CSV, JSON and Arrow IPC paths use retained
  prepared data files, so their generated `load_data` source can be reloaded
  after the original file or Context is gone.
- Type annotations across the package. Pyright checks them in strict mode, and
  `py.typed` now covers the compiled `_native` module through a stub that a
  test holds to the extension's signatures.
- Ruff formatting and lint checks in CI.
- `flatppl.CompiledFunction`, the type that `Module.compile` returns, is
  exported. Importing `flatppl` still does not import JAX.
- An API reference generated from Google-style docstrings, whose examples run
  as doctests.
- An example gallery that runs `nuts.py`, `regression.py` and `corpus.py` in
  the documentation build, each within a stated runtime budget.
- `Binding.kind`, `domain`, `shape`, `size`, `source`, `location` and
  `dependencies`, read from the compiler's inferred metadata.
- `Module.parameters` with `flatppl.Parameters` and `flatppl.Parameter`.
- `Module.constant` reads a literal binding back, with `flatppl.Fixed` and
  `flatppl.Reference` for markers and references.
- Readable reprs for modules, bindings and parameters, and `dir(module)`
  lists the bindings attribute access reaches.
- `CompiledFunction.example_input` builds inputs of the right structure, and
  compiled functions have a readable repr.
- `CompilationError.location` and `excerpt`, with `flatppl.Location`.
  `str(error)` shows the line and column and the source line with a caret.
- `Module.query` writes a query over any binding or expression, with the
  parameters the outputs reach as one record or one flat vector, and
  `gradient=True` for the Jacobian.
- `Module.graph` with `flatppl.Graph`, `Module.upstream`, `Module.downstream`,
  `Module.slice`, `Module.math` and `Binding.math`, a bindings table for
  notebooks, and `CompiledFunction.stats`.
- Gallery pages for queries and graph inspection.
- `flatppl.pyhf`, with `from_pyhf` and `module.pyhf`, a `PyhfView` of a
  converted model in pyhf's layout: `par_order`, `par_map` with each
  parameter's slice and modifier type, `npars`, `poi` and `poi_index`, the
  suggested inits, bounds and fixed flags, `auxdata_order` and `auxdata`, the
  channels and their slices, and `logpdf` and `expected_data` over pyhf's
  flat vectors, with expected auxiliary data on request.
- `from_pyhf` takes `measurement`, `observations="external"` and
  `auxiliary="external"`.
- `Parameter` gains `init`, `lo`, `hi`, `fixed`, `constraint`, `width`,
  `centre`, `original_name` and `role` from the converter's settings record.

### Changed

- Enzyme alpha 9 prevents unsafe floating-point and integer conversion folds.
  Constant slice indices clamp per axis before GPU lowering, avoiding wrong-cell
  reads and writes without disabling XLA passes.
- Enzyme alpha 8 includes current upstream compiler fixes and reuses saved
  states in reverse scans. Reduction reuse preserves element types, comparison
  attributes and distinct axes. Masked arithmetic retains finite inactive
  gradients, including second derivatives.

- Enzyme alpha 7 preserves shared scan expressions during reshape propagation
  and postpones scan fission until after differentiation. Batched float64 ARMA
  gradients improve on CPU. Values, JVPs and gradients pass in both precisions
  on M4, A100, GH200 and GB10.
- The Enzyme update retains static padding in batched integration gradients,
  avoiding an unsupported dynamic-padding operation after upstream changes.
- The bundled compiler reduces fixed Normal, Gamma, Beta, Poisson, Binomial and
  Exponential likelihoods to scalar statistics while preserving their full
  density constants and runtime input overrides.
- Batched scan queries with normalized Cauchy priors retain one time loop across
  parameter points instead of a separate loop over points.
- The bundled compiler folds fixed indexing before StableHLO emission, avoiding
  repeated data preparation in posterior scores and their transformed targets.
- Bundled Rust compiler update: composed mixture densities, matrix broadcasts,
  dynamic tensor selectors and scans inside callable broadcasts support six
  more posteriorDB models. Fixed Binomial coefficients avoid float32
  cancellation. Values, gradients, batching and coordinate transforms pass
  on CPU, A100 and GH200.

- Bundled Rust compiler update: `Uniform(unitinterval)` lowers for density
  evaluation and sampling. Corpus and formula guidance use proper Uniform
  priors on fixed finite intervals.
- Bundled Rust compiler update: imported query domains retain their input
  layout and coordinate transforms, array indices lower to StableHLO, and
  matrix contractions preserve float32 precision on GPUs. These support the
  ten models in `flatppl-examples/posteriordb`.
- Bundled Rust compiler update: coincident fixed `Dirac` components retain finite
  weight gradients at zero weights, including batched JAX evaluation.
- Bundled Rust compiler update: formula imports gain lognormal, geometric,
  Weibull, beta, von Mises, cumulative-logit and zero-inflated count families,
  response weights, and known observation scales through `se()`.
- Bundled Rust compiler update: `Dirac` densities compare whole tensor and record
  atoms, preserving event boundaries under broadcasting and `jax.vmap`.
- Bundled Rust compiler update: densities for dotted scalar affine vector
  pushforwards and scalar-only `locscale` broadcasts, with live parameter
  derivatives.
- Bundled Rust compiler update: closed-form exponential tilts for eleven
  distribution families, with live parameters, gradients and batched evaluation.
- Bundled Rust compiler update: Poisson sampling uses small- and large-rate
  algorithms without the previous count cutoff. This also repairs
  negative-binomial sampling. Seeded draws change, while deterministic replay
  and RNG continuation remain.
- Compiled programs live in one process-wide cache of up to 256 entries, so
  compiling the same query again reuses the XLA program.
- `Module.set` sends arrays as one typed list and accepts infinite reals.
- The float64 error names `jax_enable_x64`.
- The compiler pin moves to flatppl-rust with binding metadata, located
  diagnostics, literal readback, slicing and mathematics rendering.
- The compiler pin moves to flatppl-rust 602e00f, whose pyhf converter writes
  each measurement's settings record, with modifier types and constraint
  families, and takes the import options.
- `pyhf` is a reserved module attribute, like `parameters`.

### Known limitations

- JAX 0.12.0.1 and jaxlib 0.12.0.1 leak Unknown types into pyright through bare
  `Callable` parameters and the stubless `_jax` extension. Tests and examples
  turn off `reportUnknownMemberType`, `reportUnknownArgumentType`,
  `reportUnknownVariableType` and `reportUnknownLambdaType`, and the package
  marks its JAX call sites. The next JAX update should retry the full set.
- JAX 0.12's XLA:CPU compiles large while loops several times slower
  ([openxla/xla#52122](https://github.com/openxla/xla/issues/52122)). The
  documentation build restores the earlier threshold through `XLA_FLAGS`, and
  the JAX guide shows users the same flag.
