"""Inspect conditional log densities at actual model points."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import numpy.typing as npt

from ._api import Module, flatppl, native_call
from ._inference import _limits, _measure_query  # pyright: ignore[reportPrivateUsage]
from ._query import _domain  # pyright: ignore[reportPrivateUsage]

type Array = npt.NDArray[np.float64]
type Point = Mapping[str, Any]


@dataclass(frozen=True)
class Trace:
    """A change from the anchor and local derivatives in displayed units."""

    delta: Array
    slope: Array
    curvature: Array


@dataclass(frozen=True)
class Term:
    """One exact score contribution. Row numbers start at one."""

    part: str
    binding: str
    label: str
    row: int | None
    line: int | None
    groups: tuple[str, ...]
    trace: Trace


@dataclass(frozen=True)
class Scan:
    """A fixed scan. The model input grid is retained alongside the display axis."""

    quantity: str
    vary: str
    grid: Array
    x: Array
    generated: Array | None
    transformed: bool
    anchor: Point
    index: int
    sample: str
    values: Array
    total: Trace
    prior: Trace | None
    likelihood: Trace | None
    terms: tuple[Term, ...]
    adjust: str | None
    fixed: tuple[str, ...] = ()

    def ranked(self, group: str | None = None) -> list[Term]:
        """Rank exact likelihood terms by peak absolute change without pooling groups."""

        def peak(term: Term) -> float:
            y = term.trace.delta
            return float(np.max(np.abs(y[np.isfinite(y)]), initial=0))

        return sorted(
            (
                t
                for t in self.terms
                if t.part == "likelihood" and (group is None or group in t.groups)
            ),
            key=peak,
            reverse=True,
        )


@dataclass(frozen=True)
class Profile:
    """Conditional optima, with a gap and reason for each failed fit."""

    objective: str
    delta: Array
    points: tuple[Point | None, ...]
    iterations: npt.NDArray[np.int_]
    failures: tuple[str | None, ...]


@dataclass(frozen=True)
class Reweighting:
    """An importance estimate over the original posterior draws."""

    weights: Array
    original_ess: float
    ess: float
    max_weight: float
    overlap: float
    warning: str | None


def _component(key: str) -> tuple[str, tuple[int, ...]]:
    match = re.fullmatch(r"([^\[]+)(?:\[(\d+(?:,\s*\d+)*)\])?", key)
    if not match:
        raise ValueError(f"invalid component {key}")
    indices = tuple(int(i) - 1 for i in match[2].split(",")) if match[2] else ()
    if any(i < 0 for i in indices):
        raise ValueError("component indices start at one")
    return match[1], indices


def _scalar(value: Any, index: tuple[int, ...]) -> float:
    x = np.asarray(value)[index]
    if np.ndim(x):
        raise ValueError("select a scalar component, for example x[1]")
    return float(x)


def _path(
    domain: Mapping[str, Any],
    anchor: Point,
    vary: str,
    adjust: str | None,
    fixed: tuple[str, ...] = (),
):
    field, indices = _component(vary)
    data = np.asarray(anchor[field], dtype=float)
    u = _scalar(data, indices)
    while domain["set"] == "cartpow":
        domain = domain["of"]
    kind = domain["set"]
    discrete = kind in {"integers", "nonnegintegers", "posintegers", "booleans"}
    lo, hi = _limits(domain) or (-math.inf, math.inf)
    other = None
    peers: list[int] = []
    if kind in {"stdsimplex", "zerosum", "ordered"}:
        i = indices[-1]
        row = data[indices[:-1]]
        if kind == "ordered":
            if i:
                lo = float(row[i - 1])
            if i + 1 < len(row):
                hi = float(row[i + 1])
        else:
            held = {_component(key) for key in fixed}
            peers = [
                j
                for j in range(len(row))
                if j != i and (field, (*indices[:-1], j)) not in held
            ]
            if not peers:
                raise ValueError("leave another component free to preserve the sum")
            if adjust:
                key, ix = _component(adjust)
                if (
                    key != field
                    or not ix
                    or ix[:-1] != indices[:-1]
                    or ix[-1] not in peers
                ):
                    raise ValueError("adjust a different component of the same vector")
                other = ix[-1]
            elif kind == "zerosum":
                other = peers[-1]
            if kind == "stdsimplex":
                lo, hi = (
                    0.0,
                    u + float(row[peers].sum() if other is None else row[other]),
                )
                if u == hi and other is None:
                    raise ValueError("choose a component to adjust at this vertex")
    if kind in {"nonnegintegers", "booleans"}:
        lo = 0.0
    if kind == "posintegers":
        lo = 1.0
    if kind == "booleans":
        hi = 1.0

    def at(v: float) -> Point:
        z = data.copy()
        if other is not None:
            z[(*indices[:-1], other)] += u - v
        elif kind == "stdsimplex":
            z[indices[:-1]][peers] *= (hi - v) / (hi - u)
        z[indices] = v
        if discrete:
            z = z.astype(bool if kind == "booleans" else int)
        return {**anchor, field: z}

    return at, u, lo, hi, discrete


def _weights(n: int, weights: npt.ArrayLike | None) -> Array | None:
    if weights is None:
        return None
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (n,)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.sum(w) > 0
    ):
        raise ValueError(
            "supply one finite non-negative weight per draw with positive total"
        )
    return w / w.sum()


def _quantile(x: Array, p: float, w: Array | None) -> float:
    good = np.isfinite(x)
    if w is None or np.all(w == w[0]):
        return float(np.quantile(x[good], p))
    good &= w > 0
    return float(np.quantile(x[good], p, weights=w[good], method="inverted_cdf"))


class Inspector:
    """Compile the selected measure's native score. No inference runs here.

    Supply a mapping of draw columns to scan. Without draws or a point the
    inspector tries 48 seeded draws from the named normalized prior. Use
    `prior` to select an explicit proposal for a nonstandard model.
    """

    def __init__(
        self,
        model: Module,
        measure: str,
        *,
        analysis: Path | Mapping[str, Any] | None = None,
        prior: str | None = None,
        bindings: Mapping[str, str] | None = None,
    ):
        """Prepare exact terms and optional sidecar filters for a measure."""
        self.model = model
        self.measure = measure
        target = model.bindings[measure]
        domain = target.domain
        if domain is None or domain["set"] != "record":
            raise ValueError("select a measure with named parameters")
        self.domains: dict[str, Any] = {f["name"]: f["set"] for f in domain["fields"]}
        self.fields = {key: key for key in self.domains}
        self.fields.update(bindings or {})
        self.analysis: Mapping[str, Any] = (
            json.loads(analysis.read_text())
            if isinstance(analysis, Path)
            else analysis or {}
        )
        self.prior_name = prior
        if not prior and (target.source or "").lstrip().startswith("bayesupdate"):
            candidates = [
                n
                for n in target.dependencies
                if "normalized" in (model.bindings[n].value_type or "")
                and (model.bindings[n].value_type or "").startswith("measure")
            ]
            if len(candidates) == 1:
                self.prior_name = candidates[0]
        self._outputs: dict[str, Callable[[Point], Any]] = {}
        query = _measure_query(model, measure)
        prepared, self.terms = native_call(
            query.context._native.prepare_inspection,  # pyright: ignore[reportPrivateUsage]
            query._native,  # pyright: ignore[reportPrivateUsage]
        )
        self.query = query._derived_module(prepared)  # pyright: ignore[reportPrivateUsage]
        with jax.enable_x64():
            self._run = self.query.compile(
                dtype="float64", autodiff=False, sufficient_statistics=False
            )

    def evaluate(self, point: Point) -> Mapping[str, Any]:
        """Return the absolute score and all terms in the original coordinates."""
        with jax.enable_x64():
            return self._run(dict(point))

    def _project(self, quantity: str) -> Callable[[Point], float]:
        key, ix = _component(quantity)
        if key in self.domains:
            return lambda p: _scalar(p[key], ix)
        if key not in self._outputs:
            model = self.model
            refs = set(model.upstream(key))
            fields = [(n, v) for n, v in self.fields.items() if n in refs]
            if not fields:
                raise ValueError("the quantity has no fitted inputs")
            project = native_call(
                model.context._native.inspection_projection,  # pyright: ignore[reportPrivateUsage]
                model._native,  # pyright: ignore[reportPrivateUsage]
                key,
                _domain(model.bindings[self.measure]),
                fields,
            )
            query = model._derived_module(project)  # pyright: ignore[reportPrivateUsage]
            with jax.enable_x64():
                self._outputs[key] = query.compile(dtype="float64", autodiff=False)

        def run(p: Point) -> float:
            with jax.enable_x64():
                return _scalar(self._outputs[key](dict(p)), ix)

        return run

    def _prior(self, seed: int, count: int) -> list[Point]:
        if isinstance(count, bool) or count < 1:
            raise ValueError("prior_draws must be a positive integer")
        if not self.prior_name:
            raise ValueError("supply draws, an explicit point or a proper named prior")
        prior = self.model.bindings[self.prior_name]
        context = self.model.context
        name = context._register_query_model(self.model)  # pyright: ignore[reportPrivateUsage]
        query = flatppl(
            f'm=load_module("{name}")\nP=m.{prior.name}\nseed=elementof(nonnegintegers)\ninputs=seed\noutputs=rand(P,rnginit(seed))\n',
            context=context,
        )
        with jax.enable_x64():
            draw = query.compile(dtype="float64", autodiff=False)
            return [draw(seed + i)[0] for i in range(count)]

    def reweight(
        self,
        alternative: Inspector,
        draws: Point,
        *,
        weights: npt.ArrayLike | None = None,
    ) -> Reweighting:
        """Estimate a change with retained draws from this posterior.

        Use only when the old posterior covers the new one. The reported ESS
        describes weight concentration only, without an autocorrelation correction.
        Neither the declared domain nor the empirical overlap proves coverage.
        """
        if self.domains != alternative.domains:
            raise ValueError("the parameter domains changed, use a fresh fit")
        cols = {k: np.asarray(draws[k]) for k in self.domains}
        n = len(next(iter(cols.values())))
        if n < 2 or any(len(c) != n for c in cols.values()):
            raise ValueError("supply matching columns of at least two posterior draws")
        old = _weights(n, weights)
        if old is None:
            old = np.full(n, 1.0 / n)
        logw = np.full(n, -np.inf)
        for i in np.flatnonzero(old > 0):
            p = {k: col[i] for k, col in cols.items()}
            a = float(self.evaluate(p)["total"])
            b = float(alternative.evaluate(p)["total"])
            if not np.isfinite(a) or not (np.isfinite(b) or b == -np.inf):
                raise ValueError(f"invalid score at draw {i}, use a fresh fit")
            logw[i] = np.log(old[i]) + (b - a)
        if not np.isfinite(np.max(logw)):
            raise ValueError("no finite overlap, use a fresh fit")
        w = np.exp(logw - np.max(logw))
        w /= w.sum()
        before = float(1 / np.dot(old, old))
        ess = float(1 / np.dot(w, w))
        largest = float(np.max(w))
        overlap = float(np.minimum(w, old).sum())
        weak = ess < before / 2 or overlap < 0.5 or largest > 0.1
        return Reweighting(
            w,
            before,
            ess,
            largest,
            overlap,
            "Concentrated weights or low overlap. Prefer a fresh fit."
            if weak
            else None,
        )

    def profile(
        self,
        scan: Scan,
        *,
        objective: str = "total",
        max_iterations: int = 150,
    ) -> Profile:
        """Fit nuisance parameters at each scan coordinate, only on request.

        Use the fixed scan's zero, including any change of variables. A
        generated coordinate stays fixed even if it has several inputs.
        The local optimizer does not establish a global maximum.
        """
        from scipy.optimize import minimize

        if objective not in ("total", "likelihood") or max_iterations < 1:
            raise ValueError(
                "choose total or likelihood and a positive iteration limit"
            )
        fixed = scan.likelihood if objective == "likelihood" else scan.total
        if fixed is None:
            raise ValueError("no separate likelihood is available")
        field, ix = _component(scan.vary)
        path, _, _, _, discrete = _path(
            self.domains[field], scan.anchor, scan.vary, scan.adjust, scan.fixed
        )
        project = self._project(scan.quantity)
        generated = scan.generated is not None and np.array_equal(
            scan.x, scan.generated
        )
        if discrete and generated:
            raise ValueError("select the discrete input to profile it")
        bounds: list[tuple[float, float]] = []
        shapes: dict[str, tuple[int, ...]] = {}
        sums: list[tuple[slice, float]] = []
        order: list[slice] = []
        held = [_component(name) for name in scan.fixed]
        discrete_fields: set[str] = set()
        for key, domain in self.domains.items():
            shape = np.shape(scan.anchor[key])
            shapes[key] = shape
            while domain["set"] == "cartpow":
                domain = domain["of"]
            kind = domain["set"]
            limits = _limits(domain)
            offset = len(bounds)
            if kind in {"stdsimplex", "zerosum", "ordered"}:
                limits = (0.0, 1.0) if kind == "stdsimplex" else (-math.inf, math.inf)
                n = domain["n"]
                for i in range(offset, offset + math.prod(shape), n):
                    if kind == "ordered":
                        order.append(slice(i, i + n))
                    else:
                        sums.append((slice(i, i + n), float(kind == "stdsimplex")))
            if limits is None:
                locked = sum(name == key for name, _ in held)
                if locked != math.prod(shape) and (
                    key != field or not discrete or shape
                ):
                    raise ValueError("profile requires continuous nuisance parameters")
                discrete_fields.add(key)
                limits = (-math.inf, math.inf)
            bounds.extend([limits] * math.prod(shape))
            for name, component in held:
                if key == name:
                    position = offset + int(np.ravel_multi_index(component, shape))
                    x = _scalar(scan.anchor[name], component)
                    bounds[position] = (x, x)
        sums = [(s, total) for s, total in sums if any(lo < hi for lo, hi in bounds[s])]
        if sum(lo < hi for lo, hi in bounds) <= len(sums) + 1:
            raise ValueError("no other free parameters can adjust")

        def unpack(q: Array) -> Point:
            pos = 0
            point: dict[str, Any] = {}
            for k, shape in shapes.items():
                end = pos + math.prod(shape)
                point[k] = q[pos:end].reshape(shape)
                pos = end
            for key in discrete_fields:
                point[key] = np.asarray(
                    point[key], dtype=np.asarray(scan.anchor[key]).dtype
                )
            return point

        def value(q: Array) -> float:
            point = unpack(q)
            score = float(self.evaluate(point)[objective])
            if scan.transformed and objective == "total":
                at, u, lo, hi, _ = _path(
                    self.domains[field], point, scan.vary, scan.adjust, scan.fixed
                )
                h = float(np.cbrt(np.finfo(float).eps) * max(abs(u), np.ptp(scan.grid)))
                a, b = max(lo, u - h), min(hi, u + h)
                score -= math.log(abs((project(at(b)) - project(at(a))) / (b - a)))
            return -score

        def fit(i: int) -> tuple[Point, float, int]:
            start = path(float(scan.grid[i]))
            initial = np.concatenate(
                [np.asarray(start[k], dtype=float).ravel() for k in shapes]
            )

            def equality(q: Array) -> Array:
                point = unpack(q)
                residual = (
                    project(point) - scan.x[i]
                    if generated
                    else _scalar(point[field], ix) - scan.grid[i]
                )
                return np.array([residual, *(q[s].sum() - v for s, v in sums)])

            def ordered_gaps(q: Array) -> Array:
                return np.concatenate([np.diff(q[s]) for s in order])

            def equalities(q: Array) -> Array:
                return equality(q)[1:] if discrete else equality(q)

            constraints: list[dict[str, Any]] = []
            if not discrete or sums:
                constraints.append({"type": "eq", "fun": equalities})
            if order:
                constraints.append({"type": "ineq", "fun": ordered_gaps})
            if discrete:
                # The discrete input is a scalar. Fix it as a box constraint.
                offset = sum(
                    math.prod(shapes[k])
                    for k in list(shapes)[: list(shapes).index(field)]
                )
                bounds[offset] = (float(scan.grid[i]), float(scan.grid[i]))
            result = minimize(
                value,
                initial,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": max_iterations, "ftol": 1e-10},
            )
            if not result.success:
                raise ValueError(str(result.message))
            if np.max(np.abs(equality(result.x))) > 1e-6 or any(
                np.any(np.diff(result.x[s]) <= 0) for s in order
            ):
                raise ValueError("constraint not satisfied")
            gain = value(initial) - result.fun
            if not np.isfinite(gain) or gain < -1e-7:
                raise ValueError("no finite improvement")
            return unpack(result.x), max(0.0, gain), result.nit

        delta = np.full_like(scan.x, np.nan)
        failures: list[str | None] = [None] * len(delta)
        points: list[Point | None] = [None] * len(delta)
        iterations = np.zeros(len(delta), dtype=int)
        with jax.enable_x64():
            for i, y in enumerate(fixed.delta):
                try:
                    if not np.isfinite(y):
                        raise ValueError("invalid fixed score")
                    points[i], gain, iterations[i] = fit(i)
                    delta[i] = y + gain
                except (ArithmeticError, ValueError, RuntimeError) as error:
                    failures[i] = str(error)
        return Profile(objective, delta, tuple(points), iterations, tuple(failures))

    def scan(
        self,
        quantity: str,
        *,
        draws: Point | None = None,
        weights: npt.ArrayLike | None = None,
        point: Point | None = None,
        fixed: Mapping[str, float] | None = None,
        index: int | None = None,
        vary: str | None = None,
        adjust: str | None = None,
        bounds: tuple[float, float] | None = None,
        quantiles: tuple[float, float] = (0.05, 0.95),
        grid: npt.ArrayLike | None = None,
        count: int = 25,
        prior_draws: int = 48,
        seed: int = 41,
        transform: bool = True,
    ) -> Scan:
        """Vary one model input. The default anchor is the joint draw nearest the weighted median.

        Use a zero-based draw index and one-based component names. Bounds and
        grid are in the input's units. For a generated quantity choose the
        upstream input with `vary`. Other inputs stay at their anchor values.
        Use `fixed` for scalar values to keep constant even during a profile.
        Without draws or a point, `prior_draws` sets the seeded prior sample
        size. `count` sets the scan resolution independently.
        """
        project = self._project(quantity)
        if vary is None:
            key, _ = _component(quantity)
            if key in self.domains:
                vary = quantity
            else:
                deps = [
                    v for n, v in self.fields.items() if n in self.model.upstream(key)
                ]
                if len(deps) != 1:
                    raise ValueError("select an upstream input with vary")
                vary = deps[0]
        field, ix = _component(vary)
        points: list[Point]
        if draws is not None:
            cols = {k: np.asarray(draws[k]) for k in self.domains}
            n = len(cols[field])
            if any(len(col) != n for col in cols.values()):
                raise ValueError("draw counts differ")
            points = [{k: v[i] for k, v in cols.items()} for i in range(n)]
            sample = "Posterior"
        elif point is not None:
            points = [point]
            sample = "Point"
        else:
            points = self._prior(seed, prior_draws)
            sample = "Prior"
        w = _weights(len(points), weights)
        values = np.array([project(p) for p in points])
        if index is None:
            d = np.abs(values - _quantile(values, 0.5, w))
            if w is not None:
                d[w == 0] = np.inf
            index = int(np.nanargmin(d))
        if not 0 <= index < len(points):
            raise IndexError("draw index out of range")
        anchor = dict(point if point is not None else points[index])
        held = tuple(fixed or ())
        for name, value in (fixed or {}).items():
            key, component = _component(name)
            if (key, component) == (field, ix):
                raise ValueError("cannot fix the varying coordinate")
            if key not in self.domains or not math.isfinite(value):
                raise ValueError(f"invalid fixed value for {name}")
            domain = self.domains[key]
            while domain["set"] == "cartpow":
                domain = domain["of"]
            kind = domain["set"]
            dtype = (
                bool
                if kind == "booleans"
                else int
                if kind in {"integers", "nonnegintegers", "posintegers"}
                else float
            )
            lower, upper = _limits(domain) or (-math.inf, math.inf)
            if kind in {"nonnegintegers", "posintegers"}:
                lower = float(kind == "posintegers")
            if (
                dtype(value) != value
                or not lower <= value <= upper
                or (kind == "posreals" and value == 0)
            ):
                raise ValueError(f"invalid fixed value for {name}")
            column = np.array(anchor[key], dtype=dtype, copy=True)
            _scalar(column, component)
            column[component] = value
            anchor[key] = column
        at, u, lo, hi, discrete = _path(self.domains[field], anchor, vary, adjust, held)
        if grid is None:
            if bounds is None:
                inputs = np.array([_scalar(p[field], ix) for p in points])
                a, b = (_quantile(inputs, q, w) for q in quantiles)
                pad = (b - a) / 2 or max(abs(u) / 2, 3 if discrete else 1)
                lo = max(lo, min(a - pad, u))
                hi = min(hi, max(b + pad, u))
                if not np.isfinite(project(at(lo))):
                    lo = min(a, u)
                if not np.isfinite(project(at(hi))):
                    hi = max(b, u)
            else:
                lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
            if lo >= hi or count < 3:
                raise ValueError("choose increasing bounds and at least three points")
            raw = np.linspace(lo, hi, count)
            if lo <= u <= hi:
                raw = np.append(raw, u)
            grid = np.unique(np.rint(raw) if discrete else raw)
        g = np.asarray(grid, dtype=float)
        if (
            g.ndim != 1
            or len(g) < 2
            or not np.all(np.diff(g) > 0)
            or g[0] < lo
            or g[-1] > hi
            or not np.isfinite(g).all()
            or (discrete and np.any(g != np.rint(g)))
        ):
            raise ValueError("supply increasing grid points inside the input's support")
        samples = [at(float(v)) for v in g]
        generated = (
            np.array([project(p) for p in samples]) if quantity != vary else None
        )
        x = g
        correction = None
        if (
            generated is not None
            and np.isfinite(generated).all()
            and (np.all(np.diff(generated) > 0) or np.all(np.diff(generated) < 0))
        ):
            x = generated
            if transform and not discrete:

                def jac(v: float) -> float:
                    h = np.cbrt(np.finfo(float).eps) * max(abs(v), float(np.ptp(g)))
                    a, b = max(lo, v - h), min(hi, v + h)
                    return -np.log(abs((project(at(b)) - project(at(a))) / (b - a)))

                change = np.array([jac(float(v)) for v in g]) - jac(u)
                if np.isfinite(change).all():
                    correction = change
        base = self.evaluate(anchor)
        if not np.isfinite(float(base["total"])):
            raise ValueError("choose an anchor with finite log density")
        scores = [self.evaluate(p) for p in samples]

        def trace(y: Array) -> Trace:
            blank = np.full_like(y, np.nan)
            if discrete or len(x) < 3:
                return Trace(y, blank, blank)
            left = np.diff(y) / np.diff(x)
            curv = 2 * np.diff(left) / (x[2:] - x[:-2])
            slope = left[:-1] + curv * (x[1:-1] - x[:-2]) / 2
            return Trace(
                y,
                np.r_[
                    left[0] - curv[0] * (x[1] - x[0]) / 2,
                    slope,
                    left[-1] + curv[-1] * (x[-1] - x[-2]) / 2,
                ],
                np.pad(curv, 1, mode="edge"),
            )

        def delta(name: str) -> Array:
            y = np.asarray([s[name] for s in scores], dtype=float) - np.asarray(
                base[name]
            )
            if correction is not None and name in {"total", "prior"}:
                y += correction
            return y

        rows: list[Term] = []

        def append(part: str, binding: str, y: Array, row: int | None) -> None:
            source = self.model.bindings.get(binding)
            groups = tuple(
                label
                for label, filters in self.analysis.get("groups", {}).items()
                if any(
                    f["binding"] == binding
                    and ("rows" not in f or (row or 1) in f["rows"])
                    for f in filters
                )
            )
            rows.append(
                Term(
                    part,
                    binding,
                    self.analysis.get("labels", {}).get(binding, binding),
                    row,
                    source.location.line if source and source.location else None,
                    groups,
                    trace(y),
                )
            )

        for j, (part, binding) in enumerate(self.terms):
            terms = delta(f"term{j}").reshape(len(g), -1)
            for i, y in enumerate(terms.T):
                append(part, binding, y, i + 1 if terms.shape[1] > 1 else None)
        if correction is not None:
            append(
                "prior" if "prior" in base else "joint",
                "Change of variables",
                correction,
                None,
            )
        return Scan(
            quantity,
            vary,
            g,
            x,
            generated,
            correction is not None,
            anchor,
            index,
            sample,
            values,
            trace(delta("total")),
            trace(delta("prior")) if "prior" in base else None,
            trace(delta("likelihood")) if "likelihood" in base else None,
            tuple(rows),
            adjust,
            held,
        )
