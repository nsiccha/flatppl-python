from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify

from flatppl import flatppl


def test_unrepresentable_chart_images_reject_proposals_and_preserve_model_errors() -> (
    None
):
    query = flatppl("""
        s = standard_module("special-functions", "0.1")
        x = elementof(posreals)
        inputs = x
        outputs = log(s.gammaincc(1.0, x - 2.0))
    """)
    with jax.enable_x64(True):
        chart = query.compile_transformed(logdensity=True, dtype="float64")
        evaluate = jax.value_and_grad(chart.unconstrained)
        batched = jax.jit(checkify.checkify(jax.vmap(evaluate)))
        error, (values, gradients) = batched(jnp.asarray([-1000.0, 1.0, 1000.0]))
        error.throw()
        # Q(1, x - 2) = exp(2 - x). The forward log-Jacobian is the free coordinate.
        np.testing.assert_allclose(values, [-np.inf, 3.0 - np.e, -np.inf])
        np.testing.assert_allclose(gradients, [0.0, 1.0 - np.e, 0.0])
        error, _ = jax.jit(checkify.checkify(evaluate))(jnp.asarray(0.0))
        with pytest.raises(checkify.JaxRuntimeError, match="declared domain"):
            error.throw()
        error, _ = jax.jit(checkify.checkify(chart.constrained))(jnp.asarray(1.0))
        with pytest.raises(checkify.JaxRuntimeError, match="declared domain"):
            error.throw()


def ordered(u: jax.Array) -> jax.Array:
    return jnp.concatenate((u[:1], u[0] + jnp.cumsum(jnp.exp(u[1:]))))


def zerosum(u: jax.Array) -> jax.Array:
    return jnp.concatenate((u, -jnp.sum(u, keepdims=True)))


def simplex(u: jax.Array) -> jax.Array:
    # Independent stick construction, including the reference's centering.
    remainder = jnp.ones((), dtype=u.dtype)
    parts = []
    for index in range(u.size):
        fraction = jax.nn.sigmoid(u[index] - jnp.log(u.size - index))
        parts.append(remainder * fraction)
        remainder = remainder * (1 - fraction)
    return jnp.stack([*parts, remainder])


CHARTS: list[tuple[str, Any, Callable[[jax.Array], jax.Array]]] = [
    ("reals", 0.3, lambda u: u),
    ("posreals", 0.3, jnp.exp),
    ("nonnegreals", 0.3, jnp.exp),
    ("unitinterval", 0.3, jax.nn.sigmoid),
    ("interval(-2, 3)", 0.3, lambda u: -2 + 5 * jax.nn.sigmoid(u)),
    ("interval(-2, inf)", 0.3, lambda u: -2 + jnp.exp(u)),
    ("interval(-inf, 3)", 0.3, lambda u: 3 - jnp.exp(u)),
    ("interval(-inf, inf)", 0.3, lambda u: u),
    ("ordered(1)", [0.3], ordered),
    ("ordered(3)", [0.3, -0.7, 0.4], ordered),
    ("zerosum(3)", [0.3, -0.7], zerosum),
    ("stdsimplex(2)", [0.3], simplex),
    ("stdsimplex(4)", [0.3, -0.7, 0.4], simplex),
    ("cartpow(posreals, [2, 2])", [[0.3, -0.7], [0.4, -0.2]], jnp.exp),
    (
        "cartprod(posreals, unitinterval)",
        [0.3, -0.7],
        lambda u: jnp.stack((jnp.exp(u[0]), jax.nn.sigmoid(u[1]))),
    ),
]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("domain,free,chart", CHARTS, ids=[c[0] for c in CHARTS])
def test_charts_match_free_coordinate_jacobians_and_batch_gradients(
    domain: str, free: Any, chart: Callable[[jax.Array], jax.Array], dtype: str
) -> None:
    with jax.enable_x64(dtype == "float64"):
        u = jnp.asarray(free, dtype=dtype)
        scalar = u.ndim == 0
        query = flatppl(
            f"p = elementof({domain})\ninputs = p\n"
            f"outputs = {'-p * p' if scalar else '-sum(p .* p)'}"
        )
        target = query.compile_transformed(logdensity=True, dtype=dtype)

        def reference(point: jax.Array) -> jax.Array:
            x = chart(point)

            # The first n-1 components are coordinates for simplex and zerosum.
            # Square charts use all components, including every matrix cell.
            def coordinates(flat: jax.Array) -> jax.Array:
                return chart(flat.reshape(point.shape)).ravel()[: point.size]

            jacobian = jax.jacfwd(coordinates)(point.ravel())
            return -jnp.sum(x * x) + jnp.linalg.slogdet(jacobian)[1]

        tolerance = 3e-6 if dtype == "float32" else 2e-12
        constrained = target.constrain(u)
        np.testing.assert_allclose(
            constrained, chart(u), rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            target.unconstrain(constrained), u, rtol=tolerance, atol=tolerance
        )
        batch = jnp.stack((u, u + 0.1, u - 0.2))
        actual = jax.jit(jax.vmap(jax.value_and_grad(target.unconstrained)))(batch)
        expected = jax.jit(jax.vmap(jax.value_and_grad(reference)))(batch)
        for found, wanted in zip(actual, expected, strict=True):
            np.testing.assert_allclose(found, wanted, rtol=tolerance, atol=tolerance)


def test_nested_records_keep_outputs_and_add_density_correction_once() -> None:
    query = flatppl("""
    p = elementof(cartprod(a = posreals, sub = cartprod(b = unitinterval),
                          c = zerosum(3)))
    inputs = p
    outputs = -p.a * p.a - p.sub.b * p.sub.b - sum(p.c .* p.c)
    """)
    ordinary = query.compile_transformed()
    density = query.compile_transformed(logdensity=True)
    free: dict[str, Any] = {"a": 0.3, "sub": {"b": -0.7}, "c": jnp.array([0.4, -0.2])}
    point = ordinary.constrain(free)
    value = ordinary.constrained(point)
    np.testing.assert_allclose(ordinary.unconstrained(free), value, rtol=2e-6)
    correction = free["a"] - jax.nn.softplus(-free["sub"]["b"])
    correction -= jax.nn.softplus(free["sub"]["b"])
    np.testing.assert_allclose(
        density.unconstrained(free), value + correction, rtol=2e-6
    )
    for found, wanted in zip(
        jax.tree.leaves(ordinary.unconstrain(point)), jax.tree.leaves(free), strict=True
    ):
        np.testing.assert_allclose(found, wanted, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_complex_scalar_chart_has_unit_volume_and_real_gradients(dtype: str) -> None:
    with jax.enable_x64(dtype == "float64"):
        target = flatppl("""
            z = elementof(complexes)
            inputs = z
            outputs = -(real(z) - 1)^2 - 2 * (imag(z) + 2)^2
        """).compile_transformed(logdensity=True, dtype=dtype)
        free = jnp.asarray([[0.25, -0.5], [-0.75, 1.25]], dtype=dtype)
        constrain = jax.jit(jax.vmap(target.constrain))
        unconstrain = jax.jit(jax.vmap(target.unconstrain))
        points = constrain(free)
        np.testing.assert_array_equal(points, free[:, 0] + 1j * free[:, 1])
        np.testing.assert_array_equal(unconstrain(points), free)

        values, gradients = jax.jit(jax.vmap(jax.value_and_grad(target.unconstrained)))(
            free
        )
        a, b = free[:, 0] - 1, free[:, 1] + 2
        np.testing.assert_array_equal(values, -a * a - 2 * b * b)
        np.testing.assert_array_equal(values, jax.vmap(target.constrained)(points))
        np.testing.assert_array_equal(gradients, jnp.stack((-2 * a, -4 * b), axis=-1))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fixed_likelihood_keeps_transformed_values_and_batched_gradients(
    dtype: str,
) -> None:
    with jax.enable_x64(dtype == "float64"):
        target = flatppl("""
        p = elementof(cartprod(reals, posreals))
        inputs = p
        outputs = logdensityof(iid(Normal(p[1], p[2]), 4), [0.17, 0.31, 1.19, 2.73])
        """).compile_transformed(logdensity=True, dtype=dtype)
        observations = jnp.array([0.17, 0.31, 1.19, 2.73], dtype=dtype)

        def reference(u: jax.Array) -> jax.Array:
            scale = jnp.exp(u[1])
            residual = (observations - u[0]) / scale
            scores = -0.5 * residual**2 - u[1] - 0.5 * jnp.log(2 * jnp.pi)
            return jnp.sum(scores) + u[1]

        points = jnp.array([[0.7, 0.3], [-0.4, -0.2], [1.2, 0.8]], dtype=dtype)
        actual = jax.jit(jax.vmap(jax.value_and_grad(target.unconstrained)))(points)
        expected = jax.jit(jax.vmap(jax.value_and_grad(reference)))(points)
        tolerance = 3e-6 if dtype == "float32" else 2e-12
        for found, wanted in zip(actual, expected, strict=True):
            np.testing.assert_allclose(found, wanted, rtol=tolerance, atol=tolerance)


def test_vector_products_keep_separate_constrained_and_free_offsets() -> None:
    target = flatppl("""
    p = elementof(cartprod(zerosum(3), ordered(2)))
    inputs = p
    outputs = -sum(p .* p)
    """).compile_transformed(logdensity=True)
    u = jnp.array([0.3, -0.7, 0.4, -0.2])
    x = jnp.concatenate((zerosum(u[:2]), ordered(u[2:])))
    np.testing.assert_allclose(target.constrain(u), x, atol=1e-7)
    np.testing.assert_allclose(target.unconstrain(x), u, atol=1e-7)
    np.testing.assert_allclose(target.unconstrained(u), -jnp.sum(x * x) + u[-1])


def test_complex_vector_products_interleave_free_coordinates() -> None:
    target = flatppl("""
        p = elementof(cartprod(cartpow(complexes, 2), cartpow(posreals, 1)))
        inputs = p
        outputs = p
    """).compile_transformed()
    free = jnp.array([1.0, -2.0, 0.25, 3.0, np.log(2.0)], dtype=jnp.float32)
    point = jnp.array([1 - 2j, 0.25 + 3j, 2.0 + 0j], dtype=jnp.complex64)
    np.testing.assert_allclose(jax.jit(target.constrain)(free), point, rtol=2e-6)
    np.testing.assert_allclose(jax.jit(target.unconstrain)(point), free, rtol=2e-6)


def test_interval_tails_have_finite_density_gradients_without_clipping() -> None:
    target = flatppl("""
    p = elementof(unitinterval)
    inputs = p
    outputs = 0.0
    """).compile_transformed(logdensity=True)
    tails = jnp.array([-40.0, 40.0])
    values, gradients = jax.vmap(jax.value_and_grad(target.unconstrained))(tails)
    np.testing.assert_allclose(values, -40.0)
    np.testing.assert_allclose(gradients, [1.0, -1.0])
    np.testing.assert_array_equal(target.unconstrain(0.0), -jnp.inf)
    np.testing.assert_array_equal(target.unconstrain(1.0), jnp.inf)


@pytest.mark.parametrize(("dtype", "tail"), [("float32", 120.0), ("float64", 800.0)])
def test_rounded_simplex_weights_keep_finite_density_gradients(
    dtype: str, tail: float
) -> None:
    with jax.enable_x64(dtype == "float64"):
        target = flatppl("""
            p = elementof(stdsimplex(2))
            inputs = p
            outputs = 0.0
        """).compile_transformed(logdensity=True, dtype=dtype)
        coordinates = jnp.array([[-tail], [tail]], dtype=dtype)
        values, gradients = jax.vmap(jax.value_and_grad(target.unconstrained))(
            coordinates
        )
        np.testing.assert_array_equal(
            jax.vmap(target.constrain)(coordinates), [[0, 1], [1, 0]]
        )
        np.testing.assert_allclose(values, -tail)
        np.testing.assert_allclose(gradients, [[1.0], [-1.0]])


def test_simplex_inverse_keeps_small_positive_tails() -> None:
    target = flatppl("""
    p = elementof(stdsimplex(4))
    inputs = p
    outputs = p
    """).compile_transformed()
    # This valid point has a prefix that rounds to one in float32.
    x = jnp.array([0.5, 0.5 - 2**-25, 2**-26, 2**-26], dtype=jnp.float32)
    u = target.unconstrain(x)
    expected = jnp.log(x[:3]) - jnp.log(jnp.array([0.5, 2**-25, 2**-26]))
    expected += jnp.log(jnp.array([3, 2, 1]))
    np.testing.assert_allclose(u, expected, rtol=2e-6)
    np.testing.assert_allclose(target.constrain(u), x, rtol=2e-6)


def test_record_products_concatenate_fields_without_flattening_nested_records() -> None:
    target = flatppl("""
    p = elementof(cartprod(cartprod(a = posreals),
                          cartprod(sub = cartprod(b = unitinterval))))
    inputs = p
    outputs = p.a + p.sub.b
    """).compile_transformed()
    free = {"a": 0.3, "sub": {"b": -0.7}}
    expected = jnp.exp(0.3) + jax.nn.sigmoid(-0.7)
    np.testing.assert_allclose(target.unconstrained(free), expected)
    for found, wanted in zip(
        jax.tree.leaves(target.unconstrain(target.constrain(free))),
        jax.tree.leaves(free),
        strict=True,
    ):
        np.testing.assert_allclose(found, wanted, atol=1e-7)


def test_explicit_improper_prior_keeps_transformed_posterior_gradients() -> None:
    target = flatppl("""
    beta = elementof(cartpow(reals, 2))
    sigma ~ Exponential(1)
    proper = lawof((sigma = sigma))
    prior = joint(Lebesgue(cartprod(beta = cartpow(reals, 2))), proper)
    y ~ Normal.(beta, sigma)
    K = kernelof(y, beta, sigma)
    posterior = bayesupdate(likelihoodof(K, [1, 3]), prior)
    p = elementof(cartprod(beta = cartpow(reals, 2), sigma = posreals))
    inputs = p
    outputs = logdensityof(posterior, p)
    """).compile_transformed(logdensity=True)

    def reference(u: dict[str, jax.Array]) -> jax.Array:
        scale = jnp.exp(u["sigma"])
        residual = (jnp.array([1, 3]) - u["beta"]) / scale
        return -scale - u["sigma"] - jnp.log(2 * jnp.pi) - 0.5 * jnp.sum(residual**2)

    points = {
        "beta": jnp.array([[0.5, 2.0], [-0.3, 1.0]]),
        "sigma": jnp.array([0.2, -0.4]),
    }
    actual = jax.jit(jax.vmap(jax.value_and_grad(target.unconstrained)))(points)
    expected = jax.jit(jax.vmap(jax.value_and_grad(reference)))(points)
    for found, wanted in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(found, wanted, rtol=3e-6, atol=3e-6)
