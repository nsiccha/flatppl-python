"""Compiler regressions checked through executed values and independent JAX oracles."""

import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flatppl import CompilationError, flatppl


def test_mixed_width_gradient_respects_lowering_target() -> None:
    inputs = """
        a = elementof(reals)
        x = elementof(cartpow(reals, 40))
        inputs = (a, x)
    """
    model = flatppl(
        inputs
        + """
        step(state, v) = tanh(state) + v
        outputs = sum(scan(step, a, x))
    """
    )
    a = jnp.float32(0.5)
    x = jnp.linspace(-0.2, 0.2, 40, dtype=jnp.float32)

    def reference(a: jax.Array, x: jax.Array) -> jax.Array:
        def step(state: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
            value = jnp.tanh(state) + v
            return value, value

        return jnp.sum(jax.lax.scan(step, a, x)[1])

    expected = jax.grad(reference, argnums=(0, 1))(a, x)
    for target in ("gpu", "cpu"):
        function = model.compile(target=target)
        gradient = jax.jit(jax.grad(function, argnums=(0, 1)))
        assert ("stablehlo.optimization_barrier" in gradient.lower(a, x).as_text()) == (
            target == "gpu"
        )
        for actual, wanted in zip(gradient(a, x), expected, strict=True):
            np.testing.assert_allclose(actual, wanted, rtol=2e-5)
    straight = flatppl(inputs + "outputs = a * sum(x .* x)").compile(target="gpu")
    lowered = jax.jit(jax.grad(straight, argnums=(0, 1))).lower(a, x)
    assert "stablehlo.optimization_barrier" not in lowered.as_text()


def test_matrix_exponential_zero_and_noncommuting_derivatives() -> None:
    from jax.experimental import checkify

    function = flatppl("""
        e = standard_module("ext-linear-algebra", "0.1")
        A = external(cartpow(reals, [2, 2]))
        inputs = A
        outputs = e.matexp(A)
    """).compile()
    points = jnp.array([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])
    error, values = jax.jit(checkify.checkify(jax.vmap(function)))(points)
    error.throw()
    np.testing.assert_allclose(values, [np.eye(2), np.diag([1.0, math.e])], rtol=2e-6)
    gradient = jax.grad(lambda a: jnp.sum(function(a)))
    error, gradients = jax.jit(checkify.checkify(jax.vmap(gradient)))(points)
    error.throw()
    np.testing.assert_allclose(
        gradients,
        np.array([[[1, 1], [1, 1]], [[1, math.e - 1], [math.e - 1, math.e]]]),
        rtol=2e-6,
    )


@pytest.mark.parametrize("dtype,tolerance", [("float32", 2e-5), ("float64", 2e-12)])
@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_matrix_exponential_nilpotent_adjoint(
    dtype: str, tolerance: float, target: Literal["cpu", "gpu"]
) -> None:
    with jax.enable_x64():
        function = flatppl("""
            e = standard_module("ext-linear-algebra", "0.1")
            A = external(cartpow(reals, [6, 6]))
            inputs = A
            outputs = e.matexp(A)
        """).compile(dtype=dtype, target=target)
        # N^6=0 gives finite exact series for exp(N) and its full adjoint.
        point = np.diag(np.arange(1, 6) / 2, k=1)
        cotangent = np.arange(36).reshape(6, 6) / 36 - 0.5
        powers = [np.linalg.matrix_power(point, k) for k in range(6)]
        expected = sum(power / math.factorial(k) for k, power in enumerate(powers))
        expected_gradient = sum(
            left.T @ cotangent @ right.T / math.factorial(i + j + 1)
            for i, left in enumerate(powers)
            for j, right in enumerate(powers)
        )
        x = jnp.asarray(point, dtype=dtype)
        g = jnp.asarray(cotangent, dtype=dtype)
        values = jax.jit(function)(x)
        gradient = jax.jit(jax.grad(lambda a: jnp.sum(function(a) * g)))(x)
        np.testing.assert_allclose(values, expected, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(
            gradient, expected_gradient, rtol=tolerance, atol=tolerance
        )


def test_eigh_vector_derivatives_at_a_diagonal_matrix() -> None:
    # Every off-diagonal entry of a diagonal matrix is exactly zero. A Jacobi
    # rotation built only from rotated nonzero entries is then constant in the
    # matrix, which zeroes the eigenvector derivatives there.
    with jax.enable_x64():
        function = flatppl("""
            e = standard_module("ext-linear-algebra", "0.1")
            A = external(cartpow(reals, [4, 4]))
            inputs = A
            outputs = e.eigh(A).vectors
        """).compile(dtype="float64")
        rng = np.random.default_rng(7)
        weights = jnp.asarray(rng.normal(size=4))
        scales = jnp.arange(1, 5) / 4
        direction = rng.normal(size=(4, 4))
        direction = jnp.asarray(direction + direction.T)

        # The weighted squared projections do not depend on eigenvector signs.
        def objective(vectors: jax.Array) -> jax.Array:
            return jnp.sum(scales * (weights @ vectors) ** 2)

        def compiled(a: jax.Array) -> jax.Array:
            return objective(function(a))

        def oracle(a: jax.Array) -> jax.Array:
            return objective(jnp.linalg.eigh(a)[1])

        diagonal = jnp.diag(jnp.array([1.0, 2.0, 3.5, 5.0]))
        for point in (diagonal, diagonal + 0.1 * direction):
            expected = jax.jvp(oracle, (point,), (direction,))[1]
            reverse = jnp.sum(jax.grad(compiled)(point) * direction)
            forward = jax.jvp(compiled, (point,), (direction,))[1]
            assert abs(float(expected)) > 0.05
            np.testing.assert_allclose(reverse, expected, rtol=1e-10)
            np.testing.assert_allclose(forward, expected, rtol=1e-10)


def test_uniform_unitinterval_scores_boundaries_and_batches() -> None:
    function = flatppl("""
        point = external(reals)
        inputs = point
        outputs = logdensityof(Uniform(unitinterval), point)
    """).compile()
    points = jnp.array([-0.25, 0.0, 0.5, 1.0, 1.25])
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(function))(points), [-np.inf, 0.0, 0.0, 0.0, -np.inf]
    )
    np.testing.assert_array_equal(jax.jit(jax.grad(function))(0.5), 0.0)


def test_dirac_tensor_scores_compare_whole_events() -> None:
    for domain, atom in (
        ("cartpow(reals, 2)", jnp.array([1.0, 2.0])),
        ("cartpow(reals, [2, 2])", jnp.array([[1.0, 2.0], [3.0, 4.0]])),
        ("cartpow(cartpow(reals, 2), 2)", jnp.array([[1.0, 2.0], [3.0, 4.0]])),
    ):
        function = flatppl(f"""
            atom = external({domain})
            point = external({domain})
            inputs = (atom, point)
            outputs = logdensityof(Dirac(atom), point)
        """).compile()
        changed = atom.at[(0,) * atom.ndim].add(0.5)
        evaluate = jax.jit(function)
        np.testing.assert_array_equal(evaluate(atom, atom), 0.0)
        np.testing.assert_array_equal(evaluate(atom, changed), -np.inf)
        # The batch extent equals an event extent, so confusing them changes the score.
        mapped = jax.jit(jax.vmap(function, in_axes=(None, 0)))
        np.testing.assert_array_equal(
            mapped(atom, jnp.stack([atom, changed])), [0.0, -np.inf]
        )


def test_dirac_record_scores_use_runtime_fields_and_preserve_vmap() -> None:
    function = flatppl("""
        atom = record(a = 9.0, b = [8.0, 7.0])
        point = external(cartprod(a = reals, b = cartpow(reals, 2)))
        inputs = (atom, point)
        outputs = logdensityof(Dirac(atom), point)
    """).compile()
    atom = {"a": jnp.array(1.0), "b": jnp.array([2.0, 3.0])}
    evaluate = jax.jit(function)
    np.testing.assert_array_equal(evaluate(atom, atom), 0.0)
    np.testing.assert_array_equal(
        evaluate(atom, {"a": jnp.array(4.0), "b": atom["b"]}), -np.inf
    )
    np.testing.assert_array_equal(
        evaluate(atom, {"a": atom["a"], "b": jnp.array([2.0, 4.0])}), -np.inf
    )
    points = {"a": jnp.array([1.0, 1.0]), "b": jnp.array([[2.0, 3.0], [2.0, 4.0]])}
    mapped = jax.jit(jax.vmap(function, in_axes=(None, 0)))
    np.testing.assert_array_equal(mapped(atom, points), [0.0, -np.inf])


def test_dirac_iid_vector_events_and_smooth_gradient() -> None:
    function = flatppl("""
        mu = elementof(reals)
        atom = external(cartpow(reals, 2))
        point = external(cartpow(cartpow(reals, 2), 2))
        inputs = (mu, atom, point)
        outputs = logdensityof(Normal(0, 1), mu) + logdensityof(iid(Dirac(atom), 2), point)
    """).compile()
    atom = jnp.array([1.0, 2.0])
    point = jnp.stack([atom, atom])
    value, gradient = jax.jit(jax.value_and_grad(function))(0.5, atom, point)
    np.testing.assert_allclose(
        value, -math.log(2 * math.pi) / 2 - 0.5**2 / 2, rtol=1e-6
    )
    np.testing.assert_allclose(gradient, -0.5, rtol=1e-6)
    np.testing.assert_array_equal(
        jax.jit(function)(0.5, atom, point.at[1, 0].add(0.5)), -np.inf
    )


def test_locscale_eight_schools_scores_and_gradients() -> None:
    function = flatppl("""
        J = 8
        mu ~ Normal(0, 5)
        tau ~ normalize(truncate(Cauchy(0, 5), interval(0, inf)))
        theta ~ iid(locscale(Normal(0, 1), mu, tau), J)
        prior = lawof(record(mu=mu, tau=tau, theta=theta))
        y ~ Normal.(theta, [15, 10, 16, 11, 9, 11, 10, 18])
        K = kernelof(record(y=y), mu=mu, tau=tau, theta=theta)
        L = likelihoodof(K, record(y=[28, 8, -3, 7, -1, 1, 18, 12]))
        posterior = bayesupdate(L, prior)
        mu_point = elementof(reals)
        tau_point = elementof(posreals)
        theta_point = elementof(cartpow(reals, J))
        point = record(mu=mu_point, tau=tau_point, theta=theta_point)
        inputs = (mu_point, tau_point, theta_point)
        outputs = (logdensityof(prior, point), logdensityof(posterior, point))
    """).compile()
    evaluate = jax.jit(function)
    differentiate = jax.jit(jax.jacrev(function, argnums=(0, 1, 2)))
    y = np.array([28, 8, -3, 7, -1, 1, 18, 12])
    sigma = np.array([15, 10, 16, 11, 9, 11, 10, 18])
    theta = jnp.array([-2.0, 0.5, 1.0, 3.0, -1.0, 2.0, 0.0, 4.0])
    for mu, tau in ((0.3, 1.7), (-1.5, 0.6)):
        delta = np.asarray(theta, dtype=np.float64) - mu
        log_normalizer = math.log(2 * math.pi) / 2
        prior = (
            -log_normalizer
            - math.log(5)
            - mu**2 / 50
            + math.log(2 / (5 * math.pi))
            - math.log1p((tau / 5) ** 2)
            - 8 * (log_normalizer + math.log(tau))
            - np.sum(delta**2) / (2 * tau**2)
        )
        residual = y - np.asarray(theta)
        posterior = prior - np.sum(
            log_normalizer + np.log(sigma) + residual**2 / (2 * sigma**2)
        )
        gradient = (
            -mu / 25 + delta.sum() / tau**2,
            -2 * tau / (25 + tau**2) - 8 / tau + np.sum(delta**2) / tau**3,
            -delta / tau**2,
        )
        np.testing.assert_allclose(
            evaluate(mu, tau, theta), [prior, posterior], rtol=2e-6
        )
        actual = differentiate(mu, tau, theta)
        for index, expected in enumerate(gradient):
            np.testing.assert_allclose(actual[0][index], expected, rtol=3e-6, atol=2e-6)
            if index == 2:
                expected = expected + residual / sigma**2
            np.testing.assert_allclose(actual[1][index], expected, rtol=3e-6, atol=2e-6)


def test_dotted_affine_pushfwd_scores_and_gradients() -> None:
    for scale, shift in ((2.0, 0.5), (0.4, -1.25)):
        function = flatppl(f"""
            J = 3
            ls = x -> (x .* {scale}) .+ {shift}
            point = elementof(cartpow(reals, J))
            inputs = point
            outputs = logdensityof(pushfwd(ls, iid(Normal(0, 1), J)), point)
        """).compile()
        for point in ([0.3, -0.7, 2.5], [-2.0, 1.1, 3.4]):
            x = jnp.array(point)
            np.testing.assert_allclose(
                jax.jit(function)(x),
                jax.scipy.stats.norm.logpdf(x, shift, scale).sum(),
                rtol=2e-6,
            )
            np.testing.assert_allclose(
                jax.jit(jax.grad(function))(x),
                -(np.asarray(point) - shift) / scale**2,
                rtol=3e-6,
                atol=2e-6,
            )


def test_lambda_capturing_a_draw_is_refused() -> None:
    with pytest.raises(CompilationError, match="cannot capture draw `tau`"):
        flatppl("""
            J = 8
            mu ~ Normal(0, 5)
            tau ~ normalize(truncate(Cauchy(0, 5), interval(0, inf)))
            ls = x -> (x .* tau) .+ mu
            theta ~ pushfwd(ls, iid(Normal(0, 1), J))
            point = elementof(cartpow(reals, J))
            inputs = point
            outputs = logdensityof(lawof(theta), point)
        """).compile()


def test_boundary_leaving_a_free_elementof_is_refused() -> None:
    with pytest.raises(
        CompilationError, match="must cover every remaining `elementof`"
    ):
        flatppl("""
            z = elementof(reals)
            w = elementof(reals)
            a = z + 10.0*w
            h = functionof(a, w=w)
            inputs = (z, w)
            outputs = h(2.0)
        """).compile()


def test_zero_axis_locscale_broadcast_scores_and_gradients() -> None:
    function = flatppl("""
        mu = elementof(reals)
        tau = elementof(reals)
        x = elementof(reals)
        dotted = locscale.(Normal(0, 1), mu, tau)
        explicit = broadcast(locscale, Normal(0, 1), mu, tau)
        ordinary = locscale(Normal(0, 1), mu, tau)
        inputs = (mu, tau, x)
        outputs = (logdensityof(dotted, x), logdensityof(explicit, x),
                   logdensityof(ordinary, x))
    """).compile()
    evaluate = jax.jit(function)
    differentiate = jax.jit(jax.jacrev(function, argnums=(0, 1, 2)))
    for mu, tau, x in ((0.3, 1.7, -0.5), (-1.5, -0.6, 2.0)):
        delta = x - mu
        expected = (
            -math.log(2 * math.pi) / 2 - math.log(abs(tau)) - delta**2 / (2 * tau**2)
        )
        gradient = (delta / tau**2, -1 / tau + delta**2 / tau**3, -delta / tau**2)
        np.testing.assert_allclose(evaluate(mu, tau, x), [expected] * 3, rtol=2e-6)
        for actual in differentiate(mu, tau, x):
            np.testing.assert_allclose(actual, gradient, rtol=3e-6, atol=2e-6)


def test_reified_functions_follow_derived_bindings_and_preserve_scope() -> None:
    function = flatppl("""
        z = elementof(reals)
        w = elementof(reals)
        a = z + 10.0*w
        h = functionof(a, z=z, w=w)
        b = a + h(z, 2.0)
        f = functionof(b, z=z, w=w)
        twice = functionof(2.0*a, z=z, a=a)
        inputs = (z, w)
        outputs = (f(z=w, w=z), f(z=z+1.0, w=w), twice(z=100.0, a=3.0))
    """).compile()
    values = function(3.0, 5.0)
    np.testing.assert_allclose(values, [60.0, 78.0, 6.0])


def test_record_scan_values_and_gradient_match_jax() -> None:
    function = flatppl("""
        alpha = 0.5
        xs = external(cartpow(reals, 3))
        update(state, x, alpha) = record(total=alpha*state.total+x, square=state.square+x^2)
        init = record(total=0, square=0)
        states = scan(update, init, xs, alpha)
        total(state) = state.total
        inputs = (alpha, xs)
        outputs = total.(states)
    """).compile()

    def oracle(alpha: float | jax.Array, xs: jax.Array) -> jax.Array:
        return jax.lax.scan(lambda acc, x: (alpha * acc + x, alpha * acc + x), 0.0, xs)[
            1
        ]

    xs = jnp.array([1.0, -2.0, 3.0])
    for alpha in (0.2, 0.7):
        np.testing.assert_allclose(function(alpha, xs), oracle(alpha, xs), atol=1e-6)
        actual = jax.jit(jax.grad(lambda a: jnp.sum(function(a, xs))))(alpha)
        expected = jax.grad(lambda a: jnp.sum(oracle(a, xs)))(alpha)
        np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_scan_array_state_uses_specialized_callback_types() -> None:
    matrix = flatppl("""
        A = rowstack([[1.0, 2.0], [3.0, 4.0]])
        f = (a, x) -> (A*a) .+ x
        outputs = scan(f, [0.0, 0.0], [1.0, 2.0])
    """).compile()
    np.testing.assert_array_equal(matrix(), [[1, 1], [5, 9]])

    integer = flatppl("""
        f = (a, x) -> [a[1]+x, a[2]-x]
        outputs = scan(f, [0, 0], [1, 2])
    """).compile(autodiff=False)
    np.testing.assert_array_equal(integer(), [[1, -1], [3, -3]])


def test_scan_table_input_and_explicit_boundary() -> None:
    function = flatppl("""
        data = external(cartpow(cartprod(x=reals, y=reals), 3))
        update = (state, row) -> state + row.x*row.y
        inputs = data
        outputs = scan(update, 0.0, data)
    """).compile()
    np.testing.assert_array_equal(
        function({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}),
        [4, 14, 32],
    )

    explicit = flatppl("""
        v = elementof(cartpow(reals, 2))
        s = scan((a, y) -> a+y, 0.0, v)
        x = elementof(reals)
        inner = (a, y) -> a .+ y
        next = scan(inner, s, [1.0, 2.0])[2] .+ x
        f = functionof(next, state=s, input=x)
        outputs = scan(f, [0.0, 0.0], [1.0, 2.0])
    """).compile()
    np.testing.assert_array_equal(explicit(), [[4, 4], [9, 9]])


def test_scan_extent_keeps_one_step_body() -> None:
    operation_counts = []
    for size in (2, 129, 257):
        function = flatppl(f"""
            alpha = elementof(reals)
            xs = external(cartpow(reals, {size}))
            update(state, x, alpha) = alpha*state+x
            inputs = (alpha, xs)
            outputs = scan(update, 0, xs, alpha)
        """).compile()
        xs = jnp.linspace(-0.5, 0.5, size)

        actual = jax.jit(jax.value_and_grad(lambda a: function(a, xs).sum()))(0.7)
        # Each input contributes a finite geometric series to the sum of states.
        # Use float64 sums to avoid comparing two different float32 AD roundoffs.
        alpha = np.float64(np.float32(0.7))
        n = size - np.arange(size)
        weights = (1 - alpha**n) / (1 - alpha)
        derivatives = (1 - n * alpha ** (n - 1) + (n - 1) * alpha**n) / (1 - alpha) ** 2
        values = np.asarray(xs, dtype=np.float64)
        expected = (values @ weights, values @ derivatives)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        # Short scans can unroll. Compare the loop body at two long extents.
        if size > 2:
            hlo = function.stablehlo
            assert hlo.count("stablehlo.while") == 1
            assert hlo.count("stablehlo.multiply") == 1
            operation_counts.append(hlo.count("stablehlo."))
    assert operation_counts[0] == operation_counts[1]


def test_indefinite_diagonal_metric_contractions_and_output_raising() -> None:
    function = flatppl("""
        g = rowstack([[2.0, 0.0], [0.0, -3.0]])
        v = elementof(cartpow(reals, 2))
        A = rowstack([[1.0, 2.0], [3.0, 4.0]])
        g: norm[] := v[.i^]*v[.i_]
        g: composed[.i^, .k_] := A[.i^, .j_]*A[.j^, .k_]
        g: interaction[] := v[.i_]*A[.i^, .j^]*v[.j_]
        inputs = v
        outputs = (norm, composed, interaction)
    """).compile()
    inverse = jnp.diag(jnp.array([0.5, -1 / 3]))
    matrix = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    point = jnp.array([0.75, -1.5])
    norm, composed, interaction = function(point)
    np.testing.assert_allclose(norm, point @ inverse @ point, atol=1e-6)
    np.testing.assert_allclose(composed, matrix @ inverse @ matrix, atol=1e-6)

    def oracle(v: jax.Array) -> jax.Array:
        return v @ inverse @ matrix @ inverse @ v

    np.testing.assert_allclose(interaction, oracle(point), atol=1e-6)
    tangent = jnp.array([0.25, -0.75])
    actual = jax.jvp(function, (point,), (tangent,))[1][2]
    expected = jax.jvp(oracle, (point,), (tangent,))[1]
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_cartesian_membership_checks_each_closed_interval() -> None:
    function = flatppl("""
        p = elementof(cartpow(reals, 2))
        inputs = p
        outputs = ifelse(p in cartprod(interval(-1.0, 2.0), interval(3.0, 5.0)), 1.0, 0.0)
    """).compile(autodiff=False)
    for point in ((-1, 3), (2, 5), (0, 4), (-2, 4), (0, 6), (0, np.nan)):
        expected = -1 <= point[0] <= 2 and 3 <= point[1] <= 5
        assert bool(function(point)) == expected


def test_special_functions_error_functions_values_and_gradients() -> None:
    # mpmath at 40 digits, computed outside the engine. Columns: erf, erfc,
    # erfcx and their derivatives, 2/sqrt(pi)*exp(-x^2) and 2x*erfcx(x) - 2/sqrt(pi).
    oracle = {
        -1.3: (
            (-0.93400794494065244, 1.9340079449406524, 10.481318741176322),
            (0.20820798679606968, -0.20820798679606968, -28.37980789415395),
        ),
        0.0: (
            (0.0, 1.0, 1.0),
            (1.1283791670955126, -1.1283791670955126, -1.1283791670955126),
        ),
        0.7: (
            (0.67780119383741847, 0.32219880616258153, 0.52593033734944094),
            (0.69127486041053857, -0.69127486041053857, -0.39207669480629526),
        ),
        # erfcx switches to its continued fraction at 2.5.
        3.0: (
            (0.99997790950300141, 2.2090496998585441e-5, 0.17900115118138995),
            (1.3925305194674785e-4, -1.3925305194674785e-4, -0.054372260007172871),
        ),
        # 1 - erf(10) is 0, so erfc must not be lowered through erf.
        10.0: (
            (1.0, 2.0884875837625448e-45, 0.056140992743822586),
            (4.1976562313544169e-44, -4.1976562313544169e-44, -0.0055593122190608567),
        ),
    }
    check_special_functions("(sf.erf(x), sf.erfc(x), sf.erfcx(x))", oracle)


def test_special_functions_polygammas_values_and_gradients() -> None:
    # mpmath at 40 digits, computed outside the engine. Columns: digamma,
    # polygamma(1, x), polygamma(2, x) and their derivatives in x, polygamma(1..3, x).
    oracle = {
        0.3: (
            (-3.502524222200133, 12.24536454610773, -75.272536588726031),
            (12.24536454610773, -75.272536588726031, 743.14176465504967),
        ),
        1.7: (
            (0.20854787487349396, 0.79323283016399838, -0.60408908410345899),
            (0.79323283016399838, -0.60408908410345899, 0.88956200662431632),
        ),
        5.0: (
            (1.5061176684318005, 0.22132295573711533, -0.048789732245114497),
            (0.22132295573711533, -0.048789732245114497, 0.021427828192755075),
        ),
        100.0: (
            (4.6001618527380874, 0.010050166663333571, -0.00010100499983335),
            (0.010050166663333571, -0.00010100499983335, 2.030199990001333e-6),
        ),
    }
    check_special_functions(
        "(sf.digamma(x), sf.polygamma(1, x), sf.polygamma(2, x))", oracle
    )


def check_special_functions(
    outputs: str,
    oracle: dict[float, tuple[tuple[float, ...], tuple[float, ...]]],
) -> None:
    with jax.enable_x64():
        function = flatppl(f"""
            sf = standard_module("special-functions", "0.1")
            x = elementof(reals)
            inputs = x
            outputs = {outputs}
        """).compile(dtype="float64")
        evaluate = jax.jit(function)
        derivative = jax.jit(jax.jacfwd(function))
        for x, (values, gradients) in oracle.items():
            point = jnp.asarray(x, dtype=jnp.float64)
            np.testing.assert_allclose(evaluate(point), values, rtol=1e-14, atol=0)
            np.testing.assert_allclose(derivative(point), gradients, rtol=1e-14, atol=0)


def test_complex_interference_values_and_gradient() -> None:
    function = flatppl("""
        x = elementof(reals)
        inputs = x
        amplitude = (x + 2.0*im) * cis(0.7) + 0.3
        outputs = abs2(amplitude)
    """).compile()

    def oracle(x: float) -> jax.Array:
        return jnp.abs((x + 2j) * jnp.exp(0.7j) + 0.3) ** 2

    for x in (-2.0, 0.5, 3.0):
        actual = jax.jit(jax.value_and_grad(function))(x)
        expected = jax.value_and_grad(oracle)(x)
        np.testing.assert_allclose(actual, expected, atol=3e-6)


def test_empty_selection_in_scan_preserves_values_and_batched_gradients() -> None:
    function = flatppl("""
        x = elementof(reals)
        empty = filter(value -> false, [x])
        step(state, value) = record(memory = state.memory, total = state.total + value)
        states = scan(step, record(memory = empty, total = x*x), [1.0, 2.0])
        inputs = x
        outputs = sum(states.total) + lengthof(empty) + sum(indicesof(empty))
    """).compile()
    points = jnp.array([-0.5, 2.0])
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(function)))(points)
    np.testing.assert_allclose(values, 2 * points**2 + 4, atol=1e-6)
    np.testing.assert_allclose(gradients, 4 * points, atol=1e-6)


def test_mapped_tile_and_scatter_keep_cells_separate() -> None:
    model = flatppl("""
        v = elementof(cartpow(reals, 3))
        indices = elementof(cartpow(integers, 3))
        inputs = (v, indices)
        tiles = broadcast(x -> tile([x, x + 1.0], 3), v)
        counts = broadcast(i -> scatter(1.0, 3, i), indices)
        sums = broadcast(x -> scatter([x, x + 1.0], 3, [2, 2]), v)
        outputs = (tiles, counts, sums)
    """)
    values = np.array([1.0, -2.0, 4.0], dtype=np.float32)
    indices = np.array([3, 1, 3], dtype=np.int32)
    tiles, counts, sums = model.compile(autodiff=False)(values, indices)
    np.testing.assert_array_equal(
        tiles, np.tile(np.stack([values, values + 1], axis=1), (1, 3))
    )
    np.testing.assert_array_equal(counts, np.eye(3)[indices - 1])
    np.testing.assert_array_equal(sums, (2 * values[:, None] + 1) * np.array([0, 1, 0]))
