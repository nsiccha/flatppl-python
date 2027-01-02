import gc
import math
import re
import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flatppl import CompilationError, Context, flatppl


def test_inline_posterior_values_and_gradients() -> None:
    example = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "nuts.py"))
    density = example["make_logdensity"]()
    evaluate = jax.jit(jax.value_and_grad(density))
    for theta in (-2.0, -0.25, 0.5, 2.0):
        value, gradient = evaluate({"theta": jnp.float32(theta)})
        expected = -math.log(2 * math.pi) - (theta**2 + (1 - theta) ** 2) / 2
        np.testing.assert_allclose(value, expected, atol=2e-6)
        np.testing.assert_allclose(gradient["theta"], 1 - 2 * theta, atol=2e-6)


def test_product_density_gradient_at_zero_and_value_only_calls() -> None:
    module = flatppl(r"""
        x = elementof(cartpow(reals, 6))
        inputs = x
        mu = prod(x[[1,3,5]]) + 2.0 * prod(x[[2,4,6]]) + x[1]*x[3]*x[5]
        outputs = logdensityof(Normal(mu = mu, sigma = 1.0), 1.0)
    """)
    x = jnp.array([0, 2, 3, 0, 5, 6], dtype=jnp.float32)
    value, gradient = jax.jit(jax.value_and_grad(module.compile()))(x)
    np.testing.assert_allclose(value, -math.log(2 * math.pi) / 2 - 0.5, atol=2e-6)
    np.testing.assert_allclose(gradient, [30, 0, 0, 24, 0, 0], atol=2e-6)
    value_only = module.compile(autodiff=False, optimize_forward=True)
    np.testing.assert_allclose(jax.jit(value_only)(x), value, atol=2e-6)
    with pytest.raises(TypeError):
        jax.grad(value_only)(x)


def test_forward_optimization_preserves_values_and_shared_derivatives() -> None:
    module = flatppl("x = elementof(reals)\ninputs = x\noutputs = exp(x*x)")
    function = module.compile(optimize_forward=True)
    x = jnp.float32(0.25)
    expected = math.exp(float(x) ** 2)
    np.testing.assert_allclose(jax.jit(function)(x), expected, rtol=2e-6)
    np.testing.assert_allclose(function(x), module.compile()(x), rtol=2e-6)
    value, tangent = jax.jit(lambda x: jax.jvp(function, (x,), (jnp.float32(1),)))(x)
    np.testing.assert_allclose(
        [value, tangent], [expected, 2 * float(x) * expected], rtol=2e-6
    )
    joint = jax.jit(jax.value_and_grad(function)).lower(x).compile()
    np.testing.assert_allclose(joint(x), [expected, 2 * float(x) * expected], rtol=2e-6)
    text = joint.as_text()
    assert text is not None
    assert len(re.findall(r"\bexponential\(", text)) == 1


def test_nested_inputs_use_schema_order_and_support_gradients() -> None:
    function = flatppl(r"""
        p = elementof(cartprod(z = reals, a = cartprod(beta = reals, v = cartpow(reals, 2))))
        inputs = p
        outputs = p.z + 10.0 * p.a.beta + 100.0 * sum(p.a.v)
    """).compile()
    point = {
        "a": {"v": jnp.array([3.0, 5.0]), "beta": jnp.float32(2)},
        "z": jnp.float32(7),
    }
    value, gradient = jax.jit(jax.value_and_grad(function))(point)
    np.testing.assert_allclose(value, 827)
    np.testing.assert_allclose(gradient["a"]["v"], [100, 100])
    np.testing.assert_allclose(gradient["a"]["beta"], 10)
    np.testing.assert_allclose(gradient["z"], 1)


def test_declared_order_unused_input_and_nested_outputs() -> None:
    function = flatppl(r"""
        a = elementof(reals)
        b = elementof(reals)
        unused = elementof(reals)
        inputs = (unused, b, a)
        pair = (a, b)
        difference = b - a
        result = record(pair = pair, a = a)
        outputs = (difference, result)
    """).compile()
    difference, record = jax.jit(function)(100.0, 5.0, 2.0)
    np.testing.assert_allclose(difference, 3)
    np.testing.assert_allclose(record["pair"], [2, 5])
    np.testing.assert_allclose(record["a"], 2)
    named = function(a=2.0, unused=-1.0, b=5.0)
    np.testing.assert_allclose(named[0], difference)
    assert [item["name"] for item in function.schema["inputs"]] == ["unused", "b", "a"]
    assert function.schema["output_names"] == ("difference", "result")


def test_promoted_table_data_changes_without_source_io() -> None:
    function = flatppl(r"""
        data = load_data("absent.csv", cartpow(cartprod(x = reals, y = reals), 3))
        inputs = data
        outputs = record(total = sum(data.x), residual = data.y .- data.x, count = lengthof(data))
    """).compile()
    first = function({"y": jnp.array([3.0, 7.0, 5.0]), "x": jnp.array([1.0, 2.0, 3.0])})
    second = function(
        {"x": jnp.array([2.0, 4.0, 6.0]), "y": jnp.array([3.0, 7.0, 5.0])}
    )
    np.testing.assert_allclose(first["total"], 6)
    np.testing.assert_allclose(first["residual"], [2, 5, 2])
    np.testing.assert_allclose(second["total"], 12)
    np.testing.assert_allclose(second["residual"], [1, 3, -1])
    np.testing.assert_array_equal([first["count"], second["count"]], [3, 3])


def test_numpy_vectors_and_pandas_tables_use_query_precision() -> None:
    summarize = flatppl(r"""
        data = external(cartpow(cartprod(x = reals, y = reals), 3))
        inputs = data
        outputs = sum(data.y .- data.x)
    """).compile()
    columns = {"y": np.array([3.0, 7.0, 5.0]), "x": np.array([1.0, 2.0, 3.0])}
    table = pd.DataFrame(columns, index=[4, 2, 9])
    np.testing.assert_allclose(summarize(data=columns), 9)
    np.testing.assert_allclose(summarize(data=table), 9)
    table["x"] *= 2
    np.testing.assert_allclose(summarize(data=table), 3)
    assert summarize(data=table).dtype == jnp.float32


def test_bound_sizes_arrays_and_registered_models_keep_their_snapshots() -> None:
    context = Context()
    source = flatppl(
        r"""
        n = external(posintegers)
        weights = external(cartpow(reals, [2, n]))
        data = external(cartpow(reals, n))
        inputs = data
        outputs = sum(weights * data) / lengthof(data)
    """,
        context=context,
    )
    weights = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    bound = source.set(n=3, weights=weights)
    weights[:] = 99
    context.register("weighted.flatppl", bound)
    imported = flatppl(
        r"""
        data = external(cartpow(reals, 3))
        m = load_module("weighted.flatppl", data = data)
        inputs = data
        outputs = m.outputs
    """,
        context=context,
    ).compile()
    direct = bound.compile()
    other = source.set(**{"n": 2, "weights": [[2.0, 3.0], [4.0, 5.0]]}).compile()
    np.testing.assert_allclose(direct([1.0, 2.0, 3.0]), 46 / 3)
    np.testing.assert_allclose(imported([1.0, 2.0, 3.0]), 46 / 3)
    np.testing.assert_allclose(other([2.0, 4.0]), 22)
    np.testing.assert_allclose(jax.grad(direct)(jnp.ones(3)), [5 / 3, 7 / 3, 3])
    np.testing.assert_allclose(direct([3.0, 2.0, 1.0]), 38 / 3)


def test_imported_values_inside_expressions_preserve_parameters() -> None:
    context = Context()
    context.register(
        "values.flatppl",
        flatppl(
            "offset = 3.0\nx = elementof(reals)\nvalue = x + offset", context=context
        ),
    )
    function = flatppl(
        r"""
        p = elementof(cartprod(z = reals, a = cartpow(reals, 2)))
        left = load_module("values.flatppl", x = p.z)
        right = load_module("values.flatppl", x = sum(p.a))
        inputs = p
        outputs = left.value + 2.0 * right.value + left.offset
    """,
        context=context,
    ).compile()
    value, gradient = jax.jit(jax.value_and_grad(function))(
        {"z": 1.0, "a": jnp.array([2.0, 4.0])}
    )
    np.testing.assert_allclose(value, 25)
    np.testing.assert_allclose(gradient["z"], 1)
    np.testing.assert_allclose(gradient["a"], [2, 2])


def test_context_snapshots_and_registration_lifecycle(tmp_path: Path) -> None:
    model_path = tmp_path / "model.flatppl"
    model_path.write_text("value = 2.0\noutputs = value")
    query_source = 'm = load_module("model.flatppl")\noutputs = m.value'
    context = Context()
    model = context.load(model_path)
    context.register("model.flatppl", model)
    first = flatppl(query_source, context=context).compile()
    model_path.write_text("value = 7.0\noutputs = value")
    replacement = flatppl("value = 9.0", context=context)
    with pytest.raises(CompilationError):
        context.register("model.flatppl", replacement)
    np.testing.assert_allclose(first(), 2)
    np.testing.assert_allclose(context.load(model_path).compile()(), 2)
    fresh = Context()
    fresh.register("model.flatppl", fresh.load(model_path))
    np.testing.assert_allclose(flatppl(query_source, context=fresh).compile()(), 7)
    context.register("new.flatppl", replacement)
    np.testing.assert_allclose(
        flatppl(
            'm = load_module("new.flatppl")\noutputs = m.value', context=context
        ).compile()(),
        9,
    )


def test_registry_origins_file_origins_and_collision(tmp_path: Path) -> None:
    context = Context()
    model = flatppl("value = 3.0", context=context)
    context.register("models/value.flatppl", model)
    query = 'm = load_module("value.flatppl")\noutputs = m.value'
    nested = flatppl(query, context=context, name="models/query.flatppl")
    context.register("alias.flatppl", nested)
    np.testing.assert_allclose(
        flatppl(
            'm = load_module("alias.flatppl")\noutputs = m.outputs', context=context
        ).compile()(),
        3,
    )
    (tmp_path / "value.flatppl").write_text("value = 11.0")
    np.testing.assert_allclose(
        flatppl(query, source_path=tmp_path / "host.py").compile()(), 11
    )
    with pytest.raises(CompilationError):
        flatppl(
            query,
            context=context,
            name="models/query.flatppl",
            source_path=tmp_path / "host.py",
        )
    np.testing.assert_allclose(nested.compile()(), 3)
    file_path = (tmp_path / "value.flatppl").resolve()
    labelled = Context()
    labelled.register(
        "value.flatppl",
        flatppl("value = 19.0", context=labelled, source_path=file_path),
    )
    with pytest.raises(CompilationError):
        flatppl(query, context=labelled, source_path=file_path.parent / "host.py")


def test_binding_collisions_and_native_ownership() -> None:
    context = Context()
    module = flatppl("compile = 5.0\noutputs = compile", context=context)
    handle = module.bindings["compile"]
    del context, module
    gc.collect()
    np.testing.assert_allclose(handle.module.compile()(), 5)
    assert handle.name == "compile"


def test_import_diagnostic_and_corrected_context(tmp_path: Path) -> None:
    source = tmp_path / "bad.flatppl"
    source.write_text("value = )")
    query = 'm = load_module("bad.flatppl")\noutputs = m.value'
    with pytest.raises(CompilationError) as failure:
        flatppl(query, source_path=tmp_path / "host.py")
    assert failure.value.source == str(source)
    assert failure.value.span is not None
    assert failure.value.import_chain == (str(tmp_path / "host.py"),)
    source.write_text("value = 6.0")
    np.testing.assert_allclose(
        flatppl(query, source_path=tmp_path / "host.py").compile()(), 6
    )


def test_imported_law_products_are_independent_and_record_law_is_shared() -> None:
    context = Context()
    context.register(
        "leaf.flatppl",
        flatppl(
            r"""
        z ~ Normal(0.0, 1.0)
        a ~ Normal(z, 1.0)
        b ~ Normal(z, 1.0)
        left = lawof(a)
        right = lawof(b)
        together = lawof(record(a=a, b=b))
    """,
            context=context,
        ),
    )
    same_module = flatppl(
        r"""
        m = load_module("leaf.flatppl")
        left = m.left
        right = m.right
        outputs = logdensityof(joint(a = left, b = right), record(a = 0.0, b = 1.0))
    """,
        context=context,
    ).compile()
    different_modules = flatppl(
        r"""
        m = load_module("leaf.flatppl")
        n = load_module("leaf.flatppl")
        left = m.left
        right = n.right
        outputs = logdensityof(joint(a = left, b = right), record(a = 0.0, b = 1.0))
    """,
        context=context,
    ).compile()
    record_law = flatppl(
        r"""
        m = load_module("leaf.flatppl")
        outputs = logdensityof(m.together, record(a = 0.0, b = 1.0))
    """,
        context=context,
    ).compile()
    independent_score = -math.log(2 * math.pi) - math.log(2) - 1 / 4
    np.testing.assert_allclose(same_module(), independent_score)
    np.testing.assert_allclose(different_modules(), independent_score)
    np.testing.assert_allclose(
        record_law(), -math.log(2 * math.pi) - math.log(3) / 2 - 1 / 3
    )


def test_promoted_derived_values_keep_distinct_input_positions() -> None:
    function = flatppl(r"""
        origin = 1.0
        a = origin + 0.0
        b = origin + 0.0
        record_origin = record(x = 5.0)
        p = record(x = record_origin.x)
        data = external(reals)
        derived = data + 1.0
        inputs = (a, b, p, derived)
        score = logdensityof(joint(x = Normal(0.0, 1.0)), p)
        outputs = (a, b, origin, p.x, record_origin.x, derived, score)
    """).compile()
    expected = [2, 7, 1, 11, 5, 13, -math.log(2 * math.pi) / 2 - 121 / 2]
    np.testing.assert_allclose(function(2.0, 7.0, {"x": 11.0}, 13.0), expected)


def test_promoted_alias_updates_every_name_of_its_object() -> None:
    function = flatppl(
        "origin=1.0\nalias=origin\ninputs=alias\noutputs=[alias,origin]"
    ).compile()
    np.testing.assert_allclose(function(2.0), [2.0, 2.0])


def test_nested_record_joint_density() -> None:
    density = flatppl(r"""
        p = elementof(cartprod(x = reals, nested = cartprod(y = reals)))
        inputs = p
        outputs = logdensityof(joint(x = Normal(0.0, 1.0), nested = joint(y = Normal(1.0, 2.0))), p)
    """).compile()
    point = {"nested": {"y": jnp.float32(3)}, "x": jnp.float32(0.5)}
    value, gradient = jax.value_and_grad(density)(point)
    np.testing.assert_allclose(value, -math.log(2 * math.pi) - math.log(2) - 0.625)
    np.testing.assert_allclose(gradient["x"], -0.5)
    np.testing.assert_allclose(gradient["nested"]["y"], -0.5)


def test_directory_bundle_alias_and_containment(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "leaf.flatppl").write_text("value = 3.0")
    (bundle / "main.flatppl").write_text(
        'm = load_module("leaf.flatppl")\noutputs = m.value'
    )
    context = Context()
    context.register("bundle", context.load(bundle))
    query = flatppl(
        'm = load_module("bundle")\noutputs = m.outputs',
        context=context,
        source_path=tmp_path / "host.py",
    )
    np.testing.assert_allclose(query.compile()(), 3)
    (tmp_path / "outside.flatppl").write_text("value = 42.0")
    (bundle / "main.flatppl").write_text(
        'm = load_module("../outside.flatppl")\noutputs = m.value'
    )
    fresh = Context()
    # A prior unrestricted file load must not bypass the bundle boundary.
    unrestricted = fresh.load(bundle / "main.flatppl")
    np.testing.assert_allclose(unrestricted.compile()(), 42)
    fresh.register("bundle", unrestricted)
    with pytest.raises(CompilationError):
        fresh.load(bundle)
    with pytest.raises(CompilationError):
        flatppl(
            'm = load_module("bundle")\noutputs = m.outputs',
            context=fresh,
            source_path=tmp_path / "host.py",
        )
    np.testing.assert_allclose(query.compile()(), 3)


def test_rng_pairs_chaining_and_output_order() -> None:
    source = r"""
        s = rnginit(0)
        a = rand(Normal(0.0, 1.0), s)
        b = rand(Normal(0.0, 1.0), s)
        c = rand(Normal(0.0, 1.0), a[2])
        score = logdensityof(Normal(0.0, 1.0), a[1])
        inputs = s
    """
    with jax.enable_x64():
        forward = flatppl(source + "outputs = (a, b, c, s, score)").compile(
            autodiff=False
        )
        reverse = flatppl(source + "outputs = (score, s, c, b, a)").compile(
            autodiff=False
        )
        state = jnp.array([1729, 0], dtype=jnp.uint64)
        a, b, c, original, score = forward(state)
        np.testing.assert_array_equal(original, state)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], [1729, 1])
        np.testing.assert_array_equal(b[1], a[1])
        np.testing.assert_array_equal(c[1], [1729, 2])
        next_a = forward(a[1])[0]
        np.testing.assert_array_equal(c[0], next_a[0])
        np.testing.assert_allclose(
            score, -math.log(2 * math.pi) / 2 - float(a[0]) ** 2 / 2
        )
        for actual, expected in zip(
            jax.tree.leaves(reverse(state)),
            jax.tree.leaves((score, original, c, b, a)),
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)


def test_rand_updates_a_conjugate_posterior_from_runtime_observations() -> None:
    with jax.enable_x64():
        posterior = flatppl("""
            p = elementof(unitinterval)
            obs = elementof(cartpow(booleans, 4))
            seed = elementof(nonnegintegers)
            K = functionof(iid(Bernoulli(p), 4), p=p)
            P = bayesupdate(likelihoodof(K, obs), joint(p=Beta(1, 1)))
            inputs = (obs, seed)
            outputs = rand(normalize(P), rnginit(seed))
        """).compile(autodiff=False)
        beta = flatppl("""
            a = elementof(posreals)
            b = elementof(posreals)
            seed = elementof(nonnegintegers)
            inputs = (a, b, seed)
            outputs = rand(Beta(a, b), rnginit(seed))
        """).compile(autodiff=False)
        for data in [[True, True, True, False], [False] * 4]:
            successes = sum(data)
            sample, state = posterior(jnp.asarray(data), 42)
            expected, next_state = beta(1.0 + successes, 5.0 - successes, 42)
            np.testing.assert_array_equal(sample["p"], expected)
            np.testing.assert_array_equal(state, next_state)


def test_lkj_sampling_returns_a_correlation_matrix_and_threaded_state() -> None:
    with jax.enable_x64():
        draw = flatppl("""
            flatppl_compat = "0.1"
            n = 3
            eta = external(posreals)
            state = rnginit(0)
            inputs = (state, eta)
            outputs = rand(LKJ(n, eta), state)
        """).compile(autodiff=False)
        state = jnp.array([1729, 0], dtype=jnp.uint64)
        eta = jnp.float32(2)
        correlation, next_state = draw(state, eta)
        assert correlation.shape == (3, 3)
        np.testing.assert_allclose(correlation, correlation.T, atol=3e-6)
        np.testing.assert_allclose(jnp.diag(correlation), jnp.ones(3), atol=3e-6)
        assert np.all(np.linalg.eigvalsh(correlation) > 0)
        replay, replay_state = draw(state, eta)
        np.testing.assert_array_equal(replay, correlation)
        np.testing.assert_array_equal(replay_state, next_state)
        assert next_state.shape == (2,)
        assert not np.array_equal(next_state, state)
        following, following_state = draw(next_state, eta)
        assert following.shape == correlation.shape
        assert not np.array_equal(following_state, next_state)


def test_precision_and_repeated_device_calls() -> None:
    module = flatppl("x = elementof(reals)\ninputs = x\noutputs = (x + 1.0) - x")
    with jax.enable_x64(False):
        single = jax.jit(module.compile())
        point = jnp.float32(2**24)
        single(point).block_until_ready()
        with jax.transfer_guard("disallow"):
            first = single(point)
            second = single(point)
        np.testing.assert_array_equal([first, second], [0, 0])
        assert first.devices() == point.devices()
        assert not jax.config.x64_enabled
        # The message names the switch a user has to flip.
        with pytest.raises(ValueError, match="jax_enable_x64"):
            module.compile(dtype="float64")
        np.testing.assert_array_equal(single(point), 0)
    with jax.enable_x64():
        double = module.compile(dtype="float64")
        np.testing.assert_array_equal(double(jnp.float64(2**24)), 1)


def test_array_axis_order_matches_explicit_matrices() -> None:
    evaluate = flatppl(r"""
        data = external(cartpow(reals, 6))
        rows = array(data, [2, 3], [1, 2])
        columns = array(data, [2, 3], [2, 1])
        inputs = data
        outputs = (rows, columns, lengthof(transpose(data)))
    """).compile()
    data = np.arange(1, 7, dtype=np.float64)
    rows, columns, length = evaluate(data)
    np.testing.assert_array_equal(rows, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(columns, [[1, 3, 5], [2, 4, 6]])
    assert int(length) == 6
    np.testing.assert_array_equal(evaluate(data.tolist())[0], rows)
    with pytest.raises(TypeError):
        evaluate([jnp.asarray(1 + 2j)] * 6)


def test_source_score_uses_only_active_inputs_and_shares_prepared_data() -> None:
    query = flatppl("""
        p = elementof(cartprod(mu = reals, delta = cartpow(reals, 2)))
        scale = elementof(posreals)
        g = [1,2,1,2]
        inputs = (p, scale)
        outputs = logdensityof(Normal.(p.mu .+ p.delta[g], scale), [0.4,1.0,1.3,2.0])
    """)
    score = query.compile(autodiff="source")
    p = {"mu": jnp.float32(0.5), "delta": jnp.array([0.0, 0.25], dtype=jnp.float32)}
    scale = jnp.float32(1.5)
    y = jnp.array([0.4, 1, 1.3, 2], dtype=jnp.float32)
    residual = y - p["mu"] - jnp.tile(p["delta"], 2)
    expected = -0.5 * jnp.sum((residual / scale) ** 2 + jnp.log(2 * jnp.pi * scale**2))
    value, (dp, ds) = jax.jit(jax.value_and_grad(score, argnums=(0, 1)))(p, scale)
    np.testing.assert_allclose(value, expected, rtol=2e-6)
    np.testing.assert_allclose(dp["mu"], residual.sum() / scale**2, rtol=2e-6)
    np.testing.assert_allclose(
        dp["delta"], residual.reshape(2, 2).sum(0) / scale**2, rtol=2e-6
    )
    np.testing.assert_allclose(
        ds, jnp.sum(residual**2) / scale**3 - 4 / scale, rtol=2e-6
    )
    _, tangent = jax.jvp(lambda s: score(p, s), (scale,), (jnp.float32(-2),))
    np.testing.assert_allclose(tangent, -2 * ds, rtol=2e-6)
    assert jnp.isnan(jax.value_and_grad(score, 1)(p, -scale)[0])


def test_source_gradient_batches_and_differentiates_the_chart() -> None:
    query = flatppl("x=elementof(posreals)\ninputs=x\noutputs=-x")
    chart = query.compile_transformed(logdensity=True, autodiff="source")
    free = jnp.array([-2.0, 0.0, 1.0], dtype=jnp.float32)
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(chart.unconstrained)))(free)
    np.testing.assert_allclose(values, free - jnp.exp(free), atol=2e-6)
    np.testing.assert_allclose(gradients, 1 - jnp.exp(free), atol=2e-6)
    total = jax.grad(lambda x: jax.vmap(chart.unconstrained)(x).sum())
    np.testing.assert_allclose(total(free), gradients, atol=2e-6)
    outside = jnp.array([-1000.0, 1.0, 1000.0], dtype=jnp.float32)
    np.testing.assert_allclose(total(outside), [0, 1 - np.e, 0], atol=2e-6)


def test_source_binomial_gradient_retains_both_logit_tails() -> None:
    score = flatppl("""
        eta = elementof(cartpow(reals, 4))
        inputs = eta
        outputs = logdensityof(Binomial.([8, 8, 8, 8], invlogit.(eta)), [2, 6, 8, 0])
    """).compile(autodiff="source")
    eta = jnp.array([-250.0, 250.0, 20.0, -20.0], dtype=jnp.float32)
    value, slope = jax.jit(jax.value_and_grad(score))(eta)
    assert jnp.isfinite(value)
    tail = 8 / (1 + np.exp(20.0))
    np.testing.assert_allclose(slope, [2.0, -2.0, tail, -tail], rtol=2e-6)


def test_source_binomial_pooling_preserves_coefficients_and_live_trials() -> None:
    model = """
        a = elementof(reals)
        n = [3, 5, 6, 8, 7, 2]
        y = [2, 1, 3, 4, 1, 2]
        x = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        inputs = a
        outputs = logdensityof(Binomial.(n, invlogit.(a .+ x)), y)
    """
    query = flatppl(model)
    pooled = jax.value_and_grad(query.compile(autodiff="source"))
    direct = jax.value_and_grad(
        query.compile(autodiff="source", sufficient_statistics=False)
    )
    for a in (-2.0, 0.0, 1.5):
        np.testing.assert_allclose(pooled(a), direct(a), rtol=2e-6, atol=5e-6)

    live = flatppl(model.replace("inputs = a", "inputs = (a, n)"))
    score = jax.jit(jax.value_and_grad(live.compile(autodiff="source")))
    original = score(0.0, [3, 5, 6, 8, 7, 2])
    np.testing.assert_allclose(original, pooled(0.0), rtol=2e-6)
    # One extra failure at p = 1/2 reduces the slope by 1/2.
    updated = score(0.0, [4, 5, 6, 8, 7, 2])
    np.testing.assert_allclose(updated[1], original[1] - 0.5, atol=2e-6)


def test_source_sparse_product_scores_only_selected_rows() -> None:
    score = flatppl("""
        theta = elementof(cartpow(stdsimplex(2), 10))
        phi = elementof(cartpow(stdsimplex(3), 2))
        mix(t, P) = transpose(P)*t
        p = mix.(theta, fill(rowstack(phi), 10))
        rows = [6, 2, 6, 6, 2, 6, 2, 2]
        inputs = (theta, phi)
        outputs = logdensityof(Categorical.(p[rows]), [1, 2, 3, 3, 2, 1, 1, 3])
    """).compile(autodiff="source")
    theta = np.array([[0.2, 0.8]] * 10, dtype=np.float32)
    theta[5] = [0.6, 0.4]
    phi = np.array([[0.2, 0.3, 0.5], [0.5, 0.4, 0.1]], dtype=np.float32)
    counts = np.zeros((10, 3))
    counts[5], counts[1] = [2, 0, 2], [1, 2, 1]
    p = theta @ phi
    value, (dt, dp) = jax.value_and_grad(score, (0, 1))(theta, phi)
    np.testing.assert_allclose(value, (counts * np.log(p)).sum(), rtol=2e-6)
    np.testing.assert_allclose(dt, (counts / p) @ phi.T, rtol=2e-6)
    np.testing.assert_allclose(dp, theta.T @ (counts / p), rtol=2e-6)
    theta[0] = 0  # This row never defines a categorical distribution.
    np.testing.assert_allclose(jax.value_and_grad(score)(theta, phi)[0], value)
    theta[1] = 0
    assert jnp.isnan(jax.value_and_grad(score)(theta, phi)[0])


def test_source_scan_record_and_passive_aggregate_axis() -> None:
    scan = flatppl("""
        a = elementof(reals)
        f(s, x, p) = p.a*s + p.k*x
        inputs = a
        outputs = sum(scan(f, 1.0, [1.0, 2.0], (a=a, k=2)))
    """).compile(autodiff="source")
    # s1 = a + 2 and s2 = a*s1 + 4.
    np.testing.assert_allclose(jax.grad(scan)(0.5), 4.0)
    total = flatppl("""
        x = elementof(reals)
        inputs = x
        outputs = aggregate(sum, [], x + [1,2,3][.i])
    """).compile(autodiff="source")
    np.testing.assert_allclose(jax.grad(total)(2.0), 3.0)


def test_source_gradient_retains_scalar_summary_inputs() -> None:
    query = flatppl("""
        x=elementof(cartpow(reals,2))
        s=elementof(posreals)
        g=[1,2,1,2]
        inputs=(x,s)
        outputs=logdensityof(Normal.(x[g],s),[0.4,1.0,1.3,2.0])
    """)
    score = query.compile(autodiff="source")
    assert score.preparation_stablehlo
    x = jnp.array([0.5, 1], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(score))(x, 1.0)
    np.testing.assert_allclose(gradient, [0.7, 1.0], atol=2e-6)


def test_source_products_use_the_selected_coordinates() -> None:
    f = flatppl("""
        x = elementof(cartpow(reals, 2))
        a = elementof(reals)
        inputs = (x, a)
        outputs = (x .* a, sum(x .* x))
    """).compile(autodiff="source")
    x = jnp.array([2, 3], dtype=jnp.float32)
    a = jnp.float32(0.5)
    v = jnp.array([1, -2], dtype=jnp.float32)
    y, dy = jax.jit(lambda x, v: jax.jvp(lambda t: f(t, a), (x,), (v,)))(x, v)
    np.testing.assert_array_equal(y[0], a * x)
    np.testing.assert_array_equal(dy[0], a * v)
    np.testing.assert_array_equal(dy[1], 2 * jnp.dot(x, v))
    _, backward = jax.vjp(f, x, a)
    dx, da = jax.jit(backward)((v, jnp.float32(-1)))
    np.testing.assert_array_equal(dx, a * v - 2 * x)
    np.testing.assert_array_equal(da, jnp.dot(x, v))
    for jac in (jax.jacfwd, jax.jacrev):
        j = jax.jit(jac(lambda t: f(t, a)))(x)
        np.testing.assert_array_equal(j[0], np.eye(2) * a)
        np.testing.assert_array_equal(j[1], 2 * x)
    total = jax.grad(lambda t: jax.vmap(f, (0, None))(jnp.stack([x, v]), t)[0].sum())
    np.testing.assert_array_equal(total(a), (x + v).sum())


def test_source_product_derivatives_share_fixed_inputs() -> None:
    score = flatppl("""
        x=elementof(cartpow(reals,2))
        g=[1,2,1,2]
        inputs=x
        outputs=logdensityof(Normal.(x[g],1.0),[0.4,1.0,1.3,2.0])
    """).compile(autodiff="source")
    assert score.preparation_stablehlo
    x = jnp.array([0.3, -1], dtype=jnp.float32)
    for hessian in (jax.hessian, lambda f: jax.jacrev(jax.grad(f))):
        np.testing.assert_allclose(
            jax.jit(hessian(score))(x), -2 * np.eye(2), atol=2e-6
        )


def test_source_mixed_input_record_and_passive_output() -> None:
    f = flatppl("""
        p = elementof(cartprod(x = reals, n = integers))
        inputs = p
        outputs = record(y = p.x * p.n, count = p.n)
    """).compile(autodiff="source")

    def g(x: jax.Array) -> jax.Array:
        return f({"x": x, "n": 3})["y"]

    assert jax.jit(jax.grad(g))(jnp.float32(2)) == 3


def test_source_complex_products_use_jax_cotangents_and_accumulate_indices() -> None:
    f = flatppl("""
        z = elementof(cartpow(complexes, 2))
        inputs = z
        outputs = (z .* z .+ conj.(z), z[[2, 1, 2]])
    """).compile(autodiff="source")

    def reference(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        return z * z + z.conj(), z[jnp.array([1, 0, 1])]

    z = jnp.array([1 + 2j, -0.5 + 0.5j], dtype=jnp.complex64)
    t = jnp.array([-1j, 1 + 1j], dtype=jnp.complex64)
    weights = (t, jnp.array([1j, 2j, 1.0], dtype=z.dtype))
    for a, b in zip(
        jax.jvp(f, (z,), (t,))[1], jax.jvp(reference, (z,), (t,))[1], strict=True
    ):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(
        jax.vjp(f, z)[1](weights)[0], jax.vjp(reference, z)[1](weights)[0]
    )
    loss = flatppl("z=elementof(complexes)\ninputs=z\noutputs=abs2(z)").compile(
        autodiff="source"
    )
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(z[0]), 2 * z[0].conj())


def test_source_link_derivatives_survive_finite_tail_rounding() -> None:
    score = flatppl("""
        x = elementof(cartpow(reals, 2))
        p = invlogit.(x)
        y = ifelse(x[1] > 0.0, invlogit(x[1]), 0.5)
        inputs = x
        outputs = logdensityof(Binomial(10, p[1]), 3) + logdensityof(Bernoulli(y), false) + logdensityof(Poisson(exp(x[2])), 3) + logdensityof(Categorical(softmax(x)), 2) + log(exp(x[2]))
    """).compile(autodiff="source")
    value, grad = jax.jit(jax.value_and_grad(score))(
        jnp.array([40.0, -1000.0], dtype=jnp.float32)
    )
    assert jnp.isfinite(value)
    # First coordinate has contributions -7, -1 and -1. Second has 3, 1 and 1.
    np.testing.assert_allclose(grad, [-9.0, 5.0])


def test_selected_softmax_rows_score_before_probability_rounding() -> None:
    model = flatppl("""
        x = elementof(cartpow(reals, 3))
        p = softmax.([x, -x, 2 .* x])
        inputs = x
        outputs = logdensityof(Categorical.(p[[2, 1]]), [3, 2])
    """)

    def reference(x: jax.Array) -> jax.Array:
        return jax.nn.log_softmax(-x)[2] + jax.nn.log_softmax(x)[1]

    x = jnp.array([0.0, -120.0, -2.0], dtype=jnp.float32)
    expected, gradient = jax.value_and_grad(reference)(x)
    for score in (model.compile(), model.compile(autodiff="source")):
        value, grad = jax.jit(jax.value_and_grad(score))(x)
        np.testing.assert_allclose(value, expected, rtol=2e-6)
        np.testing.assert_allclose(grad, gradient, rtol=2e-6)


def test_supplied_probabilities_replace_a_singleton_softmax_batch() -> None:
    score = flatppl("""
        x = [0.0, -120.0, -2.0]
        p = [softmax(x)]
        inputs = (x, p)
        outputs = logdensityof(Categorical0.(p), [1])
    """).compile()
    x = jnp.array([0.0, -120.0, -2.0], dtype=jnp.float32)
    p = jnp.array([[0.1, 0.4, 0.5]], dtype=x.dtype)
    np.testing.assert_allclose(score(x, p), jnp.log(p[0, 1]))
    assert jnp.isnan(score(x, p.at[0, 0].set(-1.0)))


def test_source_derivatives_at_continuous_extensions() -> None:
    f = flatppl("""
        x = elementof(reals)
        inputs = x
        p = [x*x, 0.25+x, 0.75-x-x*x]
        outputs = logdensityof(Dirichlet([1.0, 2.0, 2.0]), p)
    """).compile(autodiff="source")
    np.testing.assert_allclose(jax.grad(f)(0.0), 1 / 0.25 - 1 / 0.75, rtol=2e-6)

    power = flatppl(
        "x=elementof(posreals)\ny=elementof(reals)\ninputs=(x,y)\noutputs=x^y"
    ).compile(autodiff="source")
    np.testing.assert_allclose(jax.grad(jax.grad(power), 1)(2.0, 0.0), 0.5)
    tanh = flatppl("x=elementof(reals)\ninputs=x\noutputs=tanh(x)").compile(
        autodiff="source"
    )
    np.testing.assert_allclose(jax.grad(jax.grad(jax.grad(tanh)))(0.0), -2.0)
