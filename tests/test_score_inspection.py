import numpy as np
import pytest

from flatppl import flatppl
from flatppl.inspection import Inspector

SOURCE = """theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ iid(Normal(theta, 1.0), 2)
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)
exp_theta=exp(theta)
square=theta^2
"""


def test_exact_normal_and_weighted_joint_anchor():
    inspector = Inspector(
        flatppl(SOURCE),
        "post",
        analysis={
            "labels": {"obs": "Data"},
            "groups": {
                "A": [{"binding": "obs", "rows": [1]}],
                "B": [{"binding": "obs", "rows": [1, 2]}],
            },
        },
    )
    scan = inspector.scan(
        "theta",
        draws={"theta": [1.0, 0.0, 2.0]},
        weights=[0.1, 0.8, 0.1],
        grid=[0, 1, 2],
    )
    assert scan.index == 1
    assert scan.prior and scan.likelihood
    np.testing.assert_allclose(scan.prior.delta, [0, -0.125, -0.5], atol=1e-10)
    np.testing.assert_allclose(scan.likelihood.delta, [0, 3, 4], atol=1e-10)
    np.testing.assert_allclose(scan.total.slope, [4, 1.75, -0.5], atol=1e-10)
    np.testing.assert_allclose(scan.total.curvature, -2.25, atol=1e-10)
    assert [t.row for t in scan.ranked("B")] == [2, 1]
    row = scan.ranked("A")[0]
    assert (row.label, row.groups, row.line) == ("Data", ("A", "B"), 5)
    np.testing.assert_allclose(
        sum(t.trace.delta for t in scan.terms), scan.total.delta, atol=1e-10
    )


def test_generated_density_and_fold():
    inspector = Inspector(flatppl(SOURCE), "post")
    scan = inspector.scan("exp_theta", point={"theta": 0.0}, grid=[-1, 0, 1])
    np.testing.assert_allclose(scan.x, np.exp([-1, 0, 1]))
    assert scan.transformed and scan.prior
    np.testing.assert_allclose(scan.prior.delta, [0.875, 0, -1.125], atol=1e-8)
    folded = inspector.scan("square", point={"theta": 0.0}, grid=[-1, 0, 1])
    assert not folded.transformed
    np.testing.assert_equal(folded.x, folded.grid)


def test_seeded_prior_and_correlated_block():
    inspector = Inspector(
        flatppl("""theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ MvNormal(mu = [theta, theta], cov = rowstack([[1.0, 0.3], [0.3, 1.0]]))
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)
"""),
        "post",
    )
    a = inspector.scan("theta", seed=3)
    b = inspector.scan("theta", seed=3)
    assert a.sample == "Prior"
    np.testing.assert_equal(a.values, b.values)
    assert len(a.values) == 48
    custom = inspector.scan("theta", seed=3, prior_draws=17, count=7)
    np.testing.assert_equal(custom.values, a.values[:17])
    assert len(custom.grid) in (7, 8)
    with pytest.raises(ValueError, match="prior_draws"):
        inspector.scan("theta", prior_draws=0)
    assert len(a.ranked()) == 1
    assert a.ranked()[0].row is None
    with pytest.raises(ValueError, match="increasing"):
        inspector.scan("theta", point={"theta": 0.0}, grid=[1, 0])


def test_profiles_follow_the_same_zero_and_report_failed_optima():
    inspector = Inspector(
        flatppl("""x ~ Normal(0.0,1.0)
z ~ Normal(0.0,1.0)
mu=x+z
y ~ Normal(mu,1.0)
K=kernelof(y,x,z)
obs=1.0
L=likelihoodof(K,obs)
P=lawof((x=x,z=z))
post=bayesupdate(L,P)
"""),
        "post",
    )
    point = {"x": 0.0, "z": 0.0}
    scan = inspector.scan("x", point=point, grid=[-1, 0, 1])
    fit = inspector.profile(scan)
    assert not any(fit.failures)
    np.testing.assert_allclose(fit.delta, [-1.0, 0.25, 0.0], atol=1e-8)
    np.testing.assert_allclose(
        [p["z"] for p in fit.points if p is not None], [1, 0.5, 0], atol=1e-6
    )
    mle = inspector.profile(scan, objective="likelihood")
    np.testing.assert_allclose(mle.delta, 0.5, atol=1e-8)
    limited = inspector.profile(scan, max_iterations=1, objective="likelihood")
    assert limited.failures[0] and np.isnan(limited.delta[0])
    generated = inspector.scan("mu", vary="x", point=point, grid=[-1, 0, 1])
    profile = inspector.profile(generated)
    np.testing.assert_allclose(profile.delta, [-1.75, 0.0, 0.25], atol=1e-6)
    assert profile.points[2] is not None
    np.testing.assert_allclose(profile.points[2]["z"], 0.5, atol=1e-6)


def test_estimate_reuses_the_original_weights_and_checks_support():
    original = Inspector(flatppl(SOURCE), "post")
    shift = Inspector(
        flatppl(SOURCE.replace("Normal(0.0, 2.0)", "Normal(1.0, 2.0)")), "post"
    )
    values = np.array([-2.0, 0.0, 1.0, 4.0])
    weights = np.array([0.0, 1.0, 1.0, 2.0])
    fit = original.reweight(shift, {"theta": values}, weights=weights)
    expected = weights * np.exp(values / 4)
    expected /= expected.sum()
    np.testing.assert_allclose(fit.weights, expected)
    assert fit.ess == pytest.approx(1 / np.dot(expected, expected))
    assert fit.original_ess == pytest.approx(16 / 6)
    assert fit.overlap == pytest.approx(np.minimum(expected, weights / 4).sum())
    assert fit.warning and fit.max_weight == pytest.approx(expected[-1])
    same = original.reweight(original, {"theta": np.arange(100)})
    assert same.ess == pytest.approx(100) and same.warning is None
    changed = Inspector(
        flatppl(SOURCE.replace("Normal(0.0, 2.0)", "Exponential(1.0)")), "post"
    )
    with pytest.raises(ValueError, match="domains changed"):
        original.reweight(changed, {"theta": values})


def test_fixed_posterior_quantile_survives_profiling():
    inspector = Inspector(
        flatppl("""alpha ~ Normal(0.0,1.0)
beta ~ Normal(0.0,1.0)
gamma ~ Normal(0.0,1.0)
y ~ Normal(alpha+beta+gamma,1.0)
K=kernelof(y,alpha,beta,gamma)
P=lawof((alpha=alpha,beta=beta,gamma=gamma))
post=bayesupdate(likelihoodof(K,2.0),P)
"""),
        "post",
    )
    draws = {
        "alpha": [0.0, 1.0, 2.0],
        "beta": [1.0, 3.0, 7.0],
        "gamma": [-1.0, 0.0, 1.0],
    }
    w = [0.6, 0.25, 0.15]
    beta = float(np.quantile(draws["beta"], 0.75, weights=w, method="inverted_cdf"))
    scan = inspector.scan(
        "alpha", draws=draws, weights=w, index=1, fixed={"beta": beta}, grid=[0, 1, 2]
    )
    fit = inspector.profile(scan)
    assert not any(fit.failures)
    np.testing.assert_allclose(fit.delta - scan.total.delta, [0.25, 1, 2.25], atol=1e-8)
    np.testing.assert_allclose([p["beta"] for p in fit.points if p is not None], 3.0)
    assert draws["beta"] == [1.0, 3.0, 7.0]
    with pytest.raises(ValueError, match="varying"):
        inspector.scan("alpha", draws=draws, fixed={"alpha": 1.0})
