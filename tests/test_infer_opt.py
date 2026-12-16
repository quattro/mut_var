# pattern: Functional Core
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

import mut_var.cli as cli
import mut_var.numerics.mixsqp as mixsqp_module
import mut_var.numerics.mixture_fit as mixture_fit_module

from mut_var.numerics.mixture_fit import fit_baseline, fit_refit_step, prepare_fit_state
from mut_var.types import InferenceConfig, RESULTS, Solution


def test_fit_baseline_returns_structured_solution_on_valid_arrays():
    beta_hat = np.array([0.05, -0.03, 0.01, 0.02, -0.01])
    s2 = np.array([0.01, 0.015, 0.02, 0.013, 0.011])

    prepared = prepare_fit_state(
        beta_hat=beta_hat,
        s2=s2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )
    solution = fit_baseline(
        state=prepared.value,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    assert prepared.result == RESULTS.successful
    assert isinstance(solution, Solution)
    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value is not None
    assert isinstance(solution.stats, dict)
    assert "objective" in solution.stats


def test_fit_baseline_returns_controlled_failure_for_empty_input():
    solution = prepare_fit_state(
        beta_hat=np.array([]),
        s2=np.array([]),
        config=InferenceConfig(num_clusters=3),
    )

    assert solution.result == RESULTS.empty_subset


def test_fit_baseline_rejects_tabular_objects():
    df = pl.DataFrame({"beta": [0.1], "s2": [0.01]})

    solution = prepare_fit_state(
        beta_hat=df,
        s2=df,
        config=InferenceConfig(num_clusters=3),
    )

    assert solution.result == RESULTS.invalid_input
    assert solution.stats is not None
    assert "arrays" in solution.stats["reason"]


def test_cli_no_longer_owns_optimizer_internals():
    assert not hasattr(cli, "baseline_objective")
    assert not hasattr(cli, "fit_baseline_mixture")


def test_fit_baseline_rejects_nonfinite_inputs():
    solution = prepare_fit_state(
        beta_hat=np.array([0.1, np.nan]),
        s2=np.array([0.01, 0.02]),
        config=InferenceConfig(num_clusters=3),
    )

    assert solution.result == RESULTS.invalid_input


def test_fit_baseline_uses_mix_sqp_solver():
    beta_hat = np.array([0.05, -0.03, 0.01, 0.02, -0.01])
    s2 = np.array([0.01, 0.015, 0.02, 0.013, 0.011])

    prepared = prepare_fit_state(
        beta_hat=beta_hat,
        s2=s2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )
    solution = fit_baseline(
        state=prepared.value,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    assert prepared.result == RESULTS.successful
    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value is not None
    params = solution.value
    assert isinstance(params.pi, np.ndarray)
    assert abs(params.pi.sum() - 1.0) < 1e-6


def test_inference_config_no_longer_exposes_solver_backend_knob():
    with pytest.raises(TypeError):
        cast(Any, InferenceConfig)(num_clusters=3, solver_backend="optimistix")


def test_inference_config_no_longer_exposes_legacy_optimization_knobs():
    with pytest.raises(TypeError):
        cast(Any, InferenceConfig)(num_clusters=3, step_size=0.5)
    with pytest.raises(TypeError):
        cast(Any, InferenceConfig)(num_clusters=3, penalty=1.0)


def test_fit_refit_step_returns_updated_params_for_likelihood_subset():
    init = mixture_fit_module.Params(
        pi=np.array([0.8, 0.2]),
        mu_k=np.array([0.0]),
        var_k=np.array([1.0]),
    )

    solution = fit_refit_step(
        L_sub=np.array([[0.8, 0.2], [0.7, 0.3], [0.85, 0.15]]),
        prev_params=init,
        config=InferenceConfig(num_clusters=2, max_iter=5),
    )

    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert abs(solution.value.pi.sum() - 1.0) < 1e-6


def test_baseline_and_refit_use_same_prior_pseudo_observations(monkeypatch):
    likelihood = np.array([[0.8, 0.2], [0.3, 0.7]])
    prior = np.array([10.0, 2.0])
    params = mixture_fit_module.Params(
        pi=np.array([0.6, 0.4]),
        mu_k=np.array([0.0]),
        var_k=np.array([1.0]),
    )
    captured: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _fake_mix_sqp(L, *, w, **_kwargs):  # noqa: ANN001
        captured["baseline"] = (L.copy(), w.copy())
        return params.pi, {"converged": True, "n_iter": 1, "objective": 0.0}

    def _fake_mix_sqp_ordered(L, *, w, **_kwargs):  # noqa: ANN001
        captured["refit"] = (L.copy(), w.copy())
        return params.pi, {"converged": True, "n_iter": 1, "objective": 0.0}

    monkeypatch.setattr(mixture_fit_module, "mix_sqp", _fake_mix_sqp)
    monkeypatch.setattr(mixture_fit_module, "mix_sqp_ordered", _fake_mix_sqp_ordered)

    baseline_solution = fit_baseline(
        state=mixture_fit_module.FitState(likelihood_matrix=likelihood, initial_params=params),
        config=InferenceConfig(num_clusters=2),
        prior=prior,
    )
    refit_solution = fit_refit_step(
        L_sub=likelihood,
        prev_params=params,
        config=InferenceConfig(num_clusters=2),
        prior=prior,
    )

    expected_likelihood = np.vstack([likelihood, np.eye(2)])
    expected_weights = np.array([1.0, 1.0, 9.0, 1.0])
    assert baseline_solution.result == RESULTS.successful
    assert refit_solution.result == RESULTS.successful
    np.testing.assert_allclose(captured["baseline"][0], expected_likelihood)
    np.testing.assert_allclose(captured["baseline"][1], expected_weights)
    np.testing.assert_allclose(captured["refit"][0], expected_likelihood)
    np.testing.assert_allclose(captured["refit"][1], expected_weights)


def test_constraint_matrix_includes_null_component_floor():
    baseline = np.array([0.6, 0.3, 0.1])

    constraints = mixsqp_module.build_constraints_matrix(baseline, constrain_spike=True)

    assert constraints.shape == (3, 3)
    np.testing.assert_allclose(constraints[0], np.array([-0.4, 0.6, 0.6]))
    np.testing.assert_allclose(constraints[1], np.array([-0.3, 0.6, 0.0]))
    np.testing.assert_allclose(constraints[2], np.array([0.0, -0.1, 0.3]))
    assert constraints[0] @ np.array([0.5, 0.3, 0.2]) > 0.0
    assert constraints[0] @ np.array([0.7, 0.2, 0.1]) <= 0.0


def test_ordered_qp_solver_tracks_zero_bound_constraints():
    hessian = np.array(
        [
            [9.265236483644882, 2.0170134658972074, -0.6582646779509045, -4.11791022773436, 0.7152169304180868],
            [2.0170134658972074, 2.719504563388768, -0.06023579846176903, 0.06160778642712707, 0.21478247341825352],
            [-0.6582646779509045, -0.06023579846176903, 3.1054449909759607, -0.7437559711761249, -0.8206272061390226],
            [-4.11791022773436, 0.06160778642712707, -0.7437559711761249, 3.821151774139339, -1.1360469632156072],
            [0.7152169304180868, 0.21478247341825352, -0.8206272061390226, -1.1360469632156072, 1.357415677929455],
        ]
    )
    linear = np.array(
        [1.3253230505301357, 0.16236948488296493, -0.6354460697725838, 1.1112524465092426, -0.9833875285453708]
    )
    baseline = np.array(
        [0.1043872229360963, 0.0570553954283856, 0.23167923122797676, 0.6020230798663861, 0.00485507054115538]
    )
    constraints = mixsqp_module.build_constraints_matrix(baseline)
    feasible_better = np.array([0.5, 0.2, 0.2, 0.1, 0.0])

    solution = mixsqp_module.solve_qp_ordered(hessian, linear, constraints, baseline, max_iter=1000, tol=1e-9)

    solution_objective = 0.5 * solution @ hessian @ solution + linear @ solution
    candidate_objective = 0.5 * feasible_better @ hessian @ feasible_better + linear @ feasible_better
    assert np.all(solution >= -1e-8)
    assert np.max(constraints @ solution) <= 1e-7
    assert np.max(constraints @ feasible_better) <= 1e-8
    assert solution_objective <= candidate_objective + 1e-6


def test_fit_refit_step_enforces_previous_null_component_floor():
    init = mixture_fit_module.Params(
        pi=np.array([0.4, 0.3, 0.3]),
        mu_k=np.array([0.0, 0.0]),
        var_k=np.array([1.0, 4.0]),
    )

    solution = fit_refit_step(
        L_sub=np.tile(np.array([[1.0, 1000.0, 1000.0]]), (12, 1)),
        prev_params=init,
        config=InferenceConfig(num_clusters=3, max_iter=50, constrain_spike=True),
    )

    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value.pi[0] >= init.pi[0] - 1e-8


def test_fit_refit_step_allows_null_component_depletion_without_spike_constraint():
    init = mixture_fit_module.Params(
        pi=np.array([0.4, 0.3, 0.3]),
        mu_k=np.array([0.0, 0.0]),
        var_k=np.array([1.0, 4.0]),
    )

    solution = fit_refit_step(
        L_sub=np.tile(np.array([[1.0, 1000.0, 1000.0]]), (12, 1)),
        prev_params=init,
        config=InferenceConfig(num_clusters=3, max_iter=50, constrain_spike=False),
    )

    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value.pi[0] < init.pi[0] - 0.1


def test_fit_refit_step_caps_later_component_enrichment_under_constraints():
    init = mixture_fit_module.Params(
        pi=np.array([0.4, 0.3, 0.3]),
        mu_k=np.array([0.0, 0.0]),
        var_k=np.array([1.0, 4.0]),
    )

    solution = fit_refit_step(
        L_sub=np.tile(np.array([[1.0, 1.0, 1000.0]]), (12, 1)),
        prev_params=init,
        config=InferenceConfig(num_clusters=3, max_iter=50, constrain_spike=True),
    )

    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value.pi[0] >= init.pi[0] - 1e-8
    assert solution.value.pi[2] <= init.pi[2] + 1e-8


def test_mix_sqp_finds_boundary_optimum_with_singular_hessian():
    likelihood = np.tile([1.0, 2.0], (100, 1))
    weights, info = mixsqp_module.mix_sqp(likelihood, atol=1e-12, rtol=1e-12)

    assert info["converged"]
    np.testing.assert_allclose(weights, [0.0, 1.0], atol=1e-8)


def test_refit_preserves_ordering_for_rare_components():
    baseline = np.array([0.3, 1e-7, 1e-5, 0.6999899])
    params = mixture_fit_module.Params(baseline, np.zeros(3), np.array([1.0, 2.0, 3.0]))
    solution = fit_refit_step(
        np.tile([1.0, 1.0, 100.0, 1.0], (100, 1)),
        params,
        InferenceConfig(4, atol=1e-10, rtol=1e-10, constrain_spike=True),
    )

    assert solution.result == RESULTS.successful
    enrichment = solution.value.pi / baseline
    assert np.max(np.diff(enrichment)) <= 1e-5
    # The best feasible fit eliminates the last slab and scales the first
    # three proportions together, saturating both adjacent constraints.
    expected = np.r_[baseline[:3] / baseline[:3].sum(), 0.0]
    np.testing.assert_allclose(solution.value.pi, expected, atol=1e-8)


def test_ordered_fit_keeps_zero_component_zero_and_reaches_optimum():
    baseline = np.array([0.2, 0.7, 0.1, 0.0])
    constraints = mixsqp_module.build_constraints_matrix(baseline)
    weights, info = mixsqp_module.mix_sqp_ordered(
        np.tile([1.0, 1.0, 100.0, 1000.0], (20, 1)),
        constraints,
        baseline,
        atol=1e-10,
        rtol=1e-10,
    )

    assert info["converged"]
    np.testing.assert_allclose(weights, [0.0, 0.875, 0.125, 0.0], atol=1e-8)


def test_mix_sqp_does_not_call_an_unsolved_inner_qp_convergence():
    # No inner iterations deliberately supplies a zero SQP direction at a
    # nonoptimal starting point. The outer fit must still find real descent.
    weights, info = mixsqp_module.mix_sqp(
        np.tile([1.0, 2.0], (10, 1)),
        inner_max_iter=0,
        atol=1e-10,
        rtol=1e-10,
    )

    assert info["converged"]
    np.testing.assert_allclose(weights, [0.0, 1.0], atol=1e-8)


def test_ordered_fit_does_not_freeze_positive_weights_below_qp_tolerance():
    likelihood = np.array(
        [
            [1.1073762447915043, 18.56586711061899, 3.6327851982771673, 2.1374933217312617],
            [0.04417043608033701, 0.0014162036809408011, 0.07189758351646605, 0.36761634181141106],
            [146.32624161099918, 15.214321503569275, 0.06405851312948, 0.3402958101972494],
        ]
    )
    baseline = np.array([3.065852914555147e-5, 0.04735749213830167, 0.9526116840459671, 1.6528658567709214e-7])
    constraints = mixsqp_module.build_constraints_matrix(baseline, constrain_spike=True)
    weights, info = mixsqp_module.mix_sqp_ordered(
        likelihood,
        constraints,
        baseline,
        atol=1e-10,
        rtol=1e-10,
        max_iter=100,
    )
    feasible_candidate = np.array([0.685, 0.315, 0.0, 0.0])

    assert info["converged"]
    assert np.max(constraints @ feasible_candidate) <= 0.0
    assert np.log(likelihood @ weights).mean() >= np.log(likelihood @ feasible_candidate).mean() - 1e-7


@pytest.mark.parametrize("constrain_spike", [False, True])
def test_ordered_fit_does_not_resurrect_consecutive_zero_components(constrain_spike):
    baseline = np.array([0.2, 0.8, 0.0, 0.0])
    constraints = mixsqp_module.build_constraints_matrix(baseline, constrain_spike=constrain_spike)
    weights, info = mixsqp_module.mix_sqp_ordered(
        np.tile([1.0, 1.0, 100.0, 1000.0], (20, 1)),
        constraints,
        baseline,
        atol=1e-10,
        rtol=1e-10,
    )

    assert info["converged"]
    np.testing.assert_allclose(weights[2:], 0.0, atol=1e-12)
    if constrain_spike:
        assert weights[0] >= baseline[0] - 1e-12


@pytest.mark.parametrize("z", [35.0, 40.0, 50.0])
def test_extreme_signal_preserves_likelihood_ratio(z):
    config = InferenceConfig(2)
    prepared = prepare_fit_state(np.array([z, 0.0]), np.ones(2), config)
    assert prepared.ok
    likelihood = prepared.value.likelihood_matrix
    # With two components the signal variance is 0.01 and the null variance is zero.
    expected = np.exp(0.5 * z**2 * (1 - 1 / 1.01)) / np.sqrt(1.01)
    np.testing.assert_allclose(likelihood[0, 1] / likelihood[0, 0], expected, rtol=1e-11)
    fit = fit_baseline(prepared.value, config, prior=np.array([10.0, 1.0]))
    assert fit.ok
    assert fit.value.pi[1] > 0.09


def test_nonfinite_objective_is_not_recoverable(monkeypatch):
    config = InferenceConfig(2)
    state = prepare_fit_state(np.array([1.0]), np.ones(1), config).value

    def failed_solver(*args, **kwargs):
        return state.initial_params.pi, {"objective": np.inf, "n_iter": 100, "converged": False}

    monkeypatch.setattr(mixture_fit_module, "mix_sqp", failed_solver)
    monkeypatch.setattr(mixture_fit_module, "mix_sqp_ordered", failed_solver)
    assert fit_baseline(state, config).result == RESULTS.nonfinite_objective
    assert fit_refit_step(state.likelihood_matrix, state.initial_params, config).result == RESULTS.nonfinite_objective


def test_filtering_recovers_relative_likelihoods_across_blocks(monkeypatch):
    monkeypatch.setattr(mixture_fit_module, "_BLOCK_ROWS", 2)
    beta = np.array([0.0, 50.0, -50.0, 1.0, 0.3])
    s2 = np.ones_like(beta)
    prepared = prepare_fit_state(beta, s2, InferenceConfig(3))
    assert prepared.ok
    full = prepared.value.likelihood_matrix
    keep = np.array([True, True, False])
    params = mixture_fit_module.Params(np.array([0.5, 0.5]), np.zeros(1), prepared.value.initial_params.var_k[:1])
    assert (full[1:3, :2] == 0.0).all()
    retained = mixture_fit_module._filtered_likelihood_matrix(full, keep, params, beta, s2)
    expected = np.exp(0.5 * beta**2 * (1 - 1 / 1.01)) / np.sqrt(1.01)
    np.testing.assert_allclose(retained[:, 1] / retained[:, 0], expected, rtol=1e-11)
    np.testing.assert_array_equal(full.max(axis=1), np.ones_like(beta))


@pytest.mark.parametrize("constrain_spike", [False, True])
@pytest.mark.parametrize("gap", [1, 2])
def test_ordered_refit_preserves_enrichment_across_zero_signals(constrain_spike, gap):
    baseline = np.r_[0.3, 0.4, np.zeros(gap), 0.3]
    params = mixture_fit_module.Params(pi=baseline, mu_k=np.zeros(gap + 2), var_k=np.arange(1.0, gap + 3))
    # Only the last column improves the likelihood, so its enrichment must
    # match the preceding positive signal's at the constrained optimum.
    likelihood = np.full((100, len(baseline)), 0.01)
    likelihood[:, -1] = 1.0
    fit = fit_refit_step(likelihood, params, InferenceConfig(len(baseline), constrain_spike=constrain_spike))
    assert fit.ok
    expected = baseline.copy()
    if not constrain_spike:
        expected[0] = 0
        expected /= expected.sum()
    np.testing.assert_allclose(fit.value.pi, expected, atol=1e-9)


def test_spike_ordering_skips_leading_zero_signals():
    baseline = np.array([0.3, 0.0, 0.4, 0.3])
    candidate = np.array([0.3, 0.0, 0.7, 0.0])
    # The spike floor holds, but the first positive signal gains relative to the spike.
    constrained = mixsqp_module.build_constraints_matrix(baseline, constrain_spike=True)
    assert np.max(constrained @ candidate) > 1e-8
    free = mixsqp_module.build_constraints_matrix(baseline)
    assert np.max(free @ candidate) <= 1e-12


@pytest.mark.parametrize(
    "issue", ["columns", "vector", "nan", "negative", "zero_row", "prior_shape", "prior_domain", "pi", "mu", "variance"]
)
def test_invalid_fit_inputs_never_enter_native_solver(monkeypatch, issue):
    def unexpected(*args):
        pytest.fail("native call on invalid inputs")

    monkeypatch.setattr(mixsqp_module, "compute_objective", unexpected)
    config = InferenceConfig(3)
    state = prepare_fit_state(np.array([1.0, 2.0]), np.ones(2), config).value
    likelihood = state.likelihood_matrix
    params = state.initial_params
    prior = np.ones(3)
    if issue == "columns":
        likelihood = np.ones((2, 4))
    elif issue == "vector":
        likelihood = np.ones(3)
    elif issue == "nan":
        likelihood[0, 0] = np.nan
    elif issue == "negative":
        likelihood[0, 0] = -1.0
    elif issue == "zero_row":
        likelihood[0] = 0.0
    elif issue == "prior_shape":
        prior = np.ones(2)
    elif issue == "prior_domain":
        prior[0] = np.nan
    elif issue == "pi":
        params = params._replace(pi=np.array([0.5, -0.1, 0.6]))
    elif issue == "mu":
        params = params._replace(mu_k=np.zeros(1))
    else:
        params = params._replace(var_k=np.array([-1.0, 2.0]))
    for sol in (
        fit_baseline(mixture_fit_module.FitState(likelihood, params), config, prior=prior),
        fit_refit_step(likelihood, params, config, prior=prior),
    ):
        assert sol.result == RESULTS.invalid_input
        assert sol.stats and sol.stats["reason"]


def test_solver_validates_warm_starts_and_constraints(monkeypatch):
    monkeypatch.setattr(mixsqp_module, "compute_objective", lambda *args: pytest.fail("unexpected native call"))
    likelihood = np.ones((3, 2))
    for x in (np.ones(1), np.ones((2, 1)), np.array([1.0, np.nan]), np.array([-1.0, 2.0])):
        with pytest.raises(ValueError):
            mixsqp_module.mix_sqp(likelihood, x0=x)
        with pytest.raises(ValueError):
            mixsqp_module.mix_sqp_ordered(likelihood, np.empty((0, 2)), x)
    with pytest.raises(ValueError):
        mixsqp_module.mix_sqp_ordered(likelihood, np.ones((1, 3)), np.ones(2))


def test_native_buffer_guards():
    from mut_var.numerics import _core

    matrix = np.ones((4, 2), order="F")
    x = np.ones(2)
    w = np.ones(4)
    q = np.empty(4)
    with pytest.raises(ValueError):
        _core.compute_objective(matrix, x[:1], w, 4.0, q)
    with pytest.raises(ValueError):
        _core.compute_objective(matrix, x, w, 4.0, np.zeros(8)[::2])
    with pytest.raises(ValueError):
        _core.compute_grad_hess(matrix, x, w, 4.0, x.copy(), np.eye(2, order="F"), q, np.ones((3, 2), order="F"))
    with pytest.raises(ValueError):
        _core.line_search(matrix, x, w, 4.0, x, 0.0, x, q, np.empty(1))
