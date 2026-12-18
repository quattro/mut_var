"""Numerical checks for the quadratic deletion path and weighted jackknife."""

import numpy as np
import pytest

from mut_var.numerics.loco import _block_information, _jackknife_se, _quadratic_paths, _quadratic_step
from mut_var.numerics.mixsqp import build_constraints_matrix
from mut_var.types import RESULTS


def test_information_recovers_direct_scores_without_mutating_likelihood():
    likelihood = np.array([[0.1, 0.4, 0.8], [1.0, 0.2, 0.3], [2e-290, 1e-290, 3e-290]])
    original = likelihood.copy()
    x = np.array([0.6, 0.4, 0.0])
    rows = np.array([0, 2])
    h = _block_information(likelihood, rows, x)
    scores = original[rows] / (original[rows] @ x)[:, None]
    np.testing.assert_allclose(h, scores.T @ scores)
    np.testing.assert_allclose(h @ x, scores.sum(0))
    np.testing.assert_array_equal(likelihood, original)


def test_deletion_step_uses_retained_denominator_and_keeps_spike_prior():
    # One-hot observations give a diagonal Hessian, so solve the quadratic by hand.
    likelihood = np.eye(2)[[0, 1, 0, 1, 1, 0]]
    chrom = np.array([1, 1, 2, 2, 2, 3])
    x = np.array([0.8, 0.2])
    paths = _quadratic_paths(likelihood, np.full(6, 0.1), chrom, np.array([]), x[None, :], np.array([9.0, 0]), False)
    # Removing chr3 leaves 2 spike rows plus the 9 prior copies, and 3 signals.
    raw = 2 * x - 14 * x**2 / np.array([11, 3])
    assert paths[3].ok
    np.testing.assert_allclose(paths[3].value[0], raw / raw.sum(), atol=1e-8)


def test_ordering_uses_previous_deletion_and_preserves_zero():
    previous = np.array([0.5, 0.3, 0.0, 0.2])
    center = np.array([0.3, 0.1, 0.1, 0.5])
    weights, violation, residual = _quadratic_step(np.eye(4) * 10, center, previous, True)
    assert weights[2] == 0
    assert weights[0] >= 0.5 - 1e-10
    assert weights.sum() == pytest.approx(1.0)
    assert np.max(build_constraints_matrix(previous, constrain_spike=True) @ weights) <= 1e-10
    assert violation <= 1e-10
    assert residual < 1e-7


def test_empty_deletion_is_isolated():
    paths = _quadratic_paths(
        np.ones((4, 2)),
        np.array([0.3, 0.3, 0.05, 0.05]),
        np.array([1, 1, 2, 2]),
        np.array([0.1]),
        np.array([[0.5, 0.5], [0.5, 0.5]]),
        np.zeros(2),
        False,
    )
    assert paths[1].result == RESULTS.empty_subset
    assert paths[2].ok


def test_count_weighted_jackknife():
    # Group means 1, 3, 7 and group sizes 1, 2, 3. For a sample mean
    # pseudovalues recover the group means and their weighted mean is 28/6.
    se = _jackknife_se(np.array(28 / 6), np.array([27 / 5, 22 / 4, 7 / 3]), np.array([1, 2, 3]))
    expected = np.sqrt(((1 - 28 / 6) ** 2 / 5 + (3 - 28 / 6) ** 2 / 2 + (7 - 28 / 6) ** 2) / 3)
    assert se == pytest.approx(expected)
    values = np.array([[1.0, 3.0], [2.0, 6.0], [4.0, 1.0]])
    np.testing.assert_allclose(_jackknife_se(np.array([2.0, 3.0]), values, np.ones(3)), values.std(axis=0) * np.sqrt(2))


def test_undefined_full_data_score_fails_all_quadratic_paths():
    # No active component gives the second observation positive likelihood.
    paths = _quadratic_paths(
        np.eye(2), np.array([0.1, 0.2]), np.array([1, 2]), np.array([]), np.array([[1.0, 0.0]]), np.zeros(2), False
    )
    assert set(paths) == {1, 2}
    assert all(sol.result == RESULTS.nonfinite_objective for sol in paths.values())
