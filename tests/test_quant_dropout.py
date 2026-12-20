"""Regression tests for missing-fragment scale invariance in precursor quantification."""

from __future__ import annotations

import numpy as np
import pytest

from cupella import quant


def test_precursor_quant_no_scale_drop_bias_on_fragment_dropout() -> None:
    """Dropping a high-intensity fragment in one run must not inject a false fold-change."""
    F = np.array(
        [
            [5000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            [0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        ],
        dtype=np.float64,
    )
    p_int, _ = quant.interference_weighted_precursor_quant(F)
    assert np.all(np.isfinite(p_int))
    assert p_int[0] == pytest.approx(5000.0, rel=1e-12)
    assert p_int[1] == pytest.approx(5000.0, rel=1e-12)
    assert abs(np.log2(p_int[1] / p_int[0])) < 1e-12

    # In 3+ runs, a shared high-intensity fragment (observed in >=2 runs) stays in the component sum
    F3 = np.array(
        [
            [5000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            [5000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            [0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        ],
        dtype=np.float64,
    )
    p3, _ = quant.interference_weighted_precursor_quant(F3)
    assert np.allclose(p3, 10000.0, rtol=1e-12)


def test_precursor_quant_exact_fold_change_with_mixed_dropout() -> None:
    """Known 2x abundance ratio must be preserved when different fragments drop out across runs."""
    base = np.array([8000.0, 4000.0, 2000.0, 1000.0, 500.0, 500.0], dtype=np.float64)
    F = np.vstack([base, base, 2.0 * base, 2.0 * base])
    # Drop the most intense fragment in run 1 (1x) and second-most intense in run 3 (2x)
    F[1, 0] = 0.0
    F[3, 1] = 0.0
    p_int, _ = quant.interference_weighted_precursor_quant(F)
    assert np.all(np.isfinite(p_int))
    assert np.log2(p_int[1] / p_int[0]) == pytest.approx(0.0, abs=1e-12)
    assert np.log2(p_int[2] / p_int[0]) == pytest.approx(1.0, abs=1e-12)
    assert np.log2(p_int[3] / p_int[1]) == pytest.approx(1.0, abs=1e-12)


def test_precursor_quant_staggered_dropout_non_symmetric_shifts() -> None:
    """Pairwise median-ratio least squares must recover exact log2 ratios under staggered dropout."""
    # True log2 run shifts = [0.0, 1.0, 3.0] with Run 0 missing f0 and Run 2 missing f2
    base = np.array([1024.0, 1024.0, 1024.0], dtype=np.float64)
    F = np.vstack([base, 2.0 * base, 8.0 * base])
    F[0, 0] = 0.0
    F[2, 2] = 0.0
    p_int, interf = quant.interference_weighted_precursor_quant(F)
    assert np.all(np.isfinite(p_int))
    assert np.log2(p_int[1] / p_int[0]) == pytest.approx(1.0, abs=1e-10)
    assert np.log2(p_int[2] / p_int[1]) == pytest.approx(2.0, abs=1e-10)
    assert np.log2(p_int[2] / p_int[0]) == pytest.approx(3.0, abs=1e-10)
    assert np.all(interf < 1e-10)


def test_precursor_quant_chained_staircase_no_truncation() -> None:
    """Long chained-dropout matrices must solve exactly without iterative truncation."""
    k = 20
    shifts = np.linspace(0.0, 4.0, k)
    base = np.linspace(1000.0, 3000.0, k)
    F = np.zeros((k, k), dtype=np.float64)
    for r in range(k):
        F[r, r] = base[r] * (2.0 ** shifts[r])
        if r + 1 < k:
            F[r, r + 1] = base[r + 1] * (2.0 ** shifts[r])
    p_int, interf = quant.interference_weighted_precursor_quant(F)
    assert np.all(np.isfinite(p_int))
    est = np.log2(p_int) - np.log2(p_int[0])
    assert np.allclose(est, shifts, atol=1e-10)
    assert np.all(interf < 1e-10)


def test_precursor_quant_singleton_interference_fragment_excluded() -> None:
    """A 1-run-only interference fragment must not inflate every run in the component."""
    F = np.array(
        [
            [1000.0, 1000.0, 1000.0, 0.0],
            [1000.0, 1000.0, 1000.0, 50000.0],
            [1000.0, 1000.0, 5000.0, 0.0],
            [1000.0, 1000.0, 1000.0, 0.0],
        ],
        dtype=np.float64,
    )
    p_int, interf = quant.interference_weighted_precursor_quant(F)
    assert np.all(np.isfinite(p_int))
    assert p_int[0] == pytest.approx(3000.0, rel=1e-6)
    assert p_int[1] == pytest.approx(3000.0, rel=1e-6)
    assert p_int[3] == pytest.approx(3000.0, rel=1e-6)
    # Run 2 has a 5x shared-fragment spike; Cauchy weighting keeps it strongly damped
    assert abs(np.log2(p_int[2] / p_int[0])) < 0.25
    assert np.all(interf >= 0.0)


def test_precursor_quant_zero_residual_and_large_scale_safe() -> None:
    """Zero-MAD matrices hit the 0.25 scale floor cleanly, and _log2sumexp avoids sum overflow."""
    # All shared residuals are zero -> mad == 0.0 -> scale = max(0.25, 0.0) = 0.25 -> w = 1.0
    F_zero = np.array([[1000.0, 2000.0], [2000.0, 4000.0]], dtype=np.float64)
    p_z, interf_z = quant.interference_weighted_precursor_quant(F_zero)
    assert np.all(np.isfinite(p_z))
    assert p_z[0] == pytest.approx(3000.0, rel=1e-12)
    assert p_z[1] == pytest.approx(6000.0, rel=1e-12)
    assert np.all(interf_z < 1e-12)

    # Zero MAD with one 16x outlier: the 0.25 scale floor yields z >> 1 and strongly down-weights it
    F_mad0 = np.array(
        [
            [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            [1000.0, 1000.0, 1000.0, 1000.0, 16000.0],
        ],
        dtype=np.float64,
    )
    p_m, _ = quant.interference_weighted_precursor_quant(F_mad0)
    assert np.all(np.isfinite(p_m))
    assert abs(np.log2(p_m[1] / p_m[0])) < 0.2

    # Raw sum of consensus fragment medians (3 * 1e308) overflows float64,
    # whereas the lowest run (0.125x) fits in float64; _log2sumexp keeps run 2 finite
    # and runs 0-1 return inf cleanly without raising OverflowError.
    F_fit = np.array(
        [
            [1.0e308, 1.0e308, 1.0e308],
            [1.0e308, 1.0e308, 1.0e308],
            [1.25e307, 1.25e307, 1.25e307],
        ],
        dtype=np.float64,
    )
    p_f, _ = quant.interference_weighted_precursor_quant(F_fit)
    assert np.isinf(p_f[0]) and np.isinf(p_f[1])
    assert np.isfinite(p_f[2])
    assert p_f[2] == pytest.approx(3.75e307, rel=1e-12)


def test_precursor_quant_disjoint_fragment_components_stay_independent() -> None:
    """Runs that share zero observed fragments must keep independent intensity scales."""
    # Singleton-only disjoint fallback
    F_single = np.array(
        [
            [10000.0, 0.0],
            [0.0, 100.0],
        ],
        dtype=np.float64,
    )
    p_single, _ = quant.interference_weighted_precursor_quant(F_single)
    assert p_single[0] == pytest.approx(10000.0, rel=1e-12)
    assert p_single[1] == pytest.approx(100.0, rel=1e-12)

    # Two disjoint multi-run shared-fragment components
    F_comp = np.array(
        [
            [5000.0, 5000.0, 0.0, 0.0],
            [10000.0, 10000.0, 0.0, 0.0],
            [0.0, 0.0, 50.0, 50.0],
            [0.0, 0.0, 100.0, 100.0],
        ],
        dtype=np.float64,
    )
    p_comp, _ = quant.interference_weighted_precursor_quant(F_comp)
    assert np.log2(p_comp[1] / p_comp[0]) == pytest.approx(1.0, abs=1e-12)
    assert np.log2(p_comp[3] / p_comp[2]) == pytest.approx(1.0, abs=1e-12)
    assert p_comp[0] > 1000.0 and p_comp[2] < 500.0


def test_precursor_quant_handles_inf_and_single_run() -> None:
    """Non-finite (+inf) entries must be ignored instead of propagating inf intensities."""
    F1 = np.array([[np.inf, 1000.0, 2000.0]], dtype=np.float64)
    p1, _ = quant.interference_weighted_precursor_quant(F1)
    assert p1[0] == pytest.approx(3000.0, rel=1e-12)

    F2 = np.array(
        [
            [np.inf, 1000.0, 2000.0],
            [500.0, 1000.0, 2000.0],
        ],
        dtype=np.float64,
    )
    p2, _ = quant.interference_weighted_precursor_quant(F2)
    assert np.all(np.isfinite(p2))
    assert np.log2(p2[1] / p2[0]) == pytest.approx(0.0, abs=1e-12)
