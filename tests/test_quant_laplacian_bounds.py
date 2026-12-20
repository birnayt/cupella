"""Regression tests for overflow NaN, Stage-2 disconnect, and NaN propagation in pairwise-Laplacian quant."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import quant


def _analytical_two_run_extreme(hi: float, ratio: float) -> tuple[np.ndarray, float]:
    """Closed-form solution for [[lo,lo,lo,hi,hi], [lo,lo,lo,ratio*hi,ratio*hi]] with hi >> lo."""
    delta = 0.01
    gamma_miss = 0.25
    c_neg = 0.50
    w_lo = 1.0 / (1.0 + delta * delta)
    neff = 3.0 * w_lo + 2.0

    # Stage 1: saturated prior ties (r_pr = 0), 3 of 5 shared fragments have dv = 0 -> beta = [0, 0],
    # alpha[3..4] = log2(hi) + 0.5 * log2(ratio), mad = 0 -> scale = 0.25.
    # Stage 2 unclamped cleaned prior: run 0 has z <= 0 (wr = 1.0 -> 2*hi),
    # run 1 has z = +2*log2(ratio) (wr = wr1 -> 2*(wr1*ratio + (1 - wr1)*sqrt(ratio))*hi).
    l_ratio = math.log2(ratio)
    z = 2.0 * l_ratio
    wr1 = 1.0 / (1.0 + z * z)
    r_pr = -math.log2(wr1 * ratio + (1.0 - wr1) * math.sqrt(ratio))

    # Stage 2: edge (0, 1) with lo residuals = 0 and hi residuals = (-z, +z).
    wi = 1.0 / (1.0 + c_neg * z * z)
    wj = wr1
    ws = 3.0 * w_lo * w_lo + 2.0 * wi * wj
    num = -2.0 * wi * wj * l_ratio
    le = gamma_miss * (neff - ws)
    rij = (num + le * r_pr) / (ws + le)
    b0, b1 = 0.5 * rij, -0.5 * rij

    # Stage 2 active-fragment alpha (re-evaluates Cauchy weights with updated beta) and scale pinning.
    zi_a = (-0.5 * l_ratio - b0) / 0.25
    zj_a = (0.5 * l_ratio - b1) / 0.25
    wi_a = 1.0 / (1.0 + zi_a * zi_a) if zi_a > 0.0 else 1.0 / (1.0 + c_neg * zi_a * zi_a)
    wj_a = 1.0 / (1.0 + zj_a * zj_a) if zj_a > 0.0 else 1.0 / (1.0 + c_neg * zj_a * zj_a)
    alpha_hi = math.log2(hi) + (wi_a * (-b0) + wj_a * (l_ratio - b1)) / (wi_a + wj_a)
    log2_c = alpha_hi + 1.0
    expected = np.array([2.0 ** (log2_c + b0), 2.0 ** (log2_c + b1)], dtype=np.float64)
    return expected, -rij


@pytest.mark.parametrize("ratio", [1.5, 2.0])
@pytest.mark.parametrize("hi", [1e147, 5e147, 1e148, 2e148, 1e160])
def test_quant_overflow_ratio_matches_analytical_and_cpp(hi: float, ratio: float) -> None:
    """Extreme dynamic range (finite sum, sum overflow past DBL_MAX, and u=+inf) must match exact math."""
    lo = 1e-160
    F = np.array([
        [lo, lo, lo, hi, hi],
        [lo, lo, lo, ratio * hi, ratio * hi],
    ], dtype=np.float64)
    expected, exp_lfc = _analytical_two_run_extreme(hi, ratio)
    p_py, _ = quant.interference_weighted_precursor_quant(F)
    p_cpp = np.asarray(ext.interference_weighted_precursor_quant_batch(F[None, :, :], 1))[0]
    assert np.all(np.isfinite(p_py)) and np.all(p_py > 0.0)
    assert np.all(np.isfinite(p_cpp)) and np.all(p_cpp > 0.0)
    assert abs(math.log2(p_py[1] / p_py[0]) - exp_lfc) < 1e-12
    assert abs(math.log2(p_cpp[1] / p_cpp[0]) - exp_lfc) < 1e-12
    assert np.allclose(p_py, expected, rtol=1e-12, atol=0.0)
    assert np.allclose(p_cpp, expected, rtol=1e-12, atol=0.0)


def test_quant_degree1_overflow_matches_analytical_and_cpp() -> None:
    """Degree-1 overflowing fragments saturate to cap_mult=4 in Stage 1 and Stage 2 priors."""
    lo = 1e-160
    F = np.array([
        [lo, lo, lo, 1e160, 0.0],
        [lo, lo, lo, 0.0, 2e160],
    ], dtype=np.float64)
    expected = np.array([3.0 * lo, 3.0 * lo], dtype=np.float64)
    p_py, _ = quant.interference_weighted_precursor_quant(F)
    p_cpp = np.asarray(ext.interference_weighted_precursor_quant_batch(F[None, :, :], 1))[0]
    assert np.all(np.isfinite(p_py)) and np.all(p_py > 0.0)
    assert np.all(np.isfinite(p_cpp)) and np.all(p_cpp > 0.0)
    assert np.allclose(p_py, expected, rtol=1e-12, atol=0.0)
    assert np.allclose(p_cpp, expected, rtol=1e-12, atol=0.0)


def test_quant_stage2_keeps_underflow_bridge_connected() -> None:
    """When shared bridge weights underflow to 0.0, Stage 2 must use r_pr (log2(10)), not bridge (log2(4))."""
    for exp in (-100, -160):
        v0 = 10.0 ** exp
        v1 = 4.0 * v0  # Distinct from the 10x active-fragment prior ratio.
        F = np.array([
            [v0, 1.0, 1.0, 0.0, 0.0],
            [v1, 0.0, 0.0, 10.0, 10.0],
            [0.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 20.0, 20.0],
        ], dtype=np.float64)
        p_py, _ = quant.interference_weighted_precursor_quant(F)
        p_cpp = np.asarray(ext.interference_weighted_precursor_quant_batch(F[None, :, :], 1))[0]
        assert np.all(np.isfinite(p_py)) and np.all(p_py > 0.0)
        assert np.all(np.isfinite(p_cpp)) and np.all(p_cpp > 0.0)
        lfc01 = math.log2(p_py[1] / p_py[0])
        assert abs(lfc01 - math.log2(10.0)) < 1e-6, f"exp={exp}: lfc01={lfc01}"
        assert abs(lfc01 - math.log2(4.0)) > 1.0
        assert abs(math.log2(p_py[2] / p_py[0]) - 1.0) < 1e-6
        assert abs(math.log2(p_py[3] / p_py[1]) - 1.0) < 1e-6
        assert np.allclose(p_py, p_cpp, rtol=1e-12, atol=0.0)


def test_quant_stage2_propagates_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """NaN entering Stage-2 edge weights (ws or le) must propagate into lap rather than drop the edge."""
    real_solve = quant._solve_pinned_laplacian
    calls = 0
    seen_lap: list[np.ndarray] = []

    def _inject_stage1_nan(lap: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 1:
            return np.full(rhs.size, np.nan, dtype=np.float64)
        seen_lap.append(lap.copy())
        return real_solve(lap, rhs)

    monkeypatch.setattr(quant, "_solve_pinned_laplacian", _inject_stage1_nan)
    F = np.array([
        [1000.0, 2000.0, 3000.0],
        [1500.0, 3000.0, 4500.0],
    ], dtype=np.float64)
    p_py, _ = quant.interference_weighted_precursor_quant(F)
    assert calls == 2
    assert len(seen_lap) == 1 and np.all(np.isnan(seen_lap[0]))
    assert np.all(np.isnan(p_py))


def test_quant_pre_pr_golden_normal_range() -> None:
    """Golden outputs captured from unmodified v0.3.0 (1e9f6c8) stay unchanged on normal dynamic range."""
    golden = [
        (
            np.array([
                [1000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
                [2000.0, 1000.0, 400.0, 200.0, 100.0, 50.0],
                [500.0, 250.0, 100.0, 50.0, 25.0, 12.5],
            ], dtype=np.float64),
            np.array([1874.999999999999, 3749.999999999998, 937.4999999999995], dtype=np.float64),
        ),
        (
            np.array([
                [5000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
                [0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            ], dtype=np.float64),
            np.array([5045.368713517721, 4954.978441782851], dtype=np.float64),
        ),
        (
            np.array([
                [1000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
                [100000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
                [250.0, 125.0, 50.0, 25.0, 0.0, 0.0],
            ], dtype=np.float64),
            np.array([1864.1887454087325, 1882.32597442559, 461.51956439034063], dtype=np.float64),
        ),
        (
            np.array([
                [1000.0, 500.0, 200.0, 100.0, 75.0, 75000.0],
                [1000.0, 500.0, 200.0, 100.0, 75.0, 0.0],
                [500.0, 250.0, 100.0, 50.0, 37.5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ], dtype=np.float64),
            np.array([1914.3256647242529, 1856.0262910885583, 928.0131455442792, np.nan], dtype=np.float64),
        ),
    ]
    for F, expected in golden:
        p_py, _ = quant.interference_weighted_precursor_quant(F)
        p_cpp = np.asarray(ext.interference_weighted_precursor_quant_batch(F[None, :, :], 1))[0]
        nan_mask = np.isnan(expected)
        assert np.array_equal(np.isnan(p_py), nan_mask)
        assert np.array_equal(np.isnan(p_cpp), nan_mask)
        ok = ~nan_mask
        assert np.allclose(p_py[ok], expected[ok], rtol=1e-13, atol=0.0)
        assert np.allclose(p_cpp[ok], expected[ok], rtol=1e-13, atol=0.0)


def test_quant_normal_path_parity_and_cpp_match() -> None:
    """Normal in-range matrices remain finite, exact, and Python/C++ identical."""
    rng = np.random.default_rng(19)
    mats = np.exp2(rng.normal(12.0, 1.5, size=(64, 5, 6)))
    mats[rng.random(mats.shape) < 0.2] = 0.0
    p_cpp_b = np.asarray(ext.interference_weighted_precursor_quant_batch(mats, 1))
    for i in range(mats.shape[0]):
        p_py_i, _ = quant.interference_weighted_precursor_quant(mats[i])
        assert np.array_equal(np.isnan(p_py_i), np.isnan(p_cpp_b[i]))
        assert np.array_equal(np.isfinite(p_py_i), np.isfinite(p_cpp_b[i]))
        fin = np.isfinite(p_py_i)
        if fin.any():
            assert np.allclose(p_py_i[fin], p_cpp_b[i, fin], rtol=1e-12, atol=0.0)
