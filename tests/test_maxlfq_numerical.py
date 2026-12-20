"""Regression tests for overflow/underflow-safe scale pinning in MaxLFQ rollup."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cupella import quant


def test_maxlfq_large_log2_no_overflow() -> None:
    """Log2 intensities above float64 exponent limit (1024) must stay finite and exact."""
    M = np.array([[1030.0, 1031.0], [1029.0, 1030.0]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        prof = quant.maxlfq_rollup(M)
    assert np.all(np.isfinite(prof))
    assert (prof[1] - prof[0]) == pytest.approx(1.0, abs=1e-12)
    expected_0 = 1030.0 + np.log2(1.5)
    assert prof[0] == pytest.approx(expected_0, abs=1e-12)
    assert prof[1] == pytest.approx(expected_0 + 1.0, abs=1e-12)


def test_maxlfq_singleton_large_and_small_log2() -> None:
    """Single-run connected components must not overflow or underflow."""
    M_hi = np.array([[1030.0], [1029.0]], dtype=np.float64)
    M_lo = np.array([[-1100.0], [-1101.0]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p_hi = quant.maxlfq_rollup(M_hi)
        p_lo = quant.maxlfq_rollup(M_lo)
    assert p_hi[0] == pytest.approx(1030.0 + np.log2(1.5), abs=1e-12)
    assert p_lo[0] == pytest.approx(-1100.0 + np.log2(1.5), abs=1e-12)


def test_maxlfq_small_negative_log2_no_clamp_distortion() -> None:
    """Very small log2 intensities (<-40) must preserve their exact intensity scale."""
    M = np.array([[-60.0, -59.0], [-61.0, -60.0]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        prof = quant.maxlfq_rollup(M)
    assert np.all(np.isfinite(prof))
    assert (prof[1] - prof[0]) == pytest.approx(1.0, abs=1e-12)
    expected_0 = -60.0 + np.log2(1.5)
    assert prof[0] == pytest.approx(expected_0, abs=1e-12)
    assert prof[1] == pytest.approx(expected_0 + 1.0, abs=1e-12)


def test_maxlfq_translation_equivariance() -> None:
    """Adding a constant offset c to all observed log2 intensities shifts prof by exactly c."""
    M = np.array(
        [
            [20.0, 21.5, np.nan, 19.0],
            [18.0, 19.5, 22.0, np.nan],
            [21.0, np.nan, 25.0, 20.0],
        ],
        dtype=np.float64,
    )
    base = quant.maxlfq_rollup(M)
    for shift in (-100.0, 500.0, 1020.0):
        shifted = quant.maxlfq_rollup(M + shift)
        np.testing.assert_allclose(shifted - base, shift, rtol=0.0, atol=1e-11)


def test_maxlfq_disconnected_components_and_all_nan_run() -> None:
    """Multi-run component, singleton component, and all-NaN run in one matrix at extreme scale."""
    M = np.array(
        [
            [1030.0, 1031.0, np.nan, np.nan],
            [1029.0, 1030.0, np.nan, np.nan],
            [np.nan, np.nan, -1100.0, np.nan],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        prof = quant.maxlfq_rollup(M)
    assert prof[0] == pytest.approx(1030.0 + np.log2(1.5), abs=1e-12)
    assert prof[1] == pytest.approx(1031.0 + np.log2(1.5), abs=1e-12)
    assert prof[2] == pytest.approx(-1100.0, abs=1e-12)
    assert np.isnan(prof[3])
