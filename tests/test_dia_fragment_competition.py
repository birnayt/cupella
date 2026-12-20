"""Regression tests for exact m/z bucket probing in DIA fragment competition."""

from __future__ import annotations

import numpy as np

from cupella import _cupella_ext as ext


def _ref_compete_dia_fragments(
    scores: np.ndarray,
    prec_idx: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    strip_idx: np.ndarray,
    rt_apex: np.ndarray,
    frag_areas: np.ndarray,
    foff_lib: np.ndarray,
    fmz_lib: np.ndarray,
    run_ms2_tol_ppm: np.ndarray,
    run_rt_tol_min: np.ndarray,
    sc_cut: float,
    floor_sc: float,
    max_sc: float,
    min_unclaimed: int,
) -> np.ndarray:
    """Exact O(N^2) reference implementation of greedy DIA fragment competition."""
    sc_out = scores.astype(np.float64, copy=True)
    n = scores.size
    if n == 0:
        return sc_out
    span_sc = max(1.0, max_sc - floor_sc)
    active = np.flatnonzero(scores >= sc_cut)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in active.tolist():
        buckets.setdefault((int(run_idx[idx]), int(strip_idx[idx])), []).append(idx)
    n_fa_cols = frag_areas.shape[1]
    for (ri, _si), items in buckets.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda idx: (-float(scores[idx]), int(pair_id[idx]), int(decoy_rank[idx])))
        tol_ppm = float(run_ms2_tol_ppm[ri])
        rt_tol = float(run_rt_tol_min[ri])
        claimed: list[tuple[float, float, int]] = []
        for idx in items:
            pi = int(prec_idx[idx])
            fo = int(foff_lib[pi])
            nf = min(min(n_fa_cols, 32), int(foff_lib[pi + 1]) - fo)
            if nf <= 0:
                continue
            rt_i = float(rt_apex[idx])
            pid_i = int(pair_id[idx])
            obs_mzs: list[float] = []
            n_un = 0
            for k in range(nf):
                if frag_areas[idx, k] <= 0.0:
                    continue
                fm = float(fmz_lib[fo + k])
                if not np.isfinite(fm) or fm <= 0.0:
                    continue
                max_bucket_key = float(min(1 << np.finfo(np.float64).nmant, np.iinfo(np.int64).max // 4))
                if not (fm * 100.0 <= max_bucket_key):
                    continue
                tol = max(0.0015, fm * tol_ppm * 1e-6)
                obs_mzs.append(fm)
                is_cl = any(
                    c_pid != pid_i and abs(c_rt - rt_i) <= rt_tol and abs(c_mz - fm) <= tol
                    for c_rt, c_mz, c_pid in claimed
                )
                if not is_cl:
                    n_un += 1
            if obs_mzs and n_un < min_unclaimed:
                sc_out[idx] = floor_sc - 1.0 + 1e-3 * (float(scores[idx]) - max_sc) / span_sc
            elif obs_mzs:
                for fm in obs_mzs:
                    claimed.append((rt_i, fm, pid_i))
    return sc_out


def test_compete_dia_fragments_high_mz_beyond_single_bucket() -> None:
    """Co-eluting fragments within ppm tolerance above 500 Da (>0.01 Da) must compete."""
    # At 1000..1500 Da with 20 ppm tolerance, tol = 0.020..0.030 Da (2..3 buckets of 0.01 Da).
    fmz = np.array(
        [1000.000, 1100.000, 1200.000, 1300.000, 1400.000, 1500.000]
        + [1000.018, 1100.018, 1200.018, 1300.018, 1400.018, 1500.018],
        dtype=np.float64,
    )
    foff = np.array([0, 6, 12], dtype=np.int64)
    scores = np.array([20.0, 15.0], dtype=np.float64)
    prec_idx = np.array([0, 1], dtype=np.int32)
    pair_id = np.array([10, 20], dtype=np.int32)
    decoy_rank = np.array([0, 0], dtype=np.int32)
    run_idx = np.array([0, 0], dtype=np.int32)
    strip_idx = np.array([0, 0], dtype=np.int32)
    rt_apex = np.array([10.0, 10.02], dtype=np.float32)
    frag_areas = np.ones((2, 6), dtype=np.float64) * 1000.0
    tol_ppm = np.array([20.0], dtype=np.float64)
    rt_tol = np.array([0.2], dtype=np.float64)

    out = np.asarray(
        ext.compete_dia_fragments(
            scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
            rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 20.0, 3, 1,
        ),
        dtype=np.float64,
    )
    ref = _ref_compete_dia_fragments(
        scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
        rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 20.0, 3,
    )
    assert out[0] == 20.0
    assert out[1] < 15.0  # Peak 1 shares all 6 fragments within 20 ppm and must be demoted
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-12)


def test_compete_dia_fragments_matches_exact_quadratic_reference() -> None:
    """Bucketed competition must exactly match brute-force tolerance checks across ppm regimes."""
    rng = np.random.default_rng(2026)
    for tol_ppm_val in (10.0, 20.0, 35.0):
        n_prec = 60
        n_frags = 6
        base_mzs = rng.uniform(300.0, 1800.0, size=(15, n_frags))
        fmz_list = []
        for i in range(n_prec):
            src = base_mzs[i % 15]
            jitter = rng.uniform(-1.5, 1.5, size=n_frags) * (src * tol_ppm_val * 1e-6)
            fmz_list.append(src + jitter)
        fmz = np.concatenate(fmz_list).astype(np.float64)
        foff = np.arange(0, (n_prec + 1) * n_frags, n_frags, dtype=np.int64)
        scores = rng.uniform(5.0, 30.0, size=n_prec).astype(np.float64)
        prec_idx = np.arange(n_prec, dtype=np.int32)
        pair_id = np.arange(n_prec, dtype=np.int32)
        decoy_rank = np.zeros(n_prec, dtype=np.int32)
        run_idx = np.zeros(n_prec, dtype=np.int32)
        strip_idx = np.zeros(n_prec, dtype=np.int32)
        rt_apex = rng.uniform(10.0, 10.6, size=n_prec).astype(np.float32)
        frag_areas = rng.uniform(100.0, 5000.0, size=(n_prec, n_frags)).astype(np.float64)
        tol_ppm = np.array([tol_ppm_val], dtype=np.float64)
        rt_tol = np.array([0.25], dtype=np.float64)
        floor_sc = float(np.min(scores))
        max_sc = float(np.max(scores))

        out = np.asarray(
            ext.compete_dia_fragments(
                scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
                rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, floor_sc, max_sc, 3, 2,
            ),
            dtype=np.float64,
        )
        ref = _ref_compete_dia_fragments(
            scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
            rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, floor_sc, max_sc, 3,
        )
        np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-12)


def test_compete_dia_fragments_large_mz_and_nonfinite_safe() -> None:
    """Full-scan fallback handles huge m/z across the int32 boundary and skips invalid m/z."""
    # At 20 ppm around 2.15e7, tol is ~429.5 Da (span ~42,951 > 3 claimed buckets),
    # exercising the full-scan fallback and verifying NaN, inf, <= 0, and overflow m/z are skipped.
    fmz = np.array(
        [21474836.45, 21474836.46, 3.0e8, np.nan, np.inf, 1.0e20]
        + [21474836.49, 21474836.50, 3.0e8 + 100.0, -5.0, 0.0, 1.0e20],
        dtype=np.float64,
    )
    foff = np.array([0, 6, 12], dtype=np.int64)
    scores = np.array([12.0, 10.0], dtype=np.float64)
    prec_idx = np.array([0, 1], dtype=np.int32)
    pair_id = np.array([1, 2], dtype=np.int32)
    decoy_rank = np.array([0, 0], dtype=np.int32)
    run_idx = np.array([0, 0], dtype=np.int32)
    strip_idx = np.array([0, 0], dtype=np.int32)
    rt_apex = np.array([5.0, 5.0], dtype=np.float32)
    frag_areas = np.ones((2, 6), dtype=np.float64)
    tol_ppm = np.array([20.0], dtype=np.float64)
    rt_tol = np.array([0.2], dtype=np.float64)
    out = np.asarray(
        ext.compete_dia_fragments(
            scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
            rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 12.0, 2, 1,
        ),
        dtype=np.float64,
    )
    ref = _ref_compete_dia_fragments(
        scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
        rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 12.0, 2,
    )
    assert np.all(np.isfinite(out))
    assert out[0] == 12.0
    assert out[1] < 0.0  # All 3 valid fragments are claimed by precursor 0; invalid entries are skipped
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-12)


def test_compete_dia_fragments_int64_banded_boundary() -> None:
    """Banded int64 bucket lookup (tol_ppm=0, span=2, 6 claimed buckets) must cross INT32_MAX cleanly."""
    # With tol_ppm=0.0, tol=0.0015 Da and span_bins=ceil(0.0015*100)+1=2, so 2*span_bins+1=5 <= 6
    # claimed buckets, forcing the banded bucket lookup path rather than the full-scan fallback.
    # Five buckets sit safely below INT32_MAX - 2 (avoiding the 2^32 wraparound hang on int32),
    # and the sixth pair straddles INT32_MAX/100 (21474836.4745 -> 2147483647, 21474836.4755 -> 2147483648).
    p0 = [21474836.3945, 21474836.4045, 21474836.4145, 21474836.4245, 21474836.4345, 21474836.4745]
    p1 = [21474836.3955, 21474836.4055, 21474836.4155, 21474836.4255, 21474836.4355, 21474836.4755]
    p2 = [21474836.3995, 21474836.4095, 21474836.4195, 21474836.4295, 21474836.4395, 21474836.4795]
    assert len({round(m * 100.0) for m in p0}) == 6
    assert round(p0[5] * 100.0) == np.iinfo(np.int32).max
    assert round(p1[5] * 100.0) == np.iinfo(np.int32).max + 1
    assert all(abs(b - a) <= 0.0015 for a, b in zip(p0, p1))
    assert all(abs(c - a) > 0.0015 for a, c in zip(p0, p2))

    fmz = np.array(p0 + p1 + p2, dtype=np.float64)
    foff = np.array([0, 6, 12, 18], dtype=np.int64)
    scores = np.array([12.0, 10.0, 8.0], dtype=np.float64)
    prec_idx = np.array([0, 1, 2], dtype=np.int32)
    pair_id = np.array([1, 2, 3], dtype=np.int32)
    decoy_rank = np.array([0, 0, 0], dtype=np.int32)
    run_idx = np.array([0, 0, 0], dtype=np.int32)
    strip_idx = np.array([0, 0, 0], dtype=np.int32)
    rt_apex = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    frag_areas = np.ones((3, 6), dtype=np.float64)
    tol_ppm = np.array([0.0], dtype=np.float64)
    rt_tol = np.array([0.2], dtype=np.float64)

    out = np.asarray(
        ext.compete_dia_fragments(
            scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
            rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 12.0, 1, 1,
        ),
        dtype=np.float64,
    )
    ref = _ref_compete_dia_fragments(
        scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx,
        rt_apex, frag_areas, foff, fmz, tol_ppm, rt_tol, -10.0, 0.0, 12.0, 1,
    )
    assert np.all(np.isfinite(out))
    assert out[0] == 12.0
    assert out[1] < 0.0  # All 6 boundary-crossing fragments within 0.0015 Da are claimed by precursor 0
    assert out[2] == 8.0  # Fragments 0.0050 Da away remain unclaimed
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-12)
