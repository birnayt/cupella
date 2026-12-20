"""Hardening tests for precursor quantification parity/invariances and fail-closed UTF-8 library loading."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import cli, library
from cupella.quant import interference_weighted_precursor_quant


# ---------------------------------------------------------------------------
# 1. Fail-closed non-UTF8 pyarrow library loading
# ---------------------------------------------------------------------------

_TSV_HEADER = (
    b"PrecursorMz\tProductMz\tLibraryIntensity\tPrecursorCharge\t"
    b"ModifiedPeptideSequence\tPeptideSequence\tNormalizedRetentionTime\t"
    b"ProteinId\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\n"
)


@pytest.mark.parametrize(
    "bad_row",
    [
        b"500.25\t400.2\t100.0\t2\tPEPTID\xe9K\tPEPTIDEK\t10.0\tP\xff1\ty\t4\t1\n",
        b"500.25\t400.2\t100.0\t2\tPEPTIDEK\tPEPTIDEK\t10.0\tP\xff1\ty\t4\t1\n",
        b"500.25\t400.2\t100.0\t2\tPEPTID\xe9K\tPEPTIDEK\t10.0\tP1\ty\t4\t1\n",
    ],
)
def test_non_utf8_library_raises_unicode_decode_error(tmp_path: Path, bad_row: bytes) -> None:
    p = tmp_path / "bad_utf8.tsv"
    p.write_bytes(_TSV_HEADER + bad_row * 4)
    with pytest.raises(UnicodeDecodeError):
        library.load_tsv_library(p, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)


def test_non_utf8_late_block_raises_unicode_decode_error(tmp_path: Path) -> None:
    p = tmp_path / "late_bad_utf8.tsv"
    ok_row = b"500.25\t400.2\t100.0\t2\tPEPTIDEK\tPEPTIDEK\t10.0\tP1\ty\t4\t1\n"
    bad_row = b"500.25\t400.2\t100.0\t2\tPEPTIDEK\tPEPTIDEK\t10.0\tP\xff1\ty\t4\t1\n"
    with p.open("wb") as f:
        f.write(_TSV_HEADER)
        f.write(ok_row * 30_000)
        f.write(bad_row)
    with pytest.raises(UnicodeDecodeError):
        library._read_tsv_columns(p, ["ModifiedPeptideSequence", "ProteinId"])


def test_non_utf8_library_cli_exits_2(tmp_path: Path) -> None:
    lib_p = tmp_path / "bad_prot.tsv"
    lib_p.write_bytes(
        _TSV_HEADER + b"500.25\t400.2\t100.0\t2\tPEPTIDEK\tPEPTIDEK\t10.0\tP\xff1\ty\t4\t1\n" * 4
    )
    mgf_p = tmp_path / "tiny.mgf"
    mgf_p.write_text("BEGIN IONS\nTITLE=s1\nRTINSECONDS=10\nPEPMASS=500.25\nCHARGE=2+\n400.2 100.0\nEND IONS\n")
    out_d = tmp_path / "out"
    rc = cli.main(["search", str(mgf_p), "--library", str(lib_p), "--out", str(out_d)])
    assert rc == 2


def test_valid_non_ascii_utf8_library_loads(tmp_path: Path) -> None:
    lib_p = tmp_path / "valid_utf8.tsv"
    row = "500.25\t400.2\t100.0\t2\tPEPTIDEK\tPEPTIDEK\t10.0\tPROT_café\ty\t4\t1\n".encode("utf-8")
    lib_p.write_bytes(_TSV_HEADER + row * 4)
    lib = library.load_tsv_library(lib_p, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)
    assert lib.n_prec == 4
    assert lib.proteins[0] == "PROT_café"


# ---------------------------------------------------------------------------
# 2. Precursor quantification: Python vs C++20 exact parity (<= 1e-12)
# ---------------------------------------------------------------------------

def _assert_py_cpp_parity(F_batch: np.ndarray, tol: float = 1e-12) -> None:
    cpp_out = np.asarray(ext.interference_weighted_precursor_quant_batch(F_batch, 2), dtype=np.float64)
    cpp_1t = np.asarray(ext.interference_weighted_precursor_quant_batch(F_batch, 1), dtype=np.float64)
    assert cpp_out.shape == (F_batch.shape[0], F_batch.shape[1])
    for i in range(F_batch.shape[0]):
        py_out, _ = interference_weighted_precursor_quant(F_batch[i])
        nan_py = ~np.isfinite(py_out)
        nan_cpp = ~np.isfinite(cpp_out[i])
        assert np.array_equal(nan_py, nan_cpp), f"NaN mask mismatch at idx {i}"
        assert np.array_equal(nan_cpp, ~np.isfinite(cpp_1t[i])), f"Thread NaN mismatch at idx {i}"
        ok = ~nan_py
        if ok.any():
            rel = np.abs(py_out[ok] - cpp_out[i, ok]) / np.maximum(np.abs(py_out[ok]), 1e-300)
            assert float(np.max(rel)) <= tol, f"Py/C++ rel diff {float(np.max(rel))} at idx {i}"
            rel_t = np.abs(cpp_1t[i, ok] - cpp_out[i, ok]) / np.maximum(np.abs(cpp_1t[i, ok]), 1e-300)
            assert float(np.max(rel_t)) <= 1e-14, f"Thread diff {float(np.max(rel_t))} at idx {i}"


def test_python_cpp_quant_parity_randomized_and_adversarial() -> None:
    rng = np.random.default_rng(2026)
    for n_runs, n_frags, n_cases in [(1, 6, 16), (2, 6, 120), (4, 6, 160), (6, 10, 60), (4, 1, 20), (3, 15, 25)]:
        F_batch = np.zeros((n_cases, n_runs, n_frags), dtype=np.float64)
        for i in range(n_cases):
            # Mix clean, missing, disconnected, singletons, spikes, and trace slivers
            vals = np.exp2(rng.normal(14.0, 2.5, size=(n_runs, n_frags)))
            drop_p = rng.uniform(0.0, 0.65)
            vals[rng.random((n_runs, n_frags)) < drop_p] = 0.0
            if i % 7 == 0 and n_frags >= 2:
                # Inject 100x interference spike
                vals[0, 0] = max(vals[0, 0], 1e4) * 100.0
            if i % 9 == 0 and n_frags >= 2:
                # Inject trace noise sliver
                vals[n_runs - 1, n_frags - 1] = 1e-3
            if i % 11 == 0:
                # Tied fragment intensities
                vals = np.round(vals / 100.0) * 100.0
            if i % 13 == 0:
                # All-zero row
                vals[0, :] = 0.0
            F_batch[i] = vals
        _assert_py_cpp_parity(F_batch, tol=1e-12)


def test_python_cpp_quant_parity_extreme_scales() -> None:
    base = np.array([
        [1000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
        [   0.0, 500.0, 200.0, 100.0, 50.0, 25.0],
        [ 250.0, 125.0,  50.0,   0.0,  0.0,  0.0],
        [ 250.0, 125.0,  50.0,   0.0,  0.0, 4e4],
    ])
    for scale in (1e-100, 1e-12, 1.0, 1e12, 1e100):
        F_batch = np.stack([base * scale], axis=0)
        _assert_py_cpp_parity(F_batch, tol=1e-12)
        q_base, _ = interference_weighted_precursor_quant(base)
        q_sc, _ = interference_weighted_precursor_quant(base * scale)
        rel = np.abs(q_sc / scale - q_base) / q_base
        assert float(np.max(rel)) <= 1e-12


# ---------------------------------------------------------------------------
# 3. Statistical & physical invariants (MAR, MNAR, interference, singleton, permutations)
# ---------------------------------------------------------------------------

def test_quant_mar_mnar_interference_singleton_and_slivers() -> None:
    # MAR: intense fragment drops out in run 1 -> true log2 FC = 0.0
    F_mar = np.array([
        [1000.0, 1000.0, 200.0, 100.0, 50.0, 25.0],
        [   0.0, 1000.0, 200.0, 100.0, 50.0, 25.0],
    ])
    q_mar, _ = interference_weighted_precursor_quant(F_mar)
    assert abs(math.log2(q_mar[1] / q_mar[0]) - 0.0) < 0.05

    # MNAR: weak fragments drop out in 4x-diluted run -> true log2 FC = -2.0
    F_mnar = np.array([
        [1000.0, 500.0, 200.0, 100.0, 50.0, 20.0],
        [ 250.0, 125.0,  50.0,   0.0,  0.0,  0.0],
    ])
    q_mnar, _ = interference_weighted_precursor_quant(F_mnar)
    assert abs(math.log2(q_mnar[1] / q_mnar[0]) - (-2.0)) < 0.05

    # 100x positive interference spike on frag 0 in run 1 -> true log2(r1/r0) = 0.0
    F_intf = np.array([
        [  1000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
        [100000.0, 500.0, 200.0, 100.0, 50.0, 25.0],
        [   250.0, 125.0,  50.0,  25.0,  0.0,  0.0],
        [   250.0, 125.0,  50.0,  25.0,  0.0,  0.0],
    ])
    q_intf, interf = interference_weighted_precursor_quant(F_intf)
    assert abs(math.log2(q_intf[1] / q_intf[0]) - 0.0) < 0.05
    assert abs(math.log2(q_intf[2] / q_intf[0]) - (-2.0)) < 0.05
    assert interf[1] >= 0.0

    # 40x singleton fragment observed only in run 0 must not inflate scale
    F_sing = np.array([
        [1000.0, 500.0, 200.0, 100.0, 75.0, 75000.0],
        [1000.0, 500.0, 200.0, 100.0, 75.0,     0.0],
        [ 500.0, 250.0, 100.0,  50.0, 37.5,     0.0],
        [ 500.0, 250.0, 100.0,  50.0, 37.5,     0.0],
    ])
    q_sing, _ = interference_weighted_precursor_quant(F_sing)
    assert 0.95 <= q_sing[0] / 1875.0 <= 1.05
    assert abs(math.log2(q_sing[1] / q_sing[0])) < 0.05

    # Trace noise sliver in 2-shared-fragment precursor must not blow up log2 FC
    F_sliv = np.array([
        [249789.0, 93206.0,     0.0, 26308.0, 0.0, 84809.0],
        [117046.0,     0.0, 17714.0,     0.0, 0.0,    33.0],
    ])
    q_sliv, _ = interference_weighted_precursor_quant(F_sliv)
    assert -2.5 <= math.log2(q_sliv[1] / q_sliv[0]) <= -0.5

    # Weak single-fragment bridge with 5 missing fragments must not explode upward
    F_bridge = np.array([
        [     0.0,     0.0,     0.0,      0.0, 127207.0,     0.0],
        [281664.0, 28080.0, 20478.0, 161766.0,    194.0, 61218.0],
    ])
    q_br, _ = interference_weighted_precursor_quant(F_bridge)
    assert math.log2(q_br[0] / q_br[1]) < 0.0


def test_quant_run_and_fragment_permutation_invariance() -> None:
    rng = np.random.default_rng(7)
    F = np.exp2(rng.normal(13.0, 2.2, size=(5, 6)))
    F[rng.random((5, 6)) < 0.25] = 0.0
    F[:, 0] = np.exp2(rng.normal(15.0, 1.0, size=5))
    F[2, 3] *= 50.0

    q0, i0 = interference_weighted_precursor_quant(F)
    for _ in range(10):
        rp = rng.permutation(5)
        fp = rng.permutation(6)
        qp, ip = interference_weighted_precursor_quant(F[np.ix_(rp, fp)])
        inv_rp = np.argsort(rp)
        rel = np.abs(qp[inv_rp] - q0) / np.maximum(q0, 1e-300)
        assert float(np.max(rel)) <= 1e-12
        assert float(np.max(np.abs(ip[inv_rp] - i0))) <= 1e-12


def test_quant_cpp_batch_speed_68k() -> None:
    rng = np.random.default_rng(123)
    F_batch = np.exp2(rng.normal(14.0, 2.0, size=(68_000, 4, 6)))
    F_batch[rng.random(F_batch.shape) < 0.2] = 0.0
    t0 = time.perf_counter()
    out = ext.interference_weighted_precursor_quant_batch(F_batch, 4)
    dt = time.perf_counter() - t0
    assert out.shape == (68_000, 4)
    assert dt < 0.5, f"Batch quant took {dt:.3f}s (>= 0.5s)"
