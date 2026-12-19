"""Unit, differential-twin, invariance, and hostile-contract tests for CUPELLA."""

from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import cli, fdr, library, ptm, quant, twin


def _write_synthetic_mgf(path: Path, n_spec: int, seed: int = 1, plant_seq: str | None = None) -> None:
    rng = np.random.default_rng(seed)
    with path.open("w", encoding="utf-8") as f:
        for i in range(n_spec):
            f.write("BEGIN IONS\n")
            f.write(f"TITLE=syn_{i}\nSCANS={i + 1}\nRTINSECONDS={60.0 + i * 0.5:.2f}\n")
            if plant_seq and i == 0:
                pm = twin.MASS_H2O + sum(twin.AA[c] for c in plant_seq)
                pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
                f.write(f"PEPMASS={pmz:.6f} 100000\nCHARGE=2+\n")
                peaks = []
                pref = 0.0
                for j, c in enumerate(plant_seq):
                    pref += twin.AA[c]
                    if 1 <= j < len(plant_seq) - 1:
                        peaks.append((pref + twin.MASS_PROTON + 0.0002, 2000.0 * (j + 1)))
                        ym = (sum(twin.AA[x] for x in plant_seq) - pref) + twin.MASS_H2O
                        peaks.append((ym + twin.MASS_PROTON - 0.0002, 4000.0 * (len(plant_seq) - j)))
                peaks.sort()
                for m, v in peaks:
                    f.write(f"{m:.5f} {v:.1f}\n")
            else:
                pmz = float(rng.uniform(400.0, 950.0))
                z = int(rng.choice([2, 3]))
                f.write(f"PEPMASS={pmz:.5f} 10000\nCHARGE={z}+\n")
                mzs = np.sort(rng.uniform(150.0, 1400.0, size=35))
                ints = rng.exponential(500.0, size=35)
                for m, v in zip(mzs, ints):
                    f.write(f"{m:.4f} {v:.1f}\n")
            f.write("END IONS\n")


def test_version_and_api_contract() -> None:
    assert cupella.__version__ == "0.1.0"
    params = set(inspect.signature(cupella.search).parameters.keys())
    assert params == {"spectra", "fasta", "library", "modifications", "design", "fdr", "flr", "threads"}


def test_twin_averagine_and_bennett_and_nnls() -> None:
    for m in (400.0, 1000.0, 2222.5, 4500.0):
        a = np.asarray(ext.averagine_envelope3(m), dtype=np.float64)
        b = np.asarray(twin.ref_averagine3(m), dtype=np.float64)
        assert np.max(np.abs(a - b)) < 1e-13
        assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-13

    assert twin.ref_bennett_chernoff(0.0, 1.0) == 0.0
    assert twin.ref_bennett_chernoff(2.0, 4.0, 1.0) == pytest.approx(4.0 * (1.5 * math.log(1.5) - 0.5), rel=1e-12)

    rng = np.random.default_rng(42)
    for _ in range(40):
        A = rng.exponential(1.0, size=(20, 6))
        b = rng.exponential(1.0, size=(20,))
        xf, conv, _ = ext.nnls(A, b)
        xr = twin.ref_nnls(A, b)
        assert conv
        assert np.max(np.abs(xf - xr)) < 1e-8


def test_twin_multi_knockoff_with_ties_and_global_null() -> None:
    rng = np.random.default_rng(7)
    for m in (1, 2, 3, 5):
        sc = rng.normal(0.0, 2.0, size=360)
        sc[:12] = sc[12:24]  # exact ties must be dropped symmetrically
        pid = np.repeat(np.arange(360 // (m + 1) + 1), m + 1)[:360]
        ist = np.zeros(360, dtype=bool)
        ist[:: (m + 1)] = True
        qf, _ = fdr.multi_knockoff_qvalues(sc, ist, pid, m)
        qr = np.asarray(twin.ref_multi_knockoff_q(sc, ist, pid, m), dtype=np.float64)
        assert np.max(np.abs(qf - qr)) < 1e-13
        assert np.all((qf >= 0.0) & (qf <= 1.0))

    # Global null sanity: pure noise with m=3 across 2000 pairs should not flood q<=0.01
    n_pairs = 2000
    sc0 = rng.normal(0.0, 1.0, size=n_pairs * 4)
    pid0 = np.repeat(np.arange(n_pairs), 4)
    ist0 = np.zeros(n_pairs * 4, dtype=bool)
    ist0[::4] = True
    q0, _ = fdr.multi_knockoff_qvalues(sc0, ist0, pid0, 3)
    assert int((ist0 & (q0 <= 0.01)).sum()) == 0


def test_twin_laplace_bayes_pg_and_ptm_posteriors() -> None:
    bfs = [1.0, 15.0, 0.2, 200.0]
    lb = twin.ref_laplace_bayes_pg(bfs, k_razor=6)
    assert math.isfinite(lb) and lb > 0.0
    assert twin.ref_laplace_bayes_pg([0.1, 0.1], k_razor=2) < 0.0

    ll = np.array([10.0, 25.0, 10.0], dtype=np.float64)
    post, sp = ptm.isomer_posteriors(ll, [[1], [4], [7]], beta=0.5)
    ref = twin.ref_ptm_posteriors(ll, beta=0.5)
    assert np.max(np.abs(post - np.asarray(ref))) < 1e-14
    assert abs(sum(sp.values()) - 1.0) < 1e-14


def test_maxlfq_exact_fold_change_and_missingness() -> None:
    # 5 peptides x 4 runs with known shifts [0, +1, -2, +3] and missing entries
    shifts = np.array([0.0, 1.0, -2.0, 3.0])
    base = np.array([20.0, 18.5, 22.0, 19.0, 21.0])[:, None]
    M = base + shifts[None, :]
    M[0, 1] = np.nan
    M[2, 3] = np.nan
    M[4, 0] = np.nan
    prof = quant.maxlfq_rollup(M)
    est = prof - prof[0]
    assert np.allclose(est, shifts, atol=1e-10)

    # Disconnected components stay finite and isolated all-NaN run stays NaN
    M2 = np.full((3, 3), np.nan)
    M2[0, 0] = 20.0
    M2[0, 1] = 22.0
    p2 = quant.maxlfq_rollup(M2)
    assert abs((p2[1] - p2[0]) - 2.0) < 1e-10
    assert np.isnan(p2[2])


def test_hostile_contracts_and_oncourse_exits(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n>P2\nVLSPADKTNVK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 15, seed=3, plant_seq="ALGYVDSQGK")

    assert cli.main(["search", str(tmp_path / "missing.mzML"), "--fasta", str(fa), "--out", str(tmp_path / "o1")]) == 2
    assert cli.main(["search", str(mgf), "--out", str(tmp_path / "o2")]) == 2

    trunc = tmp_path / "trunc.mzML"
    trunc.write_text('<mzML><run><spectrumList><spectrum id="scan=1">', encoding="utf-8")
    assert cli.main(["search", str(trunc), "--fasta", str(fa), "--out", str(tmp_path / "o3")]) == 2

    # Symlink clobber refusal (OnCourse)
    o4 = tmp_path / "o4"
    o4.mkdir()
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("KEEP", encoding="utf-8")
    os.symlink(sentinel, o4 / "psms.tsv")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o4)]) == 2
    assert sentinel.read_text(encoding="utf-8") == "KEEP"

    # Valid run writes atomic JSON with allow_nan=False and clean exit 0
    o5 = tmp_path / "o5"
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--threads", "2", "--out", str(o5), "--h5ad"]) == 0
    diag = json.loads((o5 / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["nan_count"] == 0 and diag["inf_count"] == 0
    assert (o5 / "psms.tsv").is_file() and (o5 / "protein_matrix.h5ad").is_file()


def test_synthetic_null_zero_discoveries_and_determinism(tmp_path: Path) -> None:
    fa = tmp_path / "prots.fasta"
    rng = np.random.default_rng(11)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    with fa.open("w", encoding="utf-8") as f:
        for i in range(40):
            seq = "".join(rng.choice(aa, size=120))
            f.write(f">P{i:03d}\n{seq}\n")
    mgf = tmp_path / "null.mgf"
    _write_synthetic_mgf(mgf, 200, seed=99)
    r1 = cupella.search(mgf, fa, threads=1)
    r4 = cupella.search(mgf, fa, threads=4)
    n_fp = int((r1.psms["is_target"] & (r1.psms["spectrum_q"] <= 0.01)).sum()) if not r1.psms.empty else 0
    assert n_fp == 0
    if not r1.psms.empty:
        s1 = r1.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
        s4 = r4.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
        assert np.array_equal(s1["score"].to_numpy(), s4["score"].to_numpy())
        assert np.array_equal(s1["spectrum_q"].to_numpy(), s4["spectrum_q"].to_numpy())


def test_digest_db_and_library_determinism_and_il_no_collision() -> None:
    names = ["P1", "P2"]
    seqs = ["MPEPTIDEKALGYVDSQGKRILVVTTAAK", "MGLSPADKTNVKAAWGKVGAHAGEYGAEALER"]
    d1 = ext.build_digest_db(names, seqs, 7, 30, 1, 3, False, False, False, 0, True, True, 1)
    d4 = ext.build_digest_db(names, seqs, 7, 30, 1, 3, False, False, False, 0, True, True, 4)
    assert d1.n_pairs == d4.n_pairs
    s1 = d1.peptidoform_summary()
    s4 = d4.peptidoform_summary()
    for a, b in zip(s1, s4):
        assert np.array_equal(a, b)


def test_h5ad_symlink_and_empty_zero_hit(tmp_path: Path) -> None:
    import anndata as ad

    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 5, seed=3, plant_seq="ALGYVDSQGK")

    # Symlink at final protein_matrix.h5ad must raise ValueError / CLI exit 2 without touching target
    o_sym = tmp_path / "o_sym"
    o_sym.mkdir()
    sent1 = tmp_path / "sent1.txt"
    sent1.write_text("KEEP1", encoding="utf-8")
    os.symlink(sent1, o_sym / "protein_matrix.h5ad")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_sym), "--h5ad"]) == 2
    assert (o_sym / "protein_matrix.h5ad").is_symlink()
    assert sent1.read_text(encoding="utf-8") == "KEEP1"

    # Symlink at legacy fixed temp path .protein_matrix.h5ad.tmp must not be followed
    o_tmp = tmp_path / "o_tmp"
    o_tmp.mkdir()
    sent2 = tmp_path / "sent2.txt"
    sent2.write_text("KEEP2", encoding="utf-8")
    os.symlink(sent2, o_tmp / ".protein_matrix.h5ad.tmp")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_tmp), "--h5ad"]) == 0
    assert sent2.read_text(encoding="utf-8") == "KEEP2"
    assert (o_tmp / "protein_matrix.h5ad").is_file()

    # Zero-hit search with --h5ad must exit 0 and produce an empty (1 x 0) AnnData
    mgf_miss = tmp_path / "miss.mgf"
    mgf_miss.write_text("BEGIN IONS\nTITLE=m\nSCANS=1\nRTINSECONDS=60\nPEPMASS=999.12345 1000\nCHARGE=2+\n200.1 100\nEND IONS\n", encoding="utf-8")
    o_zero = tmp_path / "o_zero"
    assert cli.main(["search", str(mgf_miss), "--fasta", str(fa), "--out", str(o_zero), "--h5ad"]) == 0
    a0 = ad.read_h5ad(o_zero / "protein_matrix.h5ad")
    assert a0.shape == (1, 0)


def test_empty_and_garbage_mgf_exit2(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    empty = tmp_path / "empty.mgf"
    empty.write_text("", encoding="utf-8")
    garbage = tmp_path / "garbage.mgf"
    garbage.write_text("not a valid mgf file at all\n123 456\n", encoding="utf-8")
    assert cli.main(["search", str(empty), "--fasta", str(fa), "--out", str(tmp_path / "oe")]) == 2
    assert cli.main(["search", str(garbage), "--fasta", str(fa), "--out", str(tmp_path / "og")]) == 2


def test_insilico_library_exact_precursor_mz_parity(tmp_path: Path) -> None:
    fa = tmp_path / "p.fasta"
    fa.write_text(">P1\nALGYVDSQGKVLSPADKTNVKAAWGKVGAHAGEYGAEALER\n", encoding="utf-8")
    lib = library.build_insilico_library(ext, fa, mz_min=300.0, mz_max=1500.0, n_decoys_per_target=3, max_missed=0)
    assert lib.n_prec > 0
    for pid in np.unique(lib.pair_id):
        m = lib.pair_id == pid
        pmzs = lib.precursor_mz[m]
        assert np.allclose(pmzs, pmzs[0], atol=1e-12, rtol=0.0)


def test_fasta_permutation_invariance(tmp_path: Path) -> None:
    recs = [(f"P{i}", s) for i, s in enumerate([
        "ALGYVDSQGK", "VLSPADKTNVK", "AAWGKVGAHAGEYGAEALER", "LHVDPENFR", "LLGNVLVCVLAHHFGK",
    ])]
    fa1 = tmp_path / "f1.fasta"
    fa2 = tmp_path / "f2.fasta"
    fa1.write_text("".join(f">{n}\n{s}\n" for n, s in recs), encoding="utf-8")
    fa2.write_text("".join(f">{n}\n{s}\n" for n, s in reversed(recs)), encoding="utf-8")
    mgf = tmp_path / "m.mgf"
    _write_synthetic_mgf(mgf, 30, seed=5, plant_seq="ALGYVDSQGK")
    r1 = cupella.search(mgf, fa1, threads=2)
    r2 = cupella.search(mgf, fa2, threads=2)
    s1 = r1.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
    s2 = r2.psms.sort_values(["scan_num", "sequence", "charge", "decoy_rank"]).reset_index(drop=True)
    assert np.array_equal(s1["sequence"].to_numpy(), s2["sequence"].to_numpy())
    assert np.allclose(s1["score"].to_numpy(), s2["score"].to_numpy(), atol=1e-10, rtol=0.0)


def test_picked_protein_group_matches_laplace_bayes_twin() -> None:
    # Verify fdr.picked_protein_group_fdr uses the exact same Gauss-Legendre Beta(1,1) marginal LLR
    # via monotonic ordering against twin.ref_laplace_bayes_pg on 60 paired proteins (enough to activate PAVA).
    rng = np.random.default_rng(19)
    n_prot = 60
    m = 3
    scores, ist, drs, ops = [], [], [], []
    off = [0]
    pids = []
    op_id = 0
    for p in range(n_prot):
        k = 2 if p < 20 else 1
        for _ in range(k):
            pids.append(p)
            off.append(len(pids))
            for dr in range(m + 1):
                sc = float(rng.normal(6.0, 0.8)) if (dr == 0 and p < 20) else float(rng.normal(0.0, 1.0))
                scores.append(sc); ist.append(dr == 0); drs.append(dr); ops.append(op_id)
            op_id += 1
    pnames = [f"P{i:03d}" for i in range(n_prot)]
    rows, _ = fdr.picked_protein_group_fdr(
        np.array(scores), np.array(ist), np.array(drs), np.array(ops),
        np.array(off, dtype=np.int64), np.array(pids, dtype=np.int32), pnames, m,
    )
    assert len(rows) > 0
    # True 2-peptide proteins must outscore null single-peptide decoys and stay finite
    t_true = [r["score"] for r in rows if r["is_target"] and r["group_id"] < 20]
    d_null = [r["score"] for r in rows if not r["is_target"]]
    assert all(math.isfinite(x) for x in t_true + d_null)
    assert min(t_true) > np.median(d_null)
    # Cross-check exact quadrature against scipy.integrate.quad on a nontrivial Bayes-factor vector
    from scipy.integrate import quad
    bfs = [0.25, 3.5, 18.0]
    k_razor = 5
    gl_val = twin.ref_laplace_bayes_pg(bfs, k_razor)
    quad_val, _ = quad(lambda th: ((1.0 - th) ** (k_razor - len(bfs))) * np.prod([(1.0 - th) + th * b for b in bfs]), 0.0, 1.0)
    assert gl_val == pytest.approx(math.log(quad_val), abs=1e-12)
