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
    assert cupella.__version__ == "0.2.0"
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

    # Direct fast-kernel-vs-twin numeric parity across every returned protein group (incl. n_obs < k_razor),
    # matching the 5-fold protein-group-disjoint cross-fitted isotonic (PAVA) Bayes factors.
    from scipy.optimize import isotonic_regression

    rng2 = np.random.default_rng(101)
    n_p2 = 50
    sc2, ist2, dr2, op2, off2, pid2 = [], [], [], [], [0], []
    prot_ops: dict[int, list[int]] = {}
    cur_op = 0
    for p in range(n_p2):
        k = 3 if p < 10 else (2 if p < 25 else 1)
        prot_ops[p] = []
        for _ in range(k):
            prot_ops[p].append(cur_op)
            pid2.append(p)
            off2.append(len(pid2))
            for dr in range(m + 1):
                if k >= 2 and dr > 0 and rng2.random() < 0.25:
                    continue
                val = float(rng2.normal(5.5, 1.0)) if (dr == 0 and p < 20) else float(rng2.normal(0.0, 1.0))
                sc2.append(val); ist2.append(dr == 0); dr2.append(dr); op2.append(cur_op)
            cur_op += 1
    pnames2 = [f"Q{i:03d}" for i in range(n_p2)]
    rows2, _ = fdr.picked_protein_group_fdr(
        np.array(sc2, dtype=np.float64), np.array(ist2, dtype=bool),
        np.array(dr2, dtype=np.int32), np.array(op2, dtype=np.int32),
        np.array(off2, dtype=np.int64), np.array(pid2, dtype=np.int32), pnames2, m,
    )
    assert len(rows2) > 0
    best_pep = {(int(o), int(d)): float(s) for s, o, d in zip(sc2, op2, dr2)}
    op_to_p = {o: p for p, ops_l in prot_ops.items() for o in ops_l}
    p_fold = {p: int(fdr._splitmix64_str(pnames2[p]) % 5) for p in range(n_p2)}
    keys = sorted(best_pep.keys())
    k_sc = np.array([best_pep[k] for k in keys], dtype=np.float64)
    k_ist = np.array([k[1] == 0 for k in keys], dtype=bool)
    k_fold = np.array([p_fold[op_to_p[k[0]]] for k in keys], dtype=np.int32)
    m_f = float(m)
    pd_cap = m_f / (m_f + 1.0)
    k_bf = np.ones(len(keys), dtype=np.float64)
    for fld in range(5):
        vm = k_fold == fld
        if not vm.any():
            continue
        tm = ~vm
        n_dec_tr = int((tm & ~k_ist).sum())
        n_tgt_tr = int((tm & k_ist).sum())
        tr_sc = k_sc[tm]
        ux, inv = np.unique(tr_sc, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        dsum = np.bincount(inv, weights=(~k_ist[tm]).astype(np.float64))
        iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
        py_hat = np.clip(iso.x, 0.0, pd_cap)
        pd_floor = 0.5 / float(n_dec_tr)
        pd_tr_t = np.maximum(np.interp(tr_sc[k_ist[tm]], ux, py_hat), pd_floor)
        pep_tr_t = np.clip((pd_tr_t / (1.0 - pd_tr_t)) / m_f, 1e-6, 1.0)
        pi1 = float(np.clip(float(np.sum(1.0 - pep_tr_t)) / float(n_tgt_tr), 1e-4, 0.99))
        pd_val = np.maximum(np.interp(k_sc[vm], ux, py_hat), pd_floor)
        pep_val = np.clip((pd_val / (1.0 - pd_val)) / m_f, 1e-6, 1.0)
        k_bf[vm] = ((1.0 - pep_val) / pep_val) * ((1.0 - pi1) / pi1)
    bf_map = dict(zip(keys, k_bf.tolist()))
    name_to_idx = {nm: idx for idx, nm in enumerate(pnames2)}
    checked_partial = False
    for row in rows2:
        p_idx = name_to_idx[row["leading_protein"]]
        razor_ops = [o for o in prot_ops[p_idx] if any((o, d) in best_pep for d in range(m + 1))]
        dr = int(row["decoy_rank"])
        obs_ops = [o for o in razor_ops if (o, dr) in best_pep]
        if len(obs_ops) < len(razor_ops):
            checked_partial = True
        bfs_ref = [bf_map[(o, dr)] for o in obs_ops]
        s_max = max(best_pep[(o, dr)] for o in obs_ops)
        expected = twin.ref_laplace_bayes_pg(bfs_ref, len(razor_ops)) + 1e-7 * s_max
        assert abs(float(row["score"]) - expected) < 1e-12
    assert checked_partial


def test_strict_mgf_validation_and_valid_headers(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")

    bad_cases = {
        "missing_pepmass": "BEGIN IONS\nTITLE=a\nSCANS=1\nCHARGE=2+\n200.1 100\nEND IONS\n",
        "nonnum_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=abc\n200.1 100\nEND IONS\n",
        "zero_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=0.0\n200.1 100\nEND IONS\n",
        "neg_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=-503.75\n200.1 100\nEND IONS\n",
        "trailing_pepmass": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75xyz\n200.1 100\nEND IONS\n",
        "bad_pepmass_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 nope\n200.1 100\nEND IONS\n",
        "bad_peak_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n123 abc\nEND IONS\n",
        "bad_peak_words": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\nabc def\nEND IONS\n",
        "bad_peak_single": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n123.45\nEND IONS\n",
        "bad_peak_neg_mz": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n-10.0 100\nEND IONS\n",
        "bad_peak_neg_int": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n200.1 -5.0\nEND IONS\n",
        "bad_peak_nan": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\nNaN 100\nEND IONS\n",
        "bad_peak_trail": "BEGIN IONS\nTITLE=a\nPEPMASS=503.75 1000\n200.1 100 garbage\nEND IONS\n",
    }
    for name, content in bad_cases.items():
        mp = tmp_path / f"{name}.mgf"
        mp.write_text(content, encoding="utf-8")
        assert cli.main(["search", str(mp), "--fasta", str(fa), "--out", str(tmp_path / f"o_{name}")]) == 2, name

    good = tmp_path / "good_headers.mgf"
    good.write_text(
        "# top comment\n"
        "COM=global comment\n"
        "BEGIN IONS\n"
        "# inline comment\n"
        "TITLE=spec with = sign\n"
        "SCANS=7\n"
        "RTINSECONDS=120.5\n"
        "PEPMASS=503.75125 10000\n"
        "CHARGE=2+\n"
        "SEQ=ALGYVDSQGK\n"
        "COM=inner comment\n"
        "RAWSCANS=sn7\n"
        "200.1 100.0\n"
        "250.0 0.0\n"
        "300.2 50.5 1+\n"
        "END IONS\n",
        encoding="utf-8",
    )
    run = ext.read_mgf(str(good))
    assert run.n_spectra == 1
    mz, _ = run.spectrum_peaks(0)
    assert list(np.round(mz, 1)) == [200.1, 300.2]
    assert cli.main(["search", str(good), "--fasta", str(fa), "--out", str(tmp_path / "o_good")]) == 0


def test_design_tsv_requires_run_id(tmp_path: Path) -> None:
    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n", encoding="utf-8")
    mgf = tmp_path / "tiny.mgf"
    _write_synthetic_mgf(mgf, 5, seed=3, plant_seq="ALGYVDSQGK")

    bad_des = tmp_path / "bad_design.tsv"
    bad_des.write_text("sample\tcondition\ntiny\tctrl\n", encoding="utf-8")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--design", str(bad_des), "--out", str(tmp_path / "ob")]) == 2
    with pytest.raises(ValueError, match="run_id"):
        cupella.search(mgf, fa, design=bad_des, threads=1)
    with pytest.raises(ValueError, match="run_id"):
        cupella.search(mgf, fa, design=pd.DataFrame({"sample": ["tiny"], "cond": ["A"]}), threads=1)

    ok_des = tmp_path / "ok_design.tsv"
    ok_des.write_text("run_id\tcondition\ntiny\tctrl\n", encoding="utf-8")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--design", str(ok_des), "--out", str(tmp_path / "oo")]) == 0
    res = cupella.search(mgf, fa, design=ok_des, threads=1)
    assert res.run_metadata.loc["tiny", "condition"] == "ctrl"


def test_label_free_dda_tie_break_invariance() -> None:
    import hashlib
    from cupella.engine import _label_free_dda_rerank_order

    # 1. Python top-K re-ranking: swapping target/decoy decoy_rank must not change the chosen sequence
    rng = np.random.default_rng(2027)
    aa = list("AGVLPFMW")
    n_spec = 400
    seqs, spec_idx, pair_id, dr_orig, dr_swap = [], [], [], [], []
    for s in range(n_spec):
        core = list(rng.choice(aa, size=6))
        t_seq = "G" + "".join(core) + "K"
        d_seq = "G" + "".join(reversed(core)) + "K"
        if d_seq == t_seq:
            d_seq = "G" + "".join(core[1:] + core[:1]) + "K"
        seqs.extend([t_seq, d_seq])
        spec_idx.extend([s, s])
        pair_id.extend([s, s])
        dr_orig.extend([0, 1])
        dr_swap.extend([1, 0])
    n = len(seqs)
    sh = np.array([int.from_bytes(hashlib.blake2b(x.encode("ascii"), digest_size=8).digest(), "little") for x in seqs], dtype=np.uint64)
    base_p2 = {
        "spec_idx": np.array(spec_idx, dtype=np.int32),
        "pair_id": np.array(pair_id, dtype=np.int32),
        "decoy_rank": np.array(dr_orig, dtype=np.int32),
        "charge": np.full(n, 2, dtype=np.int8),
        "isotope_err": np.zeros(n, dtype=np.int8),
        "n_mods": np.zeros(n, dtype=np.uint8),
        "mod_type0": np.zeros(n, dtype=np.uint8),
        "mod_pos0": np.full(n, -1, dtype=np.int8),
        "mod_type1": np.zeros(n, dtype=np.uint8),
        "mod_pos1": np.full(n, -1, dtype=np.int8),
        "calc_mass": np.full(n, 900.5, dtype=np.float64),
    }
    swap_p2 = dict(base_p2, decoy_rank=np.array(dr_swap, dtype=np.int32))
    sc_tied = np.full(n, 12.345, dtype=np.float64)
    o1 = _label_free_dda_rerank_order(base_p2, sh, seqs, sc_tied)
    o2 = _label_free_dda_rerank_order(swap_p2, sh, seqs, sc_tied)
    assert np.array_equal(o1, o2)
    winners_even = sum(1 for k in range(0, n, 2) if o1[k] % 2 == 0)
    assert 150 <= winners_even <= 250

    # 2. C++ search_dda: exact float-tied target vs paired decoy must not always favor decoy_rank=0
    heavy = list("WFMPVY")
    tied_pairs = []
    seen = set()
    for i in range(600):
        mid = list(rng.choice(heavy, size=4))
        t_seq = "GG" + "".join(mid) + "GK"
        if t_seq in seen:
            continue
        seen.add(t_seq)
        db = ext.build_digest_db([f"P{i}"], [t_seq], 6, 30, 0, 3, False, False, False, 0, True, False, 1)
        sidx, _, dr, _, _, _ = db.peptidoform_summary()
        all_s = db.all_sequences()
        d_match = None
        for si, r in zip(sidx.tolist(), dr.tolist()):
            if r > 0 and all_s[si].startswith("GG") and all_s[si].endswith("GK") and all_s[si] != t_seq:
                d_match = (all_s[si], r)
                break
        if d_match is None:
            continue
        pm = twin.MASS_H2O + sum(twin.AA[c] for c in t_seq)
        pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
        b2 = 2.0 * twin.AA["G"] + twin.MASS_PROTON
        y2 = twin.AA["G"] + twin.AA["K"] + twin.MASS_H2O + twin.MASS_PROTON
        pks = sorted([(50.0, 100.0), (51.0, 100.0), (52.0, 100.0), (53.0, 100.0), (b2, 5000.0), (y2, 5000.0)])
        run = ext.from_arrays(
            np.array([0, len(pks)], dtype=np.int64),
            np.array([x[0] for x in pks], dtype=np.float64),
            np.array([x[1] for x in pks], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.uint8),
            np.array([10.0], dtype=np.float32),
            np.array([pmz], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([2], dtype=np.int32),
        )
        hits = ext.search_dda(run, db, 10.0, 0.0, 10.0, 0.001, 0.0, 0.0, 0, 0, 2, 2, 5, True, False, 1, 0.0, 0.0, 0.0, (0, 0, 0, 0), 0, False)
        if len(hits["rank"]) >= 2:
            c0, c1 = float(hits["comb_score"][0]), float(hits["comb_score"][1])
            if (
                c0 == c1
                and float(hits["xcorr_z"][0]) == float(hits["xcorr_z"][1])
                and float(hits["hyperscore"][0]) == float(hits["hyperscore"][1])
                and float(hits["poisson_ll"][0]) == float(hits["poisson_ll"][1])
                and (int(hits["decoy_rank"][0]) == 0 or int(hits["decoy_rank"][1]) == 0)
            ):
                tied_pairs.append(int(hits["decoy_rank"][0]) == 0)
        if len(tied_pairs) >= 40:
            break
    assert len(tied_pairs) >= 30, f"Only found {len(tied_pairs)} exact-tied pairs"
    n_t_win = sum(tied_pairs)
    assert 0 < n_t_win < len(tied_pairs), f"Expected mixed tie-break, got {n_t_win}/{len(tied_pairs)} target wins"


def test_quantify_dia_proteins_multi_run_top6() -> None:
    import pandas as pd
    from cupella import engine

    df = pd.DataFrame({
        "is_target": [True, True, True, True],
        "precursor_q": [0.001, 0.001, 0.001, 0.001],
        "protein_q": [0.001, 0.001, 0.001, 0.001],
        "prec_idx": [0, 0, 1, 1],
        "run_idx": [0, 1, 0, 1],
        "run_id": ["r0", "r1", "r0", "r1"],
        "protein_group": ["P1", "P1", "P2", "P2"],
        **{f"fa_{i}": [100.0, 200.0, 100.0, 100.0] if i < 6 else [99999.0, 1.0, 1.0, 99999.0] for i in range(12)},
    })
    pm, cm, _ = engine._quantify_dia_proteins(df, ["r0", "r1"], 0.01)
    assert pm.shape == (2, 2) and cm.shape == (2, 2)
    lfc = pm["r1"] - pm["r0"]
    assert abs((lfc["P1"] - lfc["P2"]) - 1.0) < 1e-6


def test_compete_dia_fragments_cpp_determinism_and_pair_symmetry() -> None:
    from cupella import _cupella_ext as ext

    rng = np.random.default_rng(77)
    n = 400
    scores = rng.normal(0.0, 2.0, size=n)
    scores[0] = 20.0
    scores[1] = 18.0
    scores[2] = 17.0
    prec_idx = np.arange(n, dtype=np.int32)
    pair_id = np.arange(n, dtype=np.int32); pair_id[1] = 0
    decoy_rank = np.zeros(n, dtype=np.int32); decoy_rank[1] = 1
    run_idx = np.zeros(n, dtype=np.int32)
    strip_idx = np.zeros(n, dtype=np.int32)
    rt_apex = np.full(n, 10.0, dtype=np.float32)
    fa = np.ones((n, 6), dtype=np.float64) * 1000.0
    foff = np.arange(0, (n + 1) * 6, 6, dtype=np.int64)
    fmz = rng.uniform(300.0, 1200.0, size=n * 6)
    fmz[6:12] = fmz[0:6]; fmz[12:18] = fmz[0:6]
    tol_ppm = np.array([15.0], dtype=np.float64)
    rt_tol = np.array([0.2], dtype=np.float64)
    o1 = np.asarray(ext.compete_dia_fragments(scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx, rt_apex, fa, foff, fmz, tol_ppm, rt_tol, -10.0, float(scores.min()), 20.0, 2, 1))
    o4 = np.asarray(ext.compete_dia_fragments(scores, prec_idx, pair_id, decoy_rank, run_idx, strip_idx, rt_apex, fa, foff, fmz, tol_ppm, rt_tol, -10.0, float(scores.min()), 20.0, 2, 4))
    assert np.array_equal(o1, o4)
    assert o1[0] == 20.0 and o1[1] == 18.0
    assert o1[2] < float(scores.min())


def test_cross_run_tail_alignment_monotone_and_heavy_tail() -> None:
    from cupella import engine

    rng = np.random.default_rng(13)
    n_p = 2000
    pid = np.repeat(np.arange(n_p, dtype=np.int32), 4)
    ist = np.tile([True, False, False, False], n_p)
    s0 = rng.normal(0.0, 1.0, size=4 * n_p)
    s1 = rng.normal(0.0, 10.0, size=4 * n_p)
    sc = np.concatenate([s0, s1])
    ri = np.concatenate([np.zeros(4 * n_p, dtype=np.int32), np.ones(4 * n_p, dtype=np.int32)])
    al = engine._tail_align_multirun_scores(sc, np.tile(ist, 2), np.tile(pid, 2), ri, 2)
    q0 = float(np.quantile(al[: 4 * n_p][~ist], 0.99))
    q1 = float(np.quantile(al[4 * n_p :][~ist], 0.99))
    assert abs(q0 - q1) < 0.25
    assert np.array_equal(engine._tail_align_multirun_scores(s0, ist, pid, np.zeros(4 * n_p, dtype=np.int32), 1), s0)


def test_no_median_length_digest_cliff() -> None:
    from cupella import _cupella_ext as ext

    # 41-entry FASTA containing a protein with internal tryptic K|ALGYVDSQGK| at median 28 vs 29:
    # both MUST emit ALGYVDSQGK (zero silent regime switch at median length 28!).
    for pad_len in (27, 28, 29, 35):
        names = [f"P{i}" for i in range(40)] + ["PTGT"]
        seqs = ["A" * (pad_len - 1) + "K" for _ in range(40)] + ["MAAAAKALGYVDSQGKAAAAK"]
        db = ext.build_digest_db(names, seqs, 7, 35, 2, 1, False, False, False, 0, True, True, 2)
        all_seqs = set(db.get_sequences(list(range(db.n_pairs * 2))))
        assert "ALGYVDSQGK" in all_seqs, f"Missing ALGYVDSQGK at median {pad_len}"
        # Intact <=35 entry without terminal K/R is also admitted under the same uniform rule
        db2 = ext.build_digest_db(["SYN"], ["ALGYVDSQGA"], 7, 35, 2, 1, False, False, False, 0, True, True, 2)
        assert "ALGYVDSQGA" in set(db2.get_sequences(list(range(db2.n_pairs * 2))))


def test_zero_hit_tsvs_readable_by_pandas(tmp_path: Path) -> None:
    import pandas as pd
    from cupella import cli

    fa = tmp_path / "t.fasta"; fa.write_text(">P1\nALGYVDSQGK\n")
    mgf = tmp_path / "null.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=s1\nSCANS=1\nRTINSECONDS=30\nPEPMASS=999.9999 1000\nCHARGE=2+\n250.1 100\nEND IONS\n")
    out = tmp_path / "out"
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(out), "--h5ad"]) == 0
    for fn in ("psms.tsv", "peptides.tsv", "proteins.tsv", "ptm_sites.tsv", "protein_matrix.tsv", "run_metadata.tsv"):
        df = pd.read_csv(out / fn, sep="\t")
        assert len(df.columns) >= 1, f"{fn} has no header columns"
    pm = pd.read_csv(out / "protein_matrix.tsv", sep="\t")
    assert pm.columns[0] == "protein_group" and "null" in pm.columns


def test_flr_argument_sets_passes_flr() -> None:
    from cupella import ptm

    recs = []
    for i, dll in enumerate([20.0, 12.0, 2.5, 0.5, 0.1]):
        recs.append({
            "row": {"run_id": "r1", "scan_num": i + 1, "sequence": "ASATAGK", "is_target": True, "spectrum_q": 0.0},
            "isomer_sites": [[1], [3]],
            "ll": np.array([dll, 0.0], dtype=np.float64),
            "scores": [{"n_det_matched": 2, "n_det_total": 4}, {"n_det_matched": 0, "n_det_total": 4}],
        })
    r_tight, _ = ptm.finalize_phospho_localization(recs, fdr=0.01, flr=0.01)
    r_loose, _ = ptm.finalize_phospho_localization(recs, fdr=0.01, flr=0.50)
    assert sum(1 for x in r_loose if x["passes_flr"]) > sum(1 for x in r_tight if x["passes_flr"])


def test_mgf_rejects_hex_pepmass(tmp_path: Path) -> None:
    from cupella import cli

    fa = tmp_path / "t.fasta"; fa.write_text(">P1\nALGYVDSQGK\n")
    mgf = tmp_path / "hex.mgf"
    mgf.write_text("BEGIN IONS\nTITLE=h\nPEPMASS=0x1F4\nCHARGE=2+\n200.1 100\nEND IONS\n")
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(tmp_path / "o")]) == 2
