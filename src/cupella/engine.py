"""Unified zero-tuning proteomics engine (DDA, DIA, PTM localization, MaxLFQ quant)."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from . import _cupella_ext as ext
from .calibration import (
    MassCalibration,
    calibrate_dda_mass,
    detect_acquisition_mode,
    detect_ms2_resolution,
    MonotoneRTModel,
    fit_monotone_rt,
    fit_oof_ridge_rt,
    robust_mad,
)
from .fdr import (
    assign_group_folds,
    collapse_and_fdr,
    group_cv_rescore,
    multi_knockoff_qvalues,
    picked_protein_group_fdr,
)
from .library import SpectralLibrary, build_insilico_library, load_tsv_library, read_fasta
from .ptm import finalize_phospho_localization, score_phospho_psms_raw
from .quant import (
    build_anndata,
    delayed_normalize_runs,
    interference_weighted_precursor_quant,
    maxlfq_rollup,
)

# Fixed dimensionless knockoff multiplicity m=3 (1 target vs 3 paired decoys; see METHOD.md constant audit)
_N_DECOYS_PER_TARGET = 3


@dataclass
class CupellaResult:
    mode: str
    psms: pd.DataFrame
    peptides: pd.DataFrame
    proteins: pd.DataFrame
    ptm_sites: pd.DataFrame
    protein_matrix: pd.DataFrame
    precursor_counts: pd.DataFrame
    run_metadata: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_anndata(self) -> Any:
        if self.proteins.empty or "is_target" not in self.proteins.columns:
            prot_var = pd.DataFrame(index=pd.Index([], name="protein_group"))
        else:
            prot_var = self.proteins[self.proteins["is_target"]].drop_duplicates("protein_group").set_index("protein_group")
        return build_anndata(self.protein_matrix, self.precursor_counts, prot_var, self.run_metadata)

    def write(self, output_dir: str | Path, write_h5ad: bool = False) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in (
            ("psms.tsv", self.psms),
            ("peptides.tsv", self.peptides),
            ("proteins.tsv", self.proteins),
            ("ptm_sites.tsv", self.ptm_sites),
            ("protein_matrix.tsv", self.protein_matrix.reset_index()),
            ("run_metadata.tsv", self.run_metadata.reset_index()),
        ):
            _atomic_write_tsv(out / name, df)
        if write_h5ad:
            _atomic_write_h5ad(out / "protein_matrix.h5ad", self.to_anndata())


def _atomic_write_h5ad(path: Path, adata: Any) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        adata.write_h5ad(tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_tsv(path: Path, df: pd.DataFrame) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            df.to_csv(f, sep="\t", index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_run(path: Path, n_threads: int) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Spectra file not found: {path}")
    low = path.name.lower()
    if low.endswith(".mzml"):
        return ext.read_mzml(str(path), n_threads)
    if low.endswith(".mgf"):
        return ext.read_mgf(str(path))
    raise ValueError(f"Unsupported spectra format (expected .mzML or .mgf): {path.name}")


def _run_content_fingerprint(run: Any, meta: dict[str, Any]) -> tuple[tuple[Any, ...], int]:
    """Compute a deterministic, filename-independent fingerprint of a loaded MS run."""
    n_spec = int(run.n_spectra)
    n_peaks = int(meta["n_peaks"])
    ms_level = np.asarray(meta["ms_level"])
    n_ms1 = int((ms_level == 1).sum())
    ms2_idx = np.flatnonzero(ms_level == 2)
    n_ms2 = int(ms2_idx.size)
    rts = np.asarray(meta["rt_min"], dtype=np.float64)
    pmz = np.asarray(meta["precursor_mz"], dtype=np.float64)
    isol = np.asarray(meta["iso_lower"], dtype=np.float64)
    sum_rt = round(float(np.sum(rts[np.isfinite(rts)])), 6)
    sum_pmz = round(float(np.sum(pmz[np.isfinite(pmz)])), 6)
    sum_isol = round(float(np.sum(isol[np.isfinite(isol)])), 6)
    sample_stats: list[tuple[int, float, float]] = []
    if ms2_idx.size > 0:
        picks = [int(ms2_idx[0])]
        if ms2_idx.size > 2:
            picks.append(int(ms2_idx[ms2_idx.size // 2]))
        if ms2_idx.size > 1:
            picks.append(int(ms2_idx[-1]))
        for si in picks:
            smz, sint = run.spectrum_peaks(si)
            sample_stats.append((
                int(smz.size),
                round(float(np.sum(smz, dtype=np.float64)), 6),
                round(float(np.sum(sint, dtype=np.float64)), 6),
            ))
    elif n_spec > 0:
        smz, sint = run.spectrum_peaks(0)
        sample_stats.append((
            int(smz.size),
            round(float(np.sum(smz, dtype=np.float64)), 6),
            round(float(np.sum(sint, dtype=np.float64)), 6),
        ))
    fp: tuple[Any, ...] = (n_spec, n_peaks, n_ms1, n_ms2, sum_rt, sum_pmz, sum_isol, tuple(sample_stats))
    h64 = int.from_bytes(hashlib.blake2b(repr(fp).encode("utf-8"), digest_size=8).digest(), "little")
    return fp, h64


def _splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit SplitMix64 mixing function (exact wrap-around unsigned arithmetic)."""
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64, copy=False) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _hash_subsample(
    indices: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    run_fp_hashes: np.ndarray,
    cap: int,
    salt: int,
) -> np.ndarray:
    """Deterministic, order-independent SplitMix64-hashed thinning keyed on (pair_id, decoy_rank, run_fp)."""
    n = indices.size
    if n <= cap:
        return indices
    with np.errstate(over="ignore"):
        key = (
            pair_id[indices].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            ^ (decoy_rank[indices].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9))
            ^ run_fp_hashes[run_idx[indices]]
            ^ np.uint64(salt)
        )
    h = _splitmix64_u64(key)
    thr = np.uint64(min((1 << 64) - 1, int((float(cap) / float(n)) * float(1 << 64))))
    sel = indices[h < thr]
    if sel.size < min(128, cap):
        return indices[np.sort(np.argsort(h, kind="mergesort")[:cap])]
    return sel


def _compete_dia_fragments(
    scores: np.ndarray,
    prec_idx: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    rt_apex: np.ndarray,
    frag_areas: np.ndarray,
    library: SpectralLibrary,
    run_ms2_tol_ppm: list[float],
    run_rt_tol_min: list[float],
    run_strip_lo: list[np.ndarray],
    n_threads: int = 1,
) -> np.ndarray:
    """Strictly T/D-blind greedy fragment-level peak competition per (run, isolation strip).

    Visits candidate peaks descending by score (down to median + 1.5 * MAD) inside each
    independent (run, strip) bucket and claims each observed fragment (m/z +/- ms2_tol_ppm,
    RT +/- rt_tol_min) for the highest-scoring peak from a distinct pair_id. A peak with
    observed fragments retaining fewer than 2 unclaimed fragments is demoted below the
    minimum score so chimeric/isobaric shadows do not double-count shared peaks.
    """
    n = scores.size
    if n < 2:
        return scores
    med = float(np.median(scores))
    mad = max(1e-3, 1.4826 * float(np.median(np.abs(scores - med))))
    sc_cut = med + 1.5 * mad if n >= 50 else -np.inf
    if not np.any(scores >= sc_cut):
        return scores
    floor_sc = float(np.min(scores))
    max_sc = float(np.max(scores))
    strip_of = np.full(n, -1, dtype=np.int32)
    pmz_lib = library.precursor_mz
    for ri, s_lo in enumerate(run_strip_lo):
        if s_lo.size == 0:
            continue
        mr = (run_idx == ri) if len(run_strip_lo) > 1 else slice(None)
        p_sub = prec_idx[mr]
        if p_sub.size > 0:
            strip_of[mr] = (np.searchsorted(s_lo, pmz_lib[p_sub], side="right") - 1).astype(np.int32)
    return np.asarray(
        ext.compete_dia_fragments(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(prec_idx, dtype=np.int32),
            np.ascontiguousarray(pair_id, dtype=np.int32),
            np.ascontiguousarray(decoy_rank, dtype=np.int32),
            np.ascontiguousarray(run_idx, dtype=np.int32),
            strip_of,
            np.ascontiguousarray(rt_apex, dtype=np.float32),
            np.ascontiguousarray(frag_areas, dtype=np.float64),
            np.ascontiguousarray(library.frag_offsets, dtype=np.int64),
            np.ascontiguousarray(library.frag_mz, dtype=np.float64),
            np.asarray(run_ms2_tol_ppm, dtype=np.float64),
            np.asarray(run_rt_tol_min, dtype=np.float64),
            float(sc_cut), float(floor_sc), float(max_sc), 2, int(max(1, n_threads)),
        ),
        dtype=np.float64,
    )


def _tail_align_multirun_scores(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_id: np.ndarray,
    run_idx: np.ndarray,
    n_runs: int,
) -> np.ndarray:
    """Align per-run decoy right tails via 3-fold pair_id-cross-fit empirical decoy survival.

    When n_runs <= 1, returns scores unchanged. Across multiple runs, per-run nonlinear scores
    can exhibit different right-tail decoy scales (e.g. a sparser run having heavier extreme
    decoys), allowing one run to dominate global max_r(score_r). Mapping each run to
    -log((1 + #{D_r >= s}) / (1 + N_{D,r})) fitted strictly out-of-fold across K = 3
    pair_id-disjoint folds aligns all runs on a common tail-probability scale while preserving
    finite-sample null-pair exchangeability.
    """
    if n_runs <= 1 or scores.size == 0:
        return scores
    out = np.empty(scores.size, dtype=np.float64)
    folds = (((pair_id.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(3)).astype(np.int32)
    for ri in range(n_runs):
        idx_r = np.flatnonzero(run_idx == ri)
        if idx_r.size == 0:
            continue
        sc_r = scores[idx_r]
        dec_r = ~is_target[idx_r]
        f_r = folds[idx_r]
        if int(dec_r.sum()) < 30:
            out[idx_r] = sc_r
            continue
        mapped = np.empty(idx_r.size, dtype=np.float64)
        for fld in range(3):
            vm = f_r == fld
            if not vm.any():
                continue
            ds = np.sort(sc_r[(~vm) & dec_r])
            if ds.size == 0:
                mapped[vm] = sc_r[vm]
                continue
            ge = ds.size - np.searchsorted(ds, sc_r[vm], side="left")
            nl = -np.log((1.0 + ge.astype(np.float64)) / float(1 + ds.size))
            s_max_d = float(ds[-1])
            mapped[vm] = nl + 1e-4 * np.maximum(0.0, sc_r[vm] - s_max_d)
        out[idx_r] = mapped
    return out

def _label_free_dda_rerank_order(
    p2: dict[str, np.ndarray],
    seq_hashes: np.ndarray,
    hit_seqs: Sequence[str],
    sc_rk: np.ndarray,
) -> np.ndarray:
    """Sort DDA top-K candidates per spectrum descending by sc_rk with a strictly label-free tie-break."""
    with np.errstate(over="ignore"):
        def _sm64(x: np.ndarray) -> np.ndarray:
            z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
            return (z ^ (z >> np.uint64(31))).astype(np.uint64)

        pid_u = np.asarray(p2["pair_id"], dtype=np.int64).astype(np.uint32).astype(np.uint64)
        meta = (
            np.asarray(p2["charge"], dtype=np.int16).astype(np.uint8).astype(np.uint64)
            | (np.asarray(p2["isotope_err"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(8))
            | (np.asarray(p2["n_mods"], dtype=np.uint8).astype(np.uint64) << np.uint64(16))
            | (np.asarray(p2["mod_type0"], dtype=np.uint8).astype(np.uint64) << np.uint64(24))
            | (np.asarray(p2["mod_pos0"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(32))
            | (np.asarray(p2["mod_type1"], dtype=np.uint8).astype(np.uint64) << np.uint64(40))
            | (np.asarray(p2["mod_pos1"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(48))
        )
        tie_h = _sm64(np.asarray(seq_hashes, dtype=np.uint64) ^ _sm64(pid_u) ^ _sm64(meta))
    return np.lexsort((
        p2["pair_id"],
        p2["calc_mass"],
        p2["mod_pos1"],
        p2["mod_type1"],
        p2["mod_pos0"],
        p2["mod_type0"],
        p2["n_mods"],
        p2["isotope_err"],
        p2["charge"],
        np.asarray(hit_seqs, dtype=object),
        tie_h,
        -sc_rk,
        p2["spec_idx"],
    ))


def _parse_modifications(modifications: Sequence[str] | None) -> tuple[bool, bool, bool, bool]:
    """Parse biological modification list into (ox_m, phospho_sty, pala_decoy, static_carbam_c)."""
    if modifications is None:
        return True, False, False, True
    ox_m = False
    phos = False
    pala = False
    carbam = True
    for m in modifications:
        tok = m.strip().lower()
        if tok in ("oxidation@m", "ox@m", "oxidation"):
            ox_m = True
        elif tok in ("phospho@sty", "phospho", "phosphorylation"):
            phos = True
        elif tok in ("phospho@a", "pala", "phospho_ala_decoy"):
            pala = True
        elif tok in ("no_carbamidomethyl", "noc"):
            carbam = False
        elif tok in ("carbamidomethyl@c", "carbamidomethyl"):
            carbam = True
        else:
            raise ValueError(f"Unknown modification specification: {m}")
    return ox_m, phos, pala, carbam


def _search_dda_pipeline(
    paths: list[Path],
    fasta_path: Path,
    ox_m: bool,
    phos: bool,
    pala: bool,
    carbam: bool,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    first_run: Any | None = None,
) -> CupellaResult:
    t0 = time.perf_counter()
    names, seqs = read_fasta(fasta_path)
    # Single uniform digestion rule: tryptic digest (7..35 aa, <=2 missed cleavages) plus intact
    # admission of any FASTA entry <= 35 aa (deduplicated per shard in chemistry.hpp).
    max_var = 2 if (ox_m or phos or pala) else 0
    db = ext.build_digest_db(
        names, seqs, 7, 35, 2, _N_DECOYS_PER_TARGET,
        ox_m, phos, pala, max_var, carbam, True, n_threads,
    )
    off_p, ids_p = db.pep_prot_csr()
    pnames = db.protein_names
    t_db = time.perf_counter() - t0

    dda_runs: list[dict[str, Any]] = []
    ptm_beta = 1.0

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        if r_i == 0 and first_run is not None:
            run = first_run
            first_run = None
        else:
            run = _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, _ = _run_content_fingerprint(run, meta)
        is_hr, p5_sp = detect_ms2_resolution(run, meta)
        # Pass 1: wide exploratory bracket on up to 2500 evenly spaced MS2 spectra (iso [-1, 2] for empirical prior)
        p1 = ext.search_dda(
            run, db, 35.0, 0.0,
            40.0 if is_hr else 0.0,
            0.002 if is_hr else 0.55,
            0.0, 0.0, -1, 2, 2, 4, 1, carbam, phos, n_threads,
            0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 2500, False,
        )
        cal = calibrate_dda_mass(p1, is_hr, p5_sp)
        # Pass 2: calibrated narrow tolerance with full isotope error [-1, 2], top-5 distinct sequences for OOF-RT re-ranking
        p2 = ext.search_dda(
            run, db, cal.pre_tol_ppm, cal.pre_shift_ppm,
            cal.frag_tol_ppm, cal.frag_tol_da,
            cal.frag_shift_ppm, cal.frag_shift_da,
            -1, 2, 2, 4, 5, carbam, phos, n_threads,
            cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da,
            cal.iso_log_prior, 0, True,
        )
        elapsed_r = time.perf_counter() - tr0
        cal_entry = {
            "is_high_res_ms2": cal.is_high_res_ms2,
            "ms2_p5_spacing_da": round(cal.ms2_p5_spacing_da, 5),
            "pre_shift_ppm": round(cal.pre_shift_ppm, 3),
            "pre_sigma_ppm": round(cal.pre_sigma_ppm, 3),
            "pre_tol_ppm": round(cal.pre_tol_ppm, 3),
            "frag_tol_ppm": round(cal.frag_tol_ppm, 3),
            "frag_tol_da": round(cal.frag_tol_da, 5),
            "frag_sigma_da": round(cal.frag_sigma_da, 5),
            "iso_log_prior": [round(float(v), 3) for v in cal.iso_log_prior],
            "n_anchors": int(cal.n_anchors),
            "n_spectra": int(run.n_spectra),
            "n_ms2": int((meta["ms_level"] == 2).sum()),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dda",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(cal.pre_sigma_ppm),
            "ms2_ppm_mad": float(cal.frag_sigma_ppm if cal.is_high_res_ms2 else cal.frag_sigma_da * 1000.0),
            "is_high_res_ms2": bool(cal.is_high_res_ms2),
        }

        n_h = len(p2["spec_idx"])
        if n_h == 0:
            dda_runs.append({
                "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
                "df": None, "meta": meta_entry, "cal": cal_entry, "ptm": [],
            })
            continue
        # Materialize only the unique matched hit sequences (avoid copying millions of unused DB strings)
        s_ids_arr = p2["seq_idx"]
        uniq_sids, sid_inv = np.unique(s_ids_arr, return_inverse=True)
        uniq_seqs = db.get_sequences(uniq_sids.tolist())
        uniq_irts = np.array([ext.analytical_irt(s) for s in uniq_seqs], dtype=np.float64)
        hit_seqs = [uniq_seqs[i] for i in sid_inv.tolist()]
        irts = uniq_irts[sid_inv]
        rts = p2["rt_min"].astype(np.float64)
        comb_all = p2["comb_score"]
        is_t_all = p2["decoy_rank"] == 0
        # Fit strictly out-of-fold ridge RT model on rank-0 target anchors selected strictly inside each training fold!
        rt_folds = assign_group_folds(p2["pair_id"], n_folds=3)
        r0_idx = np.flatnonzero(p2["rank"] == 0)
        bs0 = comb_all[r0_idx] + 0.5 * p2["delta_next"][r0_idx]
        per_fold_anch = []
        rt_anch = np.zeros(n_h, dtype=bool)
        for _f in range(3):
            tr_r0 = r0_idx[rt_folds[r0_idx] != _f]
            am_f = np.zeros(n_h, dtype=bool)
            if tr_r0.size >= 10:
                qf, wf = multi_knockoff_qvalues(
                    comb_all[tr_r0] + 0.5 * p2["delta_next"][tr_r0],
                    is_t_all[tr_r0], p2["pair_id"][tr_r0], _N_DECOYS_PER_TARGET,
                )
                sel = tr_r0[wf & is_t_all[tr_r0] & (qf <= 0.01)]
                am_f[sel] = True
                rt_anch[sel] = True
            per_fold_anch.append(am_f)
        if not rt_anch.any() and r0_idx.size > 0:
            q_init, w_init = multi_knockoff_qvalues(bs0, is_t_all[r0_idx], p2["pair_id"][r0_idx], _N_DECOYS_PER_TARGET)
            rt_anch[r0_idx[w_init & is_t_all[r0_idx] & (q_init <= 0.01)]] = True
        rt_min_v = float(np.min(meta["rt_min"])) if meta["rt_min"].size else 0.0
        rt_max_v = float(np.max(meta["rt_min"])) if meta["rt_min"].size else 1.0
        n_ox_m = ((p2["mod_type0"] == 1).astype(np.int32) + (p2["mod_type1"] == 1).astype(np.int32))
        n_phos_m = ((p2["mod_type0"] >= 2).astype(np.int32) + (p2["mod_type1"] >= 2).astype(np.int32))
        uniq_rt_feat = ext.featurize_peptides_rt(uniq_seqs) if int(rt_anch.sum()) >= 180 else None
        seq_rt_feat = uniq_rt_feat[sid_inv] if uniq_rt_feat is not None else None
        rt_pred, rt_sig, rt_valid = fit_oof_ridge_rt(
            hit_seqs, rts, irts, n_ox_m, n_phos_m, p2["charge"].astype(np.int32),
            rt_folds, rt_anch, rt_min_v, rt_max_v, n_folds=3,
            seq_features=seq_rt_feat, per_fold_anchors=per_fold_anch,
        )
        if rt_valid:
            rt_z_all = np.abs(rts - rt_pred) / max(0.1, rt_sig)
            # Smooth heavy-tailed Student-t (df=4) RT log-likelihood for top-1 selection among top-5 candidates
            ll_rt = -2.0 * np.log1p(0.25 * rt_z_all * rt_z_all)
        else:
            rt_z_all = np.zeros(n_h, dtype=np.float64)
            ll_rt = np.zeros(n_h, dtype=np.float64)
        cal_entry["rt_sigma_min"] = round(float(rt_sig), 4)
        cal_entry["rt_model_valid"] = bool(rt_valid)

        # Select single best candidate per spectrum using comb + ll_rt and recompute delta_next within kept top-5
        sc_rk = comb_all + ll_rt
        sp_all = p2["spec_idx"]
        uniq_sh = np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode("ascii", errors="replace"), digest_size=8).digest(), "little") for s in uniq_seqs),
            dtype=np.uint64,
            count=len(uniq_seqs),
        )
        ord_rk = _label_free_dda_rerank_order(p2, uniq_sh[sid_inv], hit_seqs, sc_rk)
        sp_ord = sp_all[ord_rk]
        is_first = np.concatenate(([True], sp_ord[1:] != sp_ord[:-1]))
        first_pos = np.flatnonzero(is_first)
        pick = ord_rk[first_pos]
        # Compute runner-up RT-adjusted comb (distinct sequence already guaranteed in top-5)
        dn_new = np.empty(pick.size, dtype=np.float64)
        for pi_i, fp in enumerate(first_pos.tolist()):
            i0 = ord_rk[fp]
            if fp + 1 < ord_rk.size and sp_ord[fp + 1] == sp_ord[fp]:
                dn_new[pi_i] = sc_rk[i0] - sc_rk[ord_rk[fp + 1]]
            else:
                dn_new[pi_i] = p2["delta_next"][i0]
        p2 = {k: v[pick] for k, v in p2.items()}
        p2["delta_next"] = dn_new
        hit_seqs = [hit_seqs[i] for i in pick.tolist()]
        rt_z = rt_z_all[pick]
        comb_s = sc_rk[pick]
        base_s = comb_s + 0.5 * dn_new
        is_t = p2["decoy_rank"] == 0
        n_h = len(pick)

        # Build canonical protein strings for each hit (from orig_pep_id CSR)
        prot_strs = []
        for op, dr in zip(p2["orig_pep_id"].tolist(), p2["decoy_rank"].tolist()):
            lo, hi = int(off_p[op]), int(off_p[op + 1])
            ps = ";".join(pnames[x] for x in ids_p[lo:hi].tolist())
            prot_strs.append(ps if dr == 0 else f"DECOY_{dr}|{ps}")

        # Build dimensionless feature matrix for rescoring
        abs_pre_z = np.abs(p2["pre_ppm"]) / max(0.5, cal.pre_sigma_ppm)
        spec_z = np.where(p2["spec_score_std"] > 1e-6, (p2["comb_score"] - p2["spec_score_mean"]) / p2["spec_score_std"], 0.0)
        frac_matched = (p2["n_b"] + p2["n_y"] + p2["n_b2"] + p2["n_y2"]) / np.maximum(1.0, p2["n_theo"])
        df_r = pd.DataFrame({
            "run_idx": np.full(n_h, r_i, dtype=np.int32),
            "run_id": run_id,
            "spec_idx": p2["spec_idx"],
            "scan_num": p2["scan_num"],
            "pair_id": p2["pair_id"],
            "decoy_rank": p2["decoy_rank"],
            "orig_pep_id": p2["orig_pep_id"],
            "is_target": is_t,
            "sequence": hit_seqs,
            "proteins": prot_strs,
            "charge": p2["charge"].astype(np.int32),
            "isotope_err": p2["isotope_err"].astype(np.int32),
            "missed": p2["missed"].astype(np.int32),
            "n_mods": p2["n_mods"].astype(np.int32),
            "mod_pos0": p2["mod_pos0"].astype(np.int32),
            "mod_type0": p2["mod_type0"].astype(np.int32),
            "mod_pos1": p2["mod_pos1"].astype(np.int32),
            "mod_type1": p2["mod_type1"].astype(np.int32),
            "rt_min": p2["rt_min"].astype(np.float64),
            "exp_mz": p2["exp_mz"],
            "calc_mass": p2["calc_mass"],
            "pre_ppm": p2["pre_ppm"],
            "hyperscore": p2["hyperscore"],
            "poisson_ll": p2["poisson_ll"],
            "xcorr": p2["xcorr"],
            "xcorr_z": p2["xcorr_z"],
            "delta_xcorr": p2["delta_xcorr"],
            "nl_xcorr": p2["nl_xcorr"],
            "comb_score": comb_s,
            "delta_next": p2["delta_next"],
            "delta_poisson": p2["delta_poisson"],
            "matched_int_frac": p2["matched_int_frac"],
            "sqrt_cosine": p2["sqrt_cosine"],
            "series_cont": p2["series_cont"],
            "max_run": p2["max_run"],
            "n_b2": p2["n_b2"],
            "n_y2": p2["n_y2"],
            "frac_matched": frac_matched,
            "frag_rms_err": p2["frag_rms_err"],
            "frag_mass_ll": p2["frag_mass_ll"],
            "abs_pre_z": abs_pre_z,
            "ms1_iso_cos": p2["ms1_iso_cos"],
            "ms1_log_int": p2["ms1_log_int"],
            "ms1_apex_dt": p2["ms1_apex_dt"],
            "rt_z": rt_z,
            "spec_z": spec_z,
            "log_cand_cnt": np.log1p(p2["spec_cand_count"]),
            "pep_len": np.array([len(s) for s in hit_seqs], dtype=np.float64),
            "base_score": base_s,
            "score": base_s,
        })
        raw_r: list[dict[str, Any]] = []
        # Keep run reference only when PTM localization is requested (localize per run below)
        if phos:
            # Store compact pending PTM requests for rank-0 phospho-bearing hits
            m_phos = (p2["mod_type0"] >= 2) | (p2["mod_type1"] >= 2)
            idx_p = np.flatnonzero(m_phos)
            reqs = []
            for j in idx_p.tolist():
                k_ph = int(p2["mod_type0"][j] >= 2) + int(p2["mod_type1"][j] >= 2)
                fpos, fmass = [], []
                for mp, mt in ((p2["mod_pos0"][j], p2["mod_type0"][j]), (p2["mod_pos1"][j], p2["mod_type1"][j])):
                    if mt == 1:
                        fpos.append(int(mp)); fmass.append(15.99491461957)
                reqs.append({
                    "run_id": run_id,
                    "spec_idx": int(p2["spec_idx"][j]),
                    "scan_num": int(p2["scan_num"][j]),
                    "sequence": hit_seqs[j],
                    "proteins": prot_strs[j],
                    "is_target": bool(is_t[j]),
                    "pair_id": int(p2["pair_id"][j]),
                    "decoy_rank": int(p2["decoy_rank"][j]),
                    "charge": int(p2["charge"][j]),
                    "k_phospho": k_ph,
                    "fixed_var_pos": fpos,
                    "fixed_var_mass": fmass,
                    "base_score": float(base_s[j]),
                })
            if reqs:
                sq_init = _spectrum_level_mk_qvalues(base_s, is_t, _N_DECOYS_PER_TARGET)
                q_anch = max(1e-6, float(fdr))
                m_reqs = [reqs[k_i] for k_i, j in enumerate(idx_p.tolist()) if bool(is_t[j]) and float(sq_init[j]) <= q_anch]
                if len(m_reqs) < 20:
                    m_reqs = [reqs[k_i] for k_i, j in enumerate(idx_p.tolist()) if bool(is_t[j]) and float(sq_init[j]) <= max(q_anch, 0.05)]
                raw_r = score_phospho_psms_raw(
                    ext, run, reqs, cal.frag_tol_ppm, cal.frag_tol_da,
                    cal.frag_shift_ppm, cal.frag_shift_da,
                    include_pala_decoy=pala, static_carbam_c=carbam,
                    model_psms=m_reqs,
                )
        dda_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
            "df": df_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_r,
        })

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dda_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    all_hits_frames: list[pd.DataFrame] = []
    run_meta_rows: list[dict[str, Any]] = []
    ptm_rows_all: list[dict[str, Any]] = []
    cal_diags: dict[str, Any] = {}
    run_ids: list[str] = []
    for canon_ri, rec_r in enumerate(dda_runs):
        rid = rec_r["run_id"]
        run_ids.append(rid)
        run_meta_rows.append(rec_r["meta"])
        cal_diags[rid] = rec_r["cal"]
        df_r = rec_r["df"]
        if df_r is not None:
            df_r["run_idx"] = np.int32(canon_ri)
            all_hits_frames.append(df_r)
        if rec_r["ptm"]:
            canon_tag = f"{canon_ri:08d}"
            for pr in rec_r["ptm"]:
                pr["row"]["_orig_run_id"] = rid
                pr["row"]["_canon_ri"] = canon_ri
                pr["row"]["run_id"] = canon_tag
            ptm_rows_all.extend(rec_r["ptm"])

    if not all_hits_frames:
        return _empty_result("dda", run_meta_rows, {"calibration": cal_diags, "db_build_s": round(t_db, 3)})

    psms = pd.concat(all_hits_frames, ignore_index=True)
    feat_cols = [
        "hyperscore", "poisson_ll", "xcorr", "xcorr_z", "delta_xcorr", "nl_xcorr",
        "delta_next", "delta_poisson",
        "matched_int_frac", "sqrt_cosine", "series_cont", "max_run",
        "n_b2", "n_y2", "frac_matched",
        "frag_rms_err", "frag_mass_ll", "ms1_iso_cos",
        "spec_z", "log_cand_cnt", "missed", "n_mods",
        "isotope_err", "pep_len",
    ]
    X_feat = psms[feat_cols].to_numpy(dtype=np.float64)
    iso_raw = psms["isotope_err"].to_numpy(dtype=np.float64)
    X_feat[:, feat_cols.index("isotope_err")] = np.abs(iso_raw)
    extra_cols = np.column_stack([
        (iso_raw == 0).astype(np.float64),
        np.log1p(np.maximum(0.0, psms["rt_z"].to_numpy(dtype=np.float64))),
        np.log1p(np.maximum(0.0, psms["abs_pre_z"].to_numpy(dtype=np.float64))),
        (psms["charge"].to_numpy(dtype=np.int32) == 2).astype(np.float64),
        (psms["charge"].to_numpy(dtype=np.int32) == 3).astype(np.float64),
    ])
    X_feat = np.hstack([X_feat, extra_cols])
    # Group ID for CV: pair_id (target & all m paired decoys stay in the same fold as RT!)
    rescored, res_diag = group_cv_rescore(
        X_feat,
        psms["base_score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        psms["pair_id"].to_numpy(dtype=np.int64),
        _N_DECOYS_PER_TARGET,
        n_folds=3,
        n_iters=3,
    )
    psms["score"] = rescored

    # PSM-level Multi-Knockoff+ q-values (competing spectra directly: each spectrum already selected its single best rank-0 candidate!)
    # Wait: at spectrum level, each spectrum has 1 winner (target with prob 1/(m+1), decoy with prob m/(m+1) under null!)
    psms["spectrum_q"] = _spectrum_level_mk_qvalues(
        psms["score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        _N_DECOYS_PER_TARGET,
    )

    # Peptide-level paired Multi-Knockoff+ q-values (collapse to best score per (pair_id, decoy_rank), then compete!)
    pep_entity = psms["pair_id"].to_numpy(dtype=np.int64) * (_N_DECOYS_PER_TARGET + 1) + psms["decoy_rank"].to_numpy(dtype=np.int64)
    pep_q, pep_best_m = collapse_and_fdr(
        psms["score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        psms["pair_id"].to_numpy(dtype=np.int64),
        pep_entity,
        _N_DECOYS_PER_TARGET,
    )
    psms["peptide_q"] = pep_q
    peptides = psms[pep_best_m].sort_values(["peptide_q", "score"], ascending=[True, False]).reset_index(drop=True)

    # Protein-group level picked Multi-Knockoff+ FDR
    prot_rows, pep_to_pg = picked_protein_group_fdr(
        peptides["score"].to_numpy(dtype=np.float64),
        peptides["is_target"].to_numpy(dtype=bool),
        peptides["decoy_rank"].to_numpy(dtype=np.int32),
        peptides["orig_pep_id"].to_numpy(dtype=np.int32),
        off_p, ids_p, pnames, _N_DECOYS_PER_TARGET,
    )
    proteins = pd.DataFrame(prot_rows) if prot_rows else pd.DataFrame(columns=_EMPTY_PROT_COLS)
    pg_q_map = dict(zip(proteins["protein_group"], proteins["protein_q"])) if not proteins.empty else {}
    psms["protein_group"] = [pep_to_pg.get((int(op), int(dr)), pr) for op, dr, pr in zip(psms["orig_pep_id"], psms["decoy_rank"], psms["proteins"])]
    psms["protein_q"] = psms["protein_group"].map(lambda g: pg_q_map.get(g, 1.0))

    # MaxLFQ protein quantification from MS1 precursor log-intensity across runs (using peptide_q <= fdr & protein_q <= fdr)
    conf = psms[(psms["is_target"]) & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["ms1_log_int"] > 0.0)].copy()
    prot_mat, cnt_mat, norm_shifts = _quantify_dda_proteins(conf, run_ids)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    if design is not None:
        dd = design.set_index("run_id") if "run_id" in design.columns else design.copy()
        for col in dd.columns:
            run_obs[col] = dd[col].reindex(run_obs.index)

    # Finalize PTM localization strictly post-FDR using canonical run tags for rename-invariant tie-breaking
    if ptm_rows_all:
        key_q = dict(zip(zip(psms["run_idx"].tolist(), psms["spec_idx"].tolist()), zip(psms["spectrum_q"].tolist(), psms["score"].tolist())))
        for rec in ptm_rows_all:
            sq_v, sc_v = key_q.get((rec["row"]["_canon_ri"], rec["row"]["spec_idx"]), (1.0, 0.0))
            rec["row"]["spectrum_q"] = float(sq_v)
            rec["row"]["score"] = float(sc_v)
        loc_rows, ptm_beta = finalize_phospho_localization(ptm_rows_all, fdr=fdr, flr=flr)
        for lr_row in loc_rows:
            orig_rid = lr_row.pop("_orig_run_id", None)
            lr_row.pop("_canon_ri", None)
            if orig_rid is not None:
                lr_row["run_id"] = orig_rid
        ptm_df = pd.DataFrame(loc_rows)
    else:
        ptm_df = pd.DataFrame(columns=_EMPTY_PTM_COLS)

    nan_cnt = int(np.isnan(psms["score"].to_numpy()).sum() + np.isnan(psms["spectrum_q"].to_numpy()).sum())
    diag = {
        "mode": "dda",
        "tryptic_digest": True,
        "n_decoys_per_target": _N_DECOYS_PER_TARGET,
        "n_target_pairs": int(db.n_pairs),
        "n_peptidoforms": int(db.n_peptidoforms()),
        "db_build_s": round(t_db, 3),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "ptm_beta": float(ptm_beta),
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": nan_cnt,
        "inf_count": int(np.isinf(psms["score"].to_numpy()).sum() + np.isinf(psms["spectrum_q"].to_numpy()).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    return CupellaResult(
        mode="dda", psms=psms, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _spectrum_level_mk_qvalues(scores: np.ndarray, is_target: np.ndarray, m: int) -> np.ndarray:
    """Exact Multi-Knockoff+ q-values when each spectrum already outputs 1 competing rank-0 winner."""
    n = scores.size
    if n == 0:
        return np.array([], dtype=np.float64)
    # Sort descending by score; conservative tie-break puts decoys before targets
    ord_idx = np.lexsort((is_target.astype(np.int8), -scores))
    t_cum = np.cumsum(is_target[ord_idx], dtype=np.float64)
    d_cum = np.cumsum(~is_target[ord_idx], dtype=np.float64)
    fdr = (1.0 + d_cum) / (float(m) * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = q_ord
    return out


def _quantify_dda_proteins(conf: pd.DataFrame, run_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    if conf.empty:
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    conf = conf.copy()
    conf["prec_key"] = conf["sequence"].astype(str) + "_" + conf["charge"].astype(str) + "_" + conf["n_mods"].astype(str)
    conf["raw_i"] = np.expm1(np.clip(conf["ms1_log_int"].to_numpy(dtype=np.float64), 0.0, 40.0))
    # Best MS1 intensity per (protein_group, prec_key, run_id)
    agg = conf.groupby(["protein_group", "prec_key", "run_id"], as_index=False)["raw_i"].max()
    agg["log2_i"] = np.log2(np.maximum(1.0, agg["raw_i"]))
    run_pos = {r: i for i, r in enumerate(run_ids)}
    n_runs = len(run_ids)

    prot_vals = {}
    prot_cnts = {}
    for pg, g in agg.groupby("protein_group", sort=True):
        precs = sorted(g["prec_key"].unique())
        p_pos = {pr: i for i, pr in enumerate(precs)}
        M = np.full((len(precs), n_runs), np.nan, dtype=np.float64)
        for pr, ri, lv in zip(g["prec_key"], g["run_id"], g["log2_i"]):
            M[p_pos[pr], run_pos[ri]] = lv
        prot_vals[pg] = maxlfq_rollup(M)
        prot_cnts[pg] = np.sum(np.isfinite(M), axis=0).astype(np.int32)

    df_mat = pd.DataFrame.from_dict(prot_vals, orient="index", columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame.from_dict(prot_cnts, orient="index", columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


def _fit_smooth_monotone_curve(xa: np.ndarray, ya: np.ndarray, rt_min: float, rt_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Huber-reweighted, Gaussian-kernel-smoothed monotone curve with nonnegative tail extrapolation."""
    ux, inv = np.unique(xa, return_inverse=True)
    if ux.size < 6:
        mv = float(np.median(ya))
        return np.array([float(xa[0]), float(xa[-1])]), np.array([mv, mv])
    cnt = np.bincount(inv).astype(np.float64)
    uy = np.bincount(inv, weights=ya) / np.maximum(1.0, cnt)
    res = isotonic_regression(uy, weights=cnt, increasing=True)
    resid = ya - np.interp(xa, ux, res.x)
    sig0 = max(0.2, 1.4826 * float(np.median(np.abs(resid))))
    w = np.minimum(1.0, 1.5 * sig0 / np.maximum(np.abs(resid), 1e-6))
    uw = np.bincount(inv, weights=w)
    uy2 = np.bincount(inv, weights=ya * w) / np.maximum(1e-12, uw)
    res2 = isotonic_regression(uy2, weights=uw, increasing=True)
    xlo, xhi = float(ux[0]), float(ux[-1])
    xspan = max(1e-6, xhi - xlo)
    n_grid = 256
    gx = np.linspace(xlo, xhi, n_grid)
    gy = np.interp(gx, ux, res2.x)
    bw = max(0.015 * xspan, 0.5 * xspan / np.sqrt(max(16.0, float(xa.size))))
    dx = xspan / (n_grid - 1)
    kr = max(1, min(64, int(np.ceil(3.0 * bw / dx))))
    kd = np.arange(-kr, kr + 1, dtype=np.float64) * dx
    kern = np.exp(-0.5 * (kd / bw) ** 2)
    kern /= kern.sum()
    gy_sm = np.convolve(np.pad(gy, kr, mode="edge"), kern, mode="valid")
    k_edge = max(4, n_grid // 12)
    s_lo = max(0.0, float((gy_sm[k_edge] - gy_sm[0]) / max(1e-6, gx[k_edge] - gx[0])))
    s_hi = max(0.0, float((gy_sm[-1] - gy_sm[-1 - k_edge]) / max(1e-6, gx[-1] - gx[-1 - k_edge])))
    pad_x = 0.5 * xspan
    xk = np.concatenate(([xlo - pad_x], gx, [xhi + pad_x]))
    yk = np.concatenate(([max(rt_min, gy_sm[0] - s_lo * pad_x)], gy_sm, [min(rt_max, gy_sm[-1] + s_hi * pad_x)]))
    yk = np.maximum.accumulate(yk)
    return xk, yk


@dataclass
class _DiaRTModel:
    """Monotone iRT alignment plus optional permutation-invariant Huber-Ridge AA-composition residual."""
    base: MonotoneRTModel
    mu_s: np.ndarray | None = None
    inv_sd_s: np.ndarray | None = None
    beta: np.ndarray | None = None
    bias: float = 0.0
    sigma_rt: float = 10.0
    valid: bool = False

    def predict_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | None = None) -> np.ndarray:
        pred = self.base.predict(pair_irt)
        if self.beta is not None and pair_feats is not None and self.mu_s is not None and self.inv_sd_s is not None:
            z = np.clip((pair_feats - self.mu_s) * self.inv_sd_s, -8.0, 8.0)
            pred = pred + z @ self.beta + self.bias
        return np.clip(pred, self.base.rt_min, self.base.rt_max)

    def window_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | None = None, n_sigma: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        if not self.valid:
            return (
                np.full(pair_irt.shape, self.base.rt_min, dtype=np.float32),
                np.full(pair_irt.shape, self.base.rt_max, dtype=np.float32),
            )
        pred = self.predict_pairs(pair_irt, pair_feats)
        half = max(0.75, n_sigma * self.sigma_rt)
        lo = np.clip(pred - half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        hi = np.clip(pred + half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        return lo, hi


def _fit_huber_ridge(Zt: np.ndarray, r: np.ndarray, lam: float, sig: float) -> tuple[np.ndarray, float]:
    n, d = Zt.shape
    w = np.minimum(1.0, 1.5 * sig / np.maximum(np.abs(r), 1e-6))
    eye = lam * np.eye(d, dtype=np.float64)
    beta = np.zeros(d, dtype=np.float64)
    bias = 0.0
    for _ in range(3):
        ws = max(1e-12, float(w.sum()))
        bias = float(np.dot(w, r - Zt @ beta) / ws)
        rc = r - bias
        A = (Zt.T * w) @ Zt + eye
        beta = np.linalg.solve(A, Zt.T @ (w * rc))
        res = rc - Zt @ beta
        w = np.minimum(1.0, 1.5 * sig / np.maximum(np.abs(res), 1e-6))
    return beta, bias


def _fit_dia_rt_model(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    seq_feats: np.ndarray | None = None,
) -> _DiaRTModel:
    """Fit smooth monotone RT + inner-CV permutation-invariant Huber-Ridge residual (OOF MAD scale)."""
    irt = np.asarray(irt, dtype=np.float64)
    rt_obs = np.asarray(rt_obs, dtype=np.float64)
    ok = np.isfinite(irt) & np.isfinite(rt_obs)
    if int(ok.sum()) < 20 or float(np.std(irt[ok])) < 1e-6:
        bm = MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)
        return _DiaRTModel(bm, sigma_rt=bm.sigma_rt, valid=False)

    x = irt[ok]
    y = rt_obs[ok]
    S = seq_feats[ok] if seq_feats is not None else None
    ord_i = np.argsort(x, kind="mergesort")
    x, y = x[ord_i], y[ord_i]
    if S is not None:
        S = S[ord_i]

    xk, yk = _fit_smooth_monotone_curve(x, y, rt_min, rt_max)
    # 5-fold rank-stratified OOF residuals for base monotone curve
    n = x.size
    if n >= 40:
        oof_base = np.empty(n, dtype=np.float64)
        fid = np.arange(n) % 5
        for k in range(5):
            vm = fid == k
            fx, fy = _fit_smooth_monotone_curve(x[~vm], y[~vm], rt_min, rt_max)
            oof_base[vm] = np.interp(x[vm], fx, fy)
        sig_base = max(0.1, 1.4826 * float(np.median(np.abs(y - oof_base))))
    else:
        oof_base = np.interp(x, xk, yk)
        sig_base = max(0.1, 1.4826 * float(np.median(np.abs(y - oof_base))))

    span = max(1e-6, rt_max - rt_min)
    valid_base = bool(sig_base < 0.45 * span)
    bm = MonotoneRTModel(xk, yk, sig_base, rt_min, rt_max, valid_base)
    if not valid_base or S is None or n < 120:
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=valid_base)

    # Select Huber-Ridge penalty strictly via 3-fold OOF MAD; keep Ridge ONLY if it genuinely beats base!
    mu_s = np.mean(S, axis=0)
    sd_s = np.std(S, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_sd_s = np.where(sd_s > 1e-6, 1.0 / sd_s, 0.0)
    Z_all = np.clip((S - mu_s) * inv_sd_s, -8.0, 8.0)
    r_oof = y - oof_base
    fid3 = np.arange(n) % 3
    best_lam: float | None = None
    best_sig = sig_base
    for lam in (10.0, 40.0, 150.0, 600.0, 2500.0):
        pred_r = np.empty(n, dtype=np.float64)
        for k in range(3):
            vm = fid3 == k
            bk, b0 = _fit_huber_ridge(Z_all[~vm], r_oof[~vm], lam, sig_base)
            pred_r[vm] = Z_all[vm] @ bk + b0
        sig_c = max(0.1, 1.4826 * float(np.median(np.abs(r_oof - pred_r))))
        if sig_c < best_sig * 0.99:
            best_sig = sig_c
            best_lam = lam

    if best_lam is None:
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=True)
    beta, bias = _fit_huber_ridge(Z_all, r_oof, best_lam, sig_base)
    return _DiaRTModel(bm, mu_s=mu_s, inv_sd_s=inv_sd_s, beta=beta, bias=bias, sigma_rt=best_sig, valid=True)


def _best_peak_indices(
    indices: np.ndarray,
    scores: np.ndarray,
    peak_rank: np.ndarray,
    entity_key: np.ndarray,
    contiguous: bool = False,
) -> np.ndarray:
    """Deterministically select single best peak per entity_key (tie-break: smallest peak_rank)."""
    n = indices.size
    if n <= 1:
        return indices
    ek = entity_key[indices]
    sc = scores[indices]
    pr = peak_rank[indices]
    if contiguous:
        chg = np.flatnonzero(ek[1:] != ek[:-1]) + 1
        starts = np.empty(chg.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = chg
        ends = np.empty_like(starts)
        ends[:-1] = chg
        ends[-1] = n
        best_pos = starts.copy()
        best_sc = sc[starts]
        best_pr = pr[starts]
        max_len = int((ends - starts).max())
        for off in range(1, max_len):
            cand = starts + off
            alive = cand < ends
            if not alive.any():
                break
            ca = cand[alive]
            sa = sc[ca]
            pa = pr[ca]
            better = (sa > best_sc[alive]) | ((sa == best_sc[alive]) & (pa < best_pr[alive]))
            if better.any():
                idx_a = np.flatnonzero(alive)[better]
                best_pos[idx_a] = ca[better]
                best_sc[idx_a] = sa[better]
                best_pr[idx_a] = pa[better]
        return indices[best_pos]
    ord_i = np.lexsort((pr, -sc, ek))
    ek_s = ek[ord_i]
    first = np.concatenate(([True], ek_s[1:] != ek_s[:-1]))
    return indices[ord_i[first]]


def _delta_rank_peak_contiguous(
    scores: np.ndarray,
    entity_key: np.ndarray,
) -> np.ndarray:
    """Compute score gap vs best rival peak of the same precursor in O(N) for contiguous entities."""
    n = scores.size
    if n == 0:
        return np.empty(0, dtype=np.float32)
    chg = np.flatnonzero(entity_key[1:] != entity_key[:-1]) + 1
    starts = np.empty(chg.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = chg
    ends = np.empty_like(starts)
    ends[:-1] = chg
    ends[-1] = n
    top1 = scores[starts].copy()
    top2 = np.full_like(top1, -1e30)
    idx1 = starts.copy()
    max_len = int((ends - starts).max())
    for off in range(1, max_len):
        cand = starts + off
        alive = cand < ends
        if not alive.any():
            break
        ia = np.flatnonzero(alive)
        ca = cand[ia]
        sa = scores[ca]
        gt1 = sa > top1[ia]
        if gt1.any():
            ig = ia[gt1]
            top2[ig] = top1[ig]
            top1[ig] = sa[gt1]
            idx1[ig] = ca[gt1]
        gt2 = (~gt1) & (sa > top2[ia])
        if gt2.any():
            top2[ia[gt2]] = sa[gt2]
    has2 = (ends - starts) >= 2
    gap1 = np.where(has2, top1 - top2, 5.0)
    lens = ends - starts
    top1_exp = np.repeat(top1, lens)
    out = (scores - top1_exp).astype(np.float32)
    out[idx1] = gap1.astype(np.float32)
    return out


_DIA_STAG_COLS = frozenset((
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
))

_DIA_ABS_PPM_COLS = frozenset((
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm",
    "abs_ms1_z", "all_w_abs_ppm", "sec_w_abs_ppm", "xby_ppm_rms",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac",
))


def _fast_pass1_oof_anchors(
    h1: dict[str, Any],
    feat_names: list[str],
    is_t1: np.ndarray,
    pid1: np.ndarray,
    pidx1: np.ndarray,
    m: int,
    n_threads: int,
    rt_z1: np.ndarray | None = None,
    shift_invariant: bool = False,
) -> np.ndarray:
    """Strictly out-of-fold Multi-Knockoff+ Pass-1 anchor selection with fast 2-fold IRLS bootstrap."""
    n = pidx1.size
    if n < 60:
        return np.zeros(n, dtype=bool)
    sc0 = h1["rank_score"].astype(np.float64)
    if rt_z1 is not None:
        sc0 = sc0 - 1.5 * np.minimum(rt_z1, 12.0)
    q0, bm0 = collapse_and_fdr(sc0, is_t1, pid1, pidx1, m)
    anch = bm0 & is_t1 & (q0 <= 0.01)
    if int(anch.sum()) < 40:
        anch = bm0 & is_t1 & (q0 <= 0.05)

    X_f32 = h1["X_base"]
    d_b = X_f32.shape[1]
    if rt_z1 is not None:
        X_dyn = np.column_stack([
            np.minimum(rt_z1, 12.0).astype(np.float32),
            np.log1p(rt_z1).astype(np.float32),
        ])
    else:
        X_dyn = np.empty((n, 0), dtype=np.float32)
    d_d = X_dyn.shape[1]
    mask_cols = np.array([c in _DIA_ABS_PPM_COLS for c in feat_names], dtype=bool) if shift_invariant else None

    folds = (((pid1.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) & np.uint64(1)).astype(np.int32)
    oof = np.zeros(n, dtype=np.float64)
    pr1 = h1["peak_rank"]
    all_ok = True
    for f in (0, 1):
        tr_idx = np.flatnonzero(folds != f).astype(np.int32)
        va_idx = np.flatnonzero(folds == f).astype(np.int32)
        if tr_idx.size < 40 or va_idx.size == 0:
            all_ok = False
            break
        tr_best = _best_peak_indices(tr_idx, sc0, pr1, pidx1, contiguous=True)
        qtr, wtr = multi_knockoff_qvalues(sc0[tr_best], is_t1[tr_best], pid1[tr_best], m)
        pos = tr_best[wtr & is_t1[tr_best] & (qtr <= 0.01)]
        if pos.size < 30:
            pos = tr_best[wtr & is_t1[tr_best] & (qtr <= 0.05)]
        
        neg = tr_best[~is_t1[tr_best]]
        if pos.size < 15 or neg.size < 50:
            all_ok = False
            break
        neg_fit = neg[:: max(1, neg.size // 120000)]
        nw = float(neg.size) / float(neg_fit.size)
        fit_idx = np.concatenate((pos, neg_fit)).astype(np.int32)
        y_fit = np.empty(fit_idx.size, dtype=np.float32)
        y_fit[: pos.size] = 1.0
        y_fit[pos.size :] = 0.0
        st = tr_best[:: max(1, tr_best.size // 60000)]
        mu_b = np.mean(X_f32[st], axis=0, dtype=np.float64)
        sd_b = np.std(X_f32[st], axis=0, dtype=np.float64)
        if d_d > 0:
            mu_d = np.mean(X_dyn[st], axis=0, dtype=np.float64)
            sd_d = np.std(X_dyn[st], axis=0, dtype=np.float64)
            mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
            sd = np.concatenate((sd_b, sd_d))
        else:
            mu = np.ascontiguousarray(mu_b, dtype=np.float64)
            sd = sd_b
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
        if mask_cols is not None:
            inv_sd[:d_b][mask_cols] = 0.0
        th0 = np.zeros(d_b + d_d + 1, dtype=np.float64)
        th, _, _ = ext.fit_l2_logistic_irls_indexed(X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, 50.0, th0, 14, n_threads, nw)
        rv = ext.score_linear_indexed(X_f32, X_dyn, va_idx, mu, inv_sd, th, n_threads)
        rd = ext.score_linear_indexed(X_f32, X_dyn, neg_fit[:: max(1, neg_fit.size // 40000)], mu, inv_sd, th, n_threads)
        dm = float(np.median(rd))
        dd = max(1e-3, 1.4826 * float(np.median(np.abs(rd - dm))))
        oof[va_idx] = (rv - dm) / dd

    if not all_ok:
        return anch
    qo, bmo = collapse_and_fdr(oof, is_t1, pid1, pidx1, m)
    anch_o = bmo & is_t1 & (qo <= 0.01)
    if int(anch_o.sum()) < 30:
        anch_o = bmo & is_t1 & (qo <= 0.05)
    return anch_o if int(anch_o.sum()) > int(anch.sum()) else anch


def _dia_group_cv_rescore_and_pick(
    X_base: np.ndarray,
    delta_rank_peak: np.ndarray,
    feat_names: list[str],
    is_staggered: np.ndarray,
    base_score: np.ndarray,
    is_target: np.ndarray,
    pair_id: np.ndarray,
    entity_key: np.ndarray,
    peak_rank: np.ndarray,
    run_idx: np.ndarray,
    rt_apex: np.ndarray,
    fwhm_scans: np.ndarray,
    pair_irt: np.ndarray,
    pair_rt_feats: np.ndarray,
    rt_bounds: list[tuple[float, float]],
    init_rt_mods: list[_DiaRTModel],
    init_fwhm_med: list[float],
    n_decoys_per_target: int,
    n_threads: int,
    n_folds: int = 3,
    n_iters: int = 3,
    cv_group_id: np.ndarray | None = None,
    rt_key: np.ndarray | None = None,
    decoy_rank: np.ndarray | None = None,
    run_fp_hashes: np.ndarray | None = None,
    contiguous_entities: bool = False,
    max_fit_neg: int = 400000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Leak-free iterative group-CV deterministic C++ Newton-IRLS rescoring with peak re-picking & OOF RT refit."""
    n_rows, d_base = X_base.shape
    d_dyn = 5
    diag: dict[str, Any] = {
        "n_rows_peaks": int(n_rows),
        "n_features_raw": int(d_base + d_dyn),
        "n_features_active": 0,
        "used_rescoring": False,
        "converged": True,
        "selected_lambdas": [],
        "n_iters": int(n_iters),
        "fold_pos_counts": [],
        "oof_rt_sigma_min": [],
    }
    all_idx = np.arange(n_rows, dtype=np.int32)
    rt_idx_src = pair_id if rt_key is None else rt_key

    def _fallback() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        b_idx = _best_peak_indices(all_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
        rt_z = np.zeros(b_idx.size, dtype=np.float64)
        for ri, rm in enumerate(init_rt_mods):
            if rm.valid:
                m_r = (run_idx[b_idx] == ri) if len(init_rt_mods) > 1 else slice(None)
                pp = rt_idx_src[b_idx[m_r]]
                if pp.size > 0:
                    rt_z[m_r] = np.abs(rt_apex[b_idx[m_r]] - rm.predict_pairs(pair_irt[pp], pair_rt_feats[pp])) / max(0.1, rm.sigma_rt)
        return b_idx, base_score[b_idx].astype(np.float64), rt_z, diag

    if n_rows < 50 or d_base == 0:
        return _fallback()

    X_f32 = X_base if (X_base.dtype == np.float32 and X_base.flags.c_contiguous) else np.ascontiguousarray(X_base, dtype=np.float32)
    X_dyn = np.empty((n_rows, d_dyn), dtype=np.float32)
    X_dyn[:, 4] = delta_rank_peak.astype(np.float32, copy=False)
    stag_col_idx = np.array([i for i, c in enumerate(feat_names) if c in _DIA_STAG_COLS], dtype=np.int32)
    ns_rows_all = np.flatnonzero(~is_staggered).astype(np.int32)
    has_stag_global = bool(is_staggered.any())
    has_nonstag_global = ns_rows_all.size > 0
    ns_orig = X_f32[ns_rows_all[:, None], stag_col_idx[None, :]].copy() if (stag_col_idx.size > 0 and has_stag_global and has_nonstag_global) else None

    gid_src = pair_id if cv_group_id is None else cv_group_id
    h = (gid_src.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    folds = (h % np.uint64(n_folds)).astype(np.int32)
    lam_grid = (500.0, 100.0, 20.0, 5.0, 1.0)
    n_runs = len(rt_bounds)
    dr_src = (~is_target).astype(np.int32) if decoy_rank is None else decoy_rank
    fp_src = np.arange(max(1, n_runs), dtype=np.uint64) if run_fp_hashes is None else run_fp_hashes
    # Pre-list unique active RT keys to avoid predicting on unobserved library precursors
    obs_pairs, obs_pinv = np.unique(rt_idx_src, return_inverse=True)
    obs_p_irt = pair_irt[obs_pairs]
    obs_p_feats = pair_rt_feats[obs_pairs]

    def _fill_dyn(rt_mods: list[_DiaRTModel], fwhm_meds: list[float]) -> np.ndarray:
        rt_z = np.zeros(n_rows, dtype=np.float64)
        for ri in range(n_runs):
            m_r = (run_idx == ri) if n_runs > 1 else slice(None)
            rm = rt_mods[ri]
            if rm.valid:
                pred_obs = rm.predict_pairs(obs_p_irt, obs_p_feats)
                if n_runs == 1:
                    rt_z = np.abs(rt_apex - pred_obs[obs_pinv]) / max(0.1, rm.sigma_rt)
                else:
                    rt_z[m_r] = np.abs(rt_apex[m_r] - pred_obs[obs_pinv[m_r]]) / max(0.1, rm.sigma_rt)
            mf = max(1.0, fwhm_meds[ri])
            lr = np.log(np.maximum(0.5, fwhm_scans[m_r]) / mf)
            X_dyn[m_r, 0] = np.minimum(rt_z[m_r], 12.0).astype(np.float32)
            X_dyn[m_r, 1] = np.log1p(rt_z[m_r]).astype(np.float32)
            X_dyn[m_r, 2] = np.abs(lr).astype(np.float32)
            X_dyn[m_r, 3] = lr.astype(np.float32)
        return rt_z

    chosen_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    rtz_parts: list[np.ndarray] = []
    all_conv = True

    try:
        for f in range(n_folds):
            val_idx = np.flatnonzero(folds == f).astype(np.int32)
            tr_idx = np.flatnonzero(folds != f).astype(np.int32)
            if val_idx.size == 0:
                continue
            tr_best = _best_peak_indices(tr_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
            if int(is_target[tr_best].sum()) < 25 or int((~is_target[tr_best]).sum()) < 25:
                return _fallback()
            q_tr, win_tr = multi_knockoff_qvalues(
                base_score[tr_best], is_target[tr_best], pair_id[tr_best], n_decoys_per_target
            )
            pos_idx = tr_best[win_tr & is_target[tr_best] & (q_tr <= 0.01)]
            if pos_idx.size < 30:
                pos_idx = tr_best[win_tr & is_target[tr_best] & (q_tr <= 0.05)]
            if pos_idx.size < 30:
                return _fallback()

            if ns_orig is not None:
                tr_st = tr_best[is_staggered[tr_best]]
                if tr_st.size > 0:
                    st_sub = tr_st[:: max(1, tr_st.size // 80000)]
                    stag_med = np.median(X_f32[st_sub[:, None], stag_col_idx[None, :]], axis=0).astype(np.float32)
                    X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = stag_med
                else:
                    X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig

            cur_rt_mods = list(init_rt_mods)
            cur_fwhm_meds = list(init_fwhm_med)
            theta_final: np.ndarray | None = None
            mu_final = inv_sd_final = np.array([])
            rt_z_final = np.zeros(n_rows, dtype=np.float64)
            d_med_final, d_mad_final = 0.0, 1.0
            best_lam_final = 10.0
            warm_th = np.zeros(d_base + d_dyn + 1, dtype=np.float64)
            tmp_scores = np.zeros(n_rows, dtype=np.float64)

            for it in range(n_iters):
                if it > 0 or pos_idx.size >= 40:
                    new_mods, new_fw = [], []
                    pr_pos = run_idx[pos_idx] if n_runs > 1 else None
                    for ri in range(n_runs):
                        rr = pos_idx[pr_pos == ri] if pr_pos is not None else pos_idx
                        if rr.size >= 30:
                            pp = rt_idx_src[rr]
                            rm = _fit_dia_rt_model(pair_irt[pp], rt_apex[rr], rt_bounds[ri][0], rt_bounds[ri][1], pair_rt_feats[pp])
                            new_mods.append(rm if rm.valid else cur_rt_mods[ri])
                            new_fw.append(max(1.0, float(np.median(fwhm_scans[rr]))))
                        else:
                            new_mods.append(cur_rt_mods[ri])
                            new_fw.append(cur_fwhm_meds[ri])
                    cur_rt_mods = new_mods
                    cur_fwhm_meds = new_fw

                rt_z_cur = _fill_dyn(cur_rt_mods, cur_fwhm_meds)
                neg_idx = tr_best[~is_target[tr_best]]
                if max_fit_neg > 0 and neg_idx.size > max_fit_neg:
                    neg_fit = neg_idx[:: max(1, neg_idx.size // max_fit_neg)]
                    neg_w = float(neg_idx.size) / float(neg_fit.size)
                else:
                    neg_fit = neg_idx
                    neg_w = 1.0
                fit_idx = np.concatenate((pos_idx, neg_fit)).astype(np.int32)
                y_fit = np.empty(fit_idx.size, dtype=np.float32)
                y_fit[: pos_idx.size] = 1.0
                y_fit[pos_idx.size :] = 0.0

                # Compute standardization mean/std on order-invariant SplitMix64-hashed training subsample (max 120k rows)
                st_sub = _hash_subsample(tr_best, pair_id, dr_src, run_idx, fp_src, 120000, 0x1111111111111111)
                mu_b = np.mean(X_f32[st_sub], axis=0, dtype=np.float64)
                sd_b = np.std(X_f32[st_sub], axis=0, dtype=np.float64)
                mu_d = np.mean(X_dyn[st_sub], axis=0, dtype=np.float64)
                sd_d = np.std(X_dyn[st_sub], axis=0, dtype=np.float64)
                mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
                sd = np.concatenate((sd_b, sd_d))
                with np.errstate(divide='ignore', invalid='ignore'):
                    inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
                n_act = int((inv_sd > 0.0).sum())
                if n_act == 0:
                    break
                diag["n_features_active"] = n_act

                # Inner 2-fold group-CV lambda selection once on iter 0 (order-invariant 60k decoy cap)
                if it == 0:
                    neg_cv = _hash_subsample(neg_idx, pair_id, dr_src, run_idx, fp_src, 60000, 0x2222222222222222)
                    cv_nw = float(neg_idx.size) / float(max(1, neg_cv.size))
                    cv_idx = np.concatenate((pos_idx, neg_cv)).astype(np.int32)
                    cv_y = np.empty(cv_idx.size, dtype=np.float32)
                    cv_y[: pos_idx.size] = 1.0
                    cv_y[pos_idx.size :] = 0.0
                    g_cv = pair_id[cv_idx].astype(np.uint64)
                    ih = ((g_cv * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
                    best_lam = 20.0
                    best_ll = np.inf
                    w_in = [np.zeros(d_base + d_dyn + 1, dtype=np.float64), np.zeros(d_base + d_dyn + 1, dtype=np.float64)]
                    for lam in lam_grid:
                        ll_sum = 0.0
                        for infold in (0, 1):
                            im_v = ih == infold
                            im_t = ~im_v
                            if int(cv_y[im_t].sum()) < 5 or int((1.0 - cv_y[im_t]).sum()) < 5:
                                continue
                            if int(cv_y[im_v].sum()) < 2 or int((1.0 - cv_y[im_v]).sum()) < 2:
                                continue
                            th_i, _, _ = ext.fit_l2_logistic_irls_indexed(
                                X_f32, X_dyn, cv_idx[im_t], cv_y[im_t], mu, inv_sd, lam, w_in[infold], 15, n_threads, cv_nw
                            )
                            w_in[infold] = th_i
                            zv = ext.score_linear_indexed(X_f32, X_dyn, cv_idx[im_v], mu, inv_sd, th_i, n_threads)
                            yv = cv_y[im_v]
                            ll_sum += 0.5 * (
                                float(np.mean(np.logaddexp(0.0, -zv[yv > 0.5])))
                                + float(np.mean(np.logaddexp(0.0, zv[yv <= 0.5])))
                            )
                        if ll_sum < best_ll:
                            best_ll = ll_sum
                            best_lam = lam
                    best_lam_final = best_lam

                theta, conv, _ = ext.fit_l2_logistic_irls_indexed(
                    X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, best_lam_final, warm_th, 18, n_threads, neg_w
                )
                all_conv = all_conv and bool(conv)
                warm_th = theta
                theta_final = theta
                mu_final = mu
                inv_sd_final = inv_sd
                rt_z_final = rt_z_cur

                if it + 1 < n_iters:
                    sc_tr = ext.score_linear_indexed(X_f32, X_dyn, tr_idx, mu, inv_sd, theta, n_threads)
                    tmp_scores[tr_idx] = sc_tr
                    tr_best_new = _best_peak_indices(tr_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
                    q_new, win_new = multi_knockoff_qvalues(
                        tmp_scores[tr_best_new], is_target[tr_best_new], pair_id[tr_best_new], n_decoys_per_target
                    )
                    pos_new = tr_best_new[win_new & is_target[tr_best_new] & (q_new <= 0.01)]
                    if pos_new.size < 30:
                        pos_new = tr_best_new[win_new & is_target[tr_best_new] & (q_new <= 0.05)]
                    if pos_new.size >= 30:
                        tr_best = tr_best_new
                        pos_idx = pos_new
                    else:
                        break
                else:
                    neg_stat = neg_idx[:: max(1, neg_idx.size // 400000)]
                    rd = ext.score_linear_indexed(X_f32, X_dyn, neg_stat, mu, inv_sd, theta, n_threads)
                    d_med_final = float(np.median(rd))
                    d_mad_final = max(1e-3, 1.4826 * float(np.median(np.abs(rd - d_med_final))))

            if theta_final is None:
                return _fallback()

            diag["selected_lambdas"].append(float(best_lam_final))
            diag["fold_pos_counts"].append(int(pos_idx.size))
            diag["oof_rt_sigma_min"].append([round(float(rm.sigma_rt), 4) for rm in cur_rt_mods])

            # Deterministic nonlinear second-stage rescorer (strictly inside outer I/L-grouped fold,
            # scores all held-out peaks for nonlinear peak re-picking). Uses optional scikit-learn
            # HistGradientBoostingClassifier (fixed-binning, 1t == Nt bit-identical) with a clean
            # zero-dependency fallback to our deterministic 64-block C++20 ResMLP ensemble.
            use_nl = (pos_idx.size >= 200 and neg_idx.size >= 500)
            sc_val = None
            if use_nl:
                _hgb_cls = None
                try:
                    from sklearn.ensemble import HistGradientBoostingClassifier as _hgb_cls  # type: ignore
                except ImportError:
                    _hgb_cls = None

                neg_nl = neg_idx[:: max(1, neg_idx.size // 400000)]
                neg_stat_m = neg_idx[:: max(1, neg_idx.size // 200000)]
                nl_all = np.concatenate((pos_idx, neg_nl)).astype(np.int32)
                nl_y = np.empty(nl_all.size, dtype=np.float32)
                nl_y[: pos_idx.size] = 1.0
                nl_y[pos_idx.size :] = 0.0

                if _hgb_cls is not None:
                    # Fit strictly on outer training fold (zero outer leakage; early_stopping=False keeps
                    # deterministic fixed-binning parity across thread counts).
                    X_nl_tr = np.empty((nl_all.size, d_base + d_dyn), dtype=np.float32)
                    X_nl_tr[:, :d_base] = X_f32[nl_all]
                    X_nl_tr[:, d_base:] = X_dyn[nl_all]
                    clf = _hgb_cls(
                        max_iter=200,
                        max_depth=5,
                        learning_rate=0.05,
                        min_samples_leaf=40,
                        l2_regularization=10.0,
                        early_stopping=False,
                        random_state=42 + f,
                    )
                    from contextlib import nullcontext
                    try:
                        from threadpoolctl import threadpool_limits as _tp_lim  # type: ignore
                        _ctx = _tp_lim(limits=n_threads)
                    except ImportError:
                        _ctx = nullcontext()
                    with _ctx:
                        clf.fit(X_nl_tr, nl_y)
                        rv_m = np.empty(val_idx.size, dtype=np.float64)
                        for cs in range(0, val_idx.size, 262144):
                            sl = val_idx[cs : cs + 262144]
                            xb_c = np.empty((sl.size, d_base + d_dyn), dtype=np.float32)
                            xb_c[:, :d_base] = X_f32[sl]
                            xb_c[:, d_base:] = X_dyn[sl]
                            rv_m[cs : cs + 262144] = clf.decision_function(xb_c)
                        xd_s = np.empty((neg_stat_m.size, d_base + d_dyn), dtype=np.float32)
                        xd_s[:, :d_base] = X_f32[neg_stat_m]
                        xd_s[:, d_base:] = X_dyn[neg_stat_m]
                        rd_m = clf.decision_function(xd_s)
                    del X_nl_tr
                    dm_m = float(np.median(rd_m))
                    dd_m = max(1e-3, 1.4826 * float(np.median(np.abs(rd_m - dm_m))))
                    sc_hgb = (rv_m - dm_m) / dd_m
                    raw_lin = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                    sc_lin = (raw_lin - d_med_final) / d_mad_final
                    # Blend HGB (nonlinear interactions) with IRLS (smooth tail extrapolation)
                    sc_val = 0.8 * sc_hgb + 0.2 * sc_lin
                    diag["nonlinear_backend"] = "hgb+irls"
                else:
                    mlp_h = 48
                    neg_mlp = neg_idx[:: max(1, neg_idx.size // 240000)]
                    mlp_nw = float(neg_idx.size) / float(neg_mlp.size)
                    mlp_all = np.concatenate((pos_idx, neg_mlp)).astype(np.int32)
                    mlp_y = np.empty(mlp_all.size, dtype=np.float32)
                    mlp_y[: pos_idx.size] = 1.0
                    mlp_y[pos_idx.size :] = 0.0
                    mg = gid_src[mlp_all].astype(np.uint64)
                    ih_m = (((mg * np.uint64(0x94D049BB133111EB)) >> np.uint64(32)) % np.uint64(5)).astype(np.int32)
                    ens_acc = np.zeros(val_idx.size, dtype=np.float64)
                    n_ens = 0
                    for s_i, seed_v in enumerate((101, 202, 303)):
                        iv = ih_m == (s_i % 5)
                        it_m = ~iv
                        if int(mlp_y[iv].sum()) < 20 or int((1.0 - mlp_y[iv]).sum()) < 50:
                            continue
                        th_in, _, _ = ext.fit_l2_logistic_irls_indexed(
                            X_f32, X_dyn, mlp_all[it_m], mlp_y[it_m], mu_final, inv_sd_final,
                            best_lam_final, theta_final, 8, n_threads, mlp_nw,
                        )
                        pm, bvl, best_vl, bep = ext.fit_resmlp_indexed(
                            X_f32, X_dyn, mlp_all[it_m], mlp_y[it_m], mlp_all[iv], mlp_y[iv],
                            mu_final, inv_sd_final, th_in,
                            mlp_h, mlp_nw, 0.008, 0.015, 40, 5, int(seed_v + 17 * f), n_threads,
                        )
                        if bep > 0 and best_vl < bvl:
                            rv_m = ext.score_resmlp_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, pm, mlp_h, n_threads)
                            rd_m = ext.score_resmlp_indexed(X_f32, X_dyn, neg_stat_m, mu_final, inv_sd_final, pm, mlp_h, n_threads)
                        else:
                            rv_m = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, th_in, n_threads)
                            rd_m = ext.score_linear_indexed(X_f32, X_dyn, neg_stat_m, mu_final, inv_sd_final, th_in, n_threads)
                        dm_m = float(np.median(rd_m))
                        dd_m = max(1e-3, 1.4826 * float(np.median(np.abs(rd_m - dm_m))))
                        ens_acc += (rv_m - dm_m) / dd_m
                        n_ens += 1
                    if n_ens > 0:
                        sc_val = ens_acc / float(n_ens)
                        diag["nonlinear_backend"] = "resmlp"
            if sc_val is None:
                raw_val = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                sc_val = (raw_val - d_med_final) / d_mad_final
            tmp_scores[val_idx] = sc_val
            vb_idx = _best_peak_indices(val_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
            v_pos = np.searchsorted(val_idx, vb_idx)
            chosen_parts.append(vb_idx)
            score_parts.append(sc_val[v_pos])
            rtz_parts.append(rt_z_final[vb_idx])
    finally:
        if ns_orig is not None:
            X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig

    chosen = np.concatenate(chosen_parts)
    out_sc = np.concatenate(score_parts)
    out_rtz = np.concatenate(rtz_parts)
    ord_c = np.argsort(chosen, kind="mergesort")
    diag["used_rescoring"] = True
    diag["converged"] = bool(all_conv)
    return chosen[ord_c], out_sc[ord_c], out_rtz[ord_c], diag


def _is_standard_carbam_modseq(ms: str) -> bool:
    if "[" not in ms and "(" not in ms:
        s = ms.replace("_", "")
        return s.isalpha() and s.isascii()
    s = ms.replace("_", "").replace("[Carbamidomethyl]", "").replace("(Carbamidomethyl)", "").replace("(UniMod:4)", "").replace("[+57.021464]", "")
    return s.isalpha() and s.isascii()


def _search_dia_pipeline(
    paths: list[Path],
    fasta_path: Path | None,
    library: SpectralLibrary,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    first_run: Any | None = None,
) -> CupellaResult:
    t0 = time.perf_counter()
    m = library.n_decoys_per_target
    dia_runs: list[dict[str, Any]] = []
    feat_names: list[str] = list(ext.dia_packed_feature_names())

    # Precompute target precursor m/z, library index, permutation-invariant RT features,
    # canonical I/L-peptide CV group hash & xby mask by pair_id (shared identically across runs!)
    n_pairs_u = int(library.pair_id.max()) + 1 if library.n_prec > 0 else 0
    t_pmz_arr = np.zeros(n_pairs_u, dtype=np.float64)
    t_lib_idx = np.full(n_pairs_u, -1, dtype=np.int32)
    pair_irt = np.zeros(n_pairs_u, dtype=np.float64)
    pair_charge = np.zeros(n_pairs_u, dtype=np.int32)
    pair_seqs = [""] * n_pairs_u
    pair_use_xby = np.zeros(n_pairs_u, dtype=np.uint8)
    pair_cv_gid = np.zeros(n_pairs_u, dtype=np.uint64)
    if library.n_prec > 0:
        t_pos = np.flatnonzero(library.decoy_rank == 0)
        t_pids = library.pair_id[t_pos]
        t_pmz_arr[t_pids] = library.precursor_mz[t_pos]
        t_lib_idx[t_pids] = t_pos.astype(np.int32)
        pair_irt[t_pids] = library.irt[t_pos]
        pair_charge[t_pids] = library.charge[t_pos]
        pseq_lib = library.pep_seq
        mseq_lib = library.mod_seq
        pair_il = [""] * n_pairs_u
        for pid_v, ti in zip(t_pids.tolist(), t_pos.tolist()):
            sq = pseq_lib[ti]
            pair_seqs[pid_v] = sq
            pair_il[pid_v] = sq.replace("I", "L")
            if _is_standard_carbam_modseq(mseq_lib[ti]):
                pair_use_xby[pid_v] = 1
        uniq_il = sorted(set(pair_il))
        il_map = {s: i for i, s in enumerate(uniq_il)}
        pair_cv_gid = np.fromiter((il_map[s] for s in pair_il), dtype=np.uint64, count=n_pairs_u)
    pair_rt_feats = ext.compute_pair_rt_features(pair_seqs, pair_charge, pair_irt) if n_pairs_u > 0 else np.zeros((0, 26), dtype=np.float64)
    has_distinct_decoy_irt = bool(library.n_prec > 0 and np.any(library.irt != pair_irt[library.pair_id]))
    prec_rt_feats = ext.compute_pair_rt_features(library.pep_seq, library.charge, library.irt) if has_distinct_decoy_irt else None
    use_xby_all = pair_use_xby[library.pair_id] if library.n_prec > 0 else np.empty(0, dtype=np.uint8)
    if library.n_prec > 0:
        seq_buf_all = "".join(library.pep_seq).encode("ascii", errors="replace")
        seq_lens = np.fromiter((len(s) for s in library.pep_seq), dtype=np.int32, count=library.n_prec)
        seq_off_all = np.empty(library.n_prec + 1, dtype=np.int32)
        seq_off_all[0] = 0
        np.cumsum(seq_lens, out=seq_off_all[1:])
    else:
        seq_buf_all = b""
        seq_off_all = np.zeros(1, dtype=np.int32)
    empty_bytes = b""
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f32 = np.empty(0, dtype=np.float32)

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        if r_i == 0 and first_run is not None:
            run = first_run
            first_run = None
        else:
            run = _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, run_fp_h = _run_content_fingerprint(run, meta)
        ms_level = np.asarray(meta["ms_level"])
        rts = np.asarray(meta["rt_min"], dtype=np.float32)
        ms1_scans = np.flatnonzero(ms_level == 1).astype(np.int32)
        if ms1_scans.size > 1:
            ms1_rts_v = rts[ms1_scans]
            needs_sort = bool(
                np.any(ms1_rts_v[1:] < ms1_rts_v[:-1])
                or np.any(np.isnan(ms1_rts_v[:-1]) & ~np.isnan(ms1_rts_v[1:]))
            )
            if needs_sort:
                ms1_scans = ms1_scans[np.argsort(ms1_rts_v, kind="mergesort")]
        ms2_scans = np.flatnonzero(ms_level == 2).astype(np.int32)
        rt_min_v = float(rts.min()) if rts.size else 0.0
        rt_max_v = float(rts.max()) if rts.size else 1.0
        offs_a = np.asarray(meta["offsets"])
        med_ms2_peaks = float(np.median(offs_a[ms2_scans + 1] - offs_a[ms2_scans])) if ms2_scans.size else 100.0
        # Dimensionless Student-t(df=4) signal vs Poisson-density background tolerance multiplier:
        # tau* = 2 * sigma * sqrt((rho_ref / rho)^0.4); sparse spectra tolerate wider tails,
        # while hyper-dense wide-window spectra stay tighter to reject chimeric interferences.
        ms2_rho_mult = float(np.clip(2.0 * np.sqrt((2.5e5 / max(50.0, med_ms2_peaks)) ** 0.4), 4.5, 9.0))

        # Group MS2 scans into deterministic isolation windows (0.1 Da key)
        lo_a = np.asarray(meta["iso_lower"])[ms2_scans]
        hi_a = np.asarray(meta["iso_upper"])[ms2_scans]
        win_keys = np.round(lo_a * 10.0).astype(np.int64) * 100000 + np.round(hi_a * 10.0).astype(np.int64)
        uniq_keys = np.unique(win_keys)
        raw_windows: list[tuple[float, float, np.ndarray]] = []
        for wk in uniq_keys:
            idx = ms2_scans[win_keys == wk]
            if idx.size < 3:
                continue
            idx = idx[np.argsort(rts[idx], kind="mergesort")]
            w_lo = float(np.median(meta["iso_lower"][idx]))
            w_hi = float(np.median(meta["iso_upper"][idx]))
            if w_hi <= w_lo:
                continue
            raw_windows.append((w_lo, w_hi, idx.astype(np.int32)))
        raw_windows.sort(key=lambda w: (w[0], w[1]))

        # Build disjoint m/z strips: only treat an overlap as staggered when it covers >= 25%
        # of the narrower enclosing window; narrow guard overlaps (e.g. 1 Da on 30 Da windows)
        # are split at their midpoint so precursors stay in the single window farthest from the edge.
        edges = sorted({round(v, 3) for w_lo, w_hi, _ in raw_windows for v in (w_lo, w_hi)})
        raw_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi in zip(edges[:-1], edges[1:]):
            if s_hi - s_lo < 0.05:
                continue
            mid = 0.5 * (s_lo + s_hi)
            enc_ids = [wi for wi, (w_lo, w_hi, _) in enumerate(raw_windows) if w_lo <= mid < w_hi]
            if not enc_ids:
                continue
            if len(enc_ids) == 2:
                min_w = min(raw_windows[enc_ids[0]][1] - raw_windows[enc_ids[0]][0],
                            raw_windows[enc_ids[1]][1] - raw_windows[enc_ids[1]][0])
                if (s_hi - s_lo) < 0.25 * min_w:
                    raw_pieces.append((s_lo, mid, (enc_ids[0],)))
                    raw_pieces.append((mid, s_hi, (enc_ids[1],)))
                    continue
            raw_pieces.append((s_lo, s_hi, tuple(enc_ids)))
        # Coalesce adjacent pieces belonging to the exact same single enclosing window
        merged_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi, eids in raw_pieces:
            if merged_pieces and len(eids) == 1 and merged_pieces[-1][2] == eids and abs(merged_pieces[-1][1] - s_lo) < 1e-4:
                merged_pieces[-1] = (merged_pieces[-1][0], s_hi, eids)
            else:
                merged_pieces.append((s_lo, s_hi, eids))
        strips: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for s_lo, s_hi, eids in merged_pieces:
            if len(eids) == 1:
                merged = raw_windows[eids[0]][2]
                par = np.zeros(merged.size, dtype=np.int8)
            else:
                enc = [raw_windows[wi][2] for wi in eids]
                merged = np.concatenate(enc)
                par = np.concatenate([np.full(e.size, ei & 1, dtype=np.int8) for ei, e in enumerate(enc)])
                ord_m = np.lexsort((merged, rts[merged]))
                merged = merged[ord_m]
                par = par[ord_m]
                if merged.size > 1:
                    keep_u = np.concatenate(([True], merged[1:] != merged[:-1]))
                    merged = merged[keep_u]
                    par = par[keep_u]
            if merged.size >= 3:
                strips.append((s_lo, s_hi, merged.astype(np.int32), par))

        # Assign each precursor to its OWN exact precursor_mz strip; retain a pair_id iff all (1+m) fit.
        own_mz_all = library.precursor_mz
        win_precs: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in strips]
        s_lo_arr = np.array([s[0] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        s_hi_arr = np.array([s[1] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        if strips and own_mz_all.size > 0 and n_pairs_u > 0:
            sidx_p = np.searchsorted(s_lo_arr, own_mz_all, side="right") - 1
            valid_mask = (sidx_p >= 0) & (own_mz_all < s_hi_arr[np.maximum(0, sidx_p)])
            pair_cnt = np.bincount(library.pair_id[valid_mask], minlength=n_pairs_u)
            valid_mask = valid_mask & (pair_cnt[library.pair_id] == (m + 1))
            valid_p = np.flatnonzero(valid_mask).astype(np.int32)
            if valid_p.size > 0:
                sv = sidx_p[valid_p]
                ord_v = np.lexsort((valid_p, sv))
                sv_s = sv[ord_v]
                vp_s = valid_p[ord_v]
                u_w, st_w, cnt_w = np.unique(sv_s, return_index=True, return_counts=True)
                for wi, st, cnt in zip(u_w.tolist(), st_w.tolist(), cnt_w.tolist()):
                    win_precs[wi] = vp_s[st : st + cnt]

        ms1_idx = ext.build_ms1_index(run, ms1_scans)

        def _run_pass(
            ms2_tol_p: float, ms2_shift_p: float, ms1_tol_p: float, ms1_shift_p: float,
            sigma_sc_p: float, rt_lo_all: np.ndarray, rt_hi_all: np.ndarray, top_p: int,
            raw_pick_mix: float = 0.25, do_xby: bool = True, run_nnls: bool = False,
            pred_rt_all: np.ndarray | None = None, rt_sigma_p: float = 0.0,
            min_frag_hits: int = 3, ms1_sig_p: float = 5.0, ms2_sig_p: float = 2.0,
        ) -> dict[str, np.ndarray]:
            chunks: dict[str, list[np.ndarray]] = {}
            empty_u8 = np.empty(0, dtype=np.uint8)
            sb_use = seq_buf_all if do_xby else empty_bytes
            so_use = seq_off_all if do_xby else empty_i32
            for wi, (_, _, w_scans, w_par) in enumerate(strips):
                p_arr = win_precs[wi]
                if p_arr.size == 0:
                    continue
                act = rt_lo_all[p_arr] <= rt_hi_all[p_arr]
                if not act.all():
                    p_arr = p_arr[act]
                    if p_arr.size == 0:
                        continue
                lens = library.frag_offsets[p_arr + 1] - library.frag_offsets[p_arr]
                tot_f = int(lens.sum())
                if tot_f == 0:
                    continue
                fo_arr = np.empty(p_arr.size + 1, dtype=np.int64)
                fo_arr[0] = 0
                np.cumsum(lens, out=fo_arr[1:])
                row_starts = np.repeat(library.frag_offsets[p_arr], lens)
                within = np.arange(tot_f, dtype=np.int64) - np.repeat(fo_arr[:-1], lens)
                g_idx = row_starts + within
                ux_w = use_xby_all[p_arr] if do_xby else empty_u8
                prt_w = pred_rt_all[p_arr] if pred_rt_all is not None else empty_f32
                h = ext.score_dia_window_indexed(
                    run, w_scans, w_par, ms1_idx, p_arr,
                    library.precursor_mz[p_arr], library.charge[p_arr],
                    rt_lo_all[p_arr], rt_hi_all[p_arr],
                    fo_arr, library.frag_mz[g_idx], library.frag_int[g_idx],
                    ms2_tol_p, ms2_shift_p, ms1_tol_p, ms1_shift_p, sigma_sc_p, top_p, n_threads,
                    raw_pick_mix, library.pair_id[p_arr], sb_use, so_use, ux_w, run_nnls,
                    prt_w, rt_sigma_p, min_frag_hits, ms1_sig_p, True, ms2_sig_p,
                )
                if h["prec_idx"].size > 0:
                    for k, v in h.items():
                        chunks.setdefault(k, []).append(v)
            if not chunks:
                return {}
            return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}

        # Progressive multi-round Pass-1 calibration (30k -> 70k -> 110k pair-symmetric subsets,
        # fast 2-fold OOF IRLS anchor selection, shift-invariant Round 0, iterative tolerance tightening)
        n_pairs_lib = max(1, n_pairs_u)
        ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol = 0.0, 2.5, 0.0, 20.0
        ms1_shift, ms1_sig, ms1_tol = 0.0, 5.0, 15.0
        sigma_sc = 1.8
        rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), rt_min_v, rt_max_v)
        n_anch = 0
        cal_rounds_info: list[int] = []

        def _update_cal(h_c: dict[str, np.ndarray], anch_c: np.ndarray, sig_used: float, prev_ms2_shift: float, prev_ms1_shift: float, tol_used: float) -> None:
            nonlocal ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol, ms1_shift, ms1_sig, ms1_tol, sigma_sc, rt_mod
            fp = h_c["frag_med_ppm"][anch_c].astype(np.float64)
            fp = fp[np.isfinite(fp)]
            if fp.size >= 15:
                d_shift = float(np.median(fp))
                ms2_shift = float(np.clip(prev_ms2_shift + d_shift, -50.0, 50.0))
                fm_ind = h_c["frag_mad_ppm"][anch_c].astype(np.float64)
                fm_ind = fm_ind[np.isfinite(fm_ind) & (fm_ind > 0.0)]
                sig_ind = float(np.median(fm_ind)) if fm_ind.size >= 15 else robust_mad(fp - d_shift, floor=2.0)
                # Anchor dispersion against the wide (untruncated) extraction to avoid truncation bias
                if tol_used >= 20.0 and fp.size >= 40:
                    ms2_sig_wide = max(ms2_sig_wide, sig_ind)
                ms2_sig = max(1.8, sig_ind, ms2_sig_wide)
                ms2_tol = float(np.clip(ms2_rho_mult * ms2_sig, 8.5, 35.0))
            mp = h_c["ms1_ppm"][anch_c].astype(np.float64)
            mp = mp[np.isfinite(mp) & (h_c["ms1_area"][anch_c] > 0.0)]
            if mp.size >= 15:
                d_m1 = float(np.median(mp))
                ms1_shift = float(np.clip(prev_ms1_shift + d_m1, -50.0, 50.0))
                ms1_sig = robust_mad(mp - d_m1, floor=0.8)
                ms1_tol = float(np.clip(5.0 * ms1_sig, 5.0, 25.0))
            fw = h_c["fwhm_scans"][anch_c].astype(np.float64)
            fw = fw[np.isfinite(fw) & (fw > 0.0)]
            if fw.size >= 15:
                # Deconvolve sqrt-intensity matched-filter broadening (sig_sq = sqrt(2) * sig_lin)
                sig_sm_sq = float(np.median(fw)) / 2.35482
                sig_true_sq = float(np.sqrt(max(1.0, sig_sm_sq * sig_sm_sq - 1.6 * sig_used * sig_used)))
                sigma_sc = float(np.clip(sig_true_sq / 1.4142135623730951, 1.0, 12.0))
            apids = library.pair_id[h_c["prec_idx"][anch_c]]
            rt_new = _fit_dia_rt_model(pair_irt[apids], h_c["rt_apex"][anch_c].astype(np.float64), rt_min_v, rt_max_v, pair_rt_feats[apids])
            if rt_new.valid:
                rt_mod = rt_new

        cal_schedule = (
            (30000, 30.0, 25.0, 1.5, 0.0, True),
            (70000, 14.0, 15.0, 1.5, 7.0, False),
            (110000, 16.0, 10.0, 1.8, 5.5, False),
        )
        for c_rd, (n_cal_tgt, def_ms2, def_ms1, def_sig, n_sig_rt, sh_inv) in enumerate(cal_schedule):
            if c_rd == 2 and (n_anch < 40 or not rt_mod.valid or n_anch >= 1000):
                break
            if n_pairs_u == 0:
                break
            cal_stride = max(1, n_pairs_lib // n_cal_tgt)
            cal_mask = (library.pair_id % cal_stride) == 0
            use_rt_win = (n_sig_rt > 0.0 and rt_mod.valid)
            if use_rt_win:
                if has_distinct_decoy_irt:
                    rlo_all_c, rhi_all_c = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=n_sig_rt)
                    rlo_c = np.where(cal_mask, rlo_all_c, rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, rhi_all_c, rt_min_v - 1.0).astype(np.float32)
                else:
                    p_rlo_c, p_rhi_c = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=n_sig_rt)
                    rlo_c = np.where(cal_mask, p_rlo_c[library.pair_id], rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, p_rhi_c[library.pair_id], rt_min_v - 1.0).astype(np.float32)
            else:
                rlo_c = np.where(cal_mask, rt_min_v, rt_max_v + 1.0).astype(np.float32)
                rhi_c = np.where(cal_mask, rt_max_v, rt_min_v - 1.0).astype(np.float32)
            if c_rd == 0:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            elif n_anch >= 20:
                t_m2 = float(np.clip(ms2_tol, 8.5, 35.0))
                s_m2 = ms2_shift
                t_m1 = float(np.clip(ms1_tol * (1.15 if c_rd == 1 else 1.0), 5.0, 25.0))
                s_m1 = ms1_shift
                sig_u = sigma_sc
                ms1_su = ms1_sig
            else:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            hc = _run_pass(t_m2, s_m2, t_m1, s_m1, sig_u, rlo_c, rhi_c, 3,
                           raw_pick_mix=0.25, do_xby=False, run_nnls=False, ms1_sig_p=ms1_su)
            if not hc:
                cal_rounds_info.append(0)
                continue
            pidx_c1 = hc["prec_idx"].astype(np.int64)
            ist_c1 = library.decoy_rank[pidx_c1] == 0
            pid_c1 = library.pair_id[pidx_c1].astype(np.int64)
            rt_z_c1 = None
            if rt_mod.valid:
                if has_distinct_decoy_irt:
                    up_c, inv_c = np.unique(pidx_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(library.irt[up_c], None if prec_rt_feats is None else prec_rt_feats[up_c])
                else:
                    up_c, inv_c = np.unique(pid_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(pair_irt[up_c], pair_rt_feats[up_c])
                rt_z_c1 = np.abs(hc["rt_apex"].astype(np.float64) - pr_c[inv_c]) / max(0.1, rt_mod.sigma_rt)
            anch_c = _fast_pass1_oof_anchors(hc, feat_names, ist_c1, pid_c1, pidx_c1, m, n_threads,
                                             rt_z1=rt_z_c1, shift_invariant=(sh_inv and n_anch < 20))
            na_c = int(anch_c.sum())
            cal_rounds_info.append(na_c)
            if na_c >= 20:
                n_anch = na_c
                _update_cal(hc, anch_c, sig_u, s_m2, s_m1, t_m2)
            del hc

        # Pass 2: calibrated RT window, complementary b/y scoring, & RT-adjusted chimeric NNLS + competition (top 3 peaks)
        if n_pairs_u > 0:
            if has_distinct_decoy_irt:
                rt_lo_2, rt_hi_2 = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=5.0)
                if rt_mod.valid:
                    pred_rt_2 = rt_mod.predict_pairs(library.irt, prec_rt_feats).astype(np.float32)
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
            else:
                p_rlo, p_rhi = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=5.0)
                rt_lo_2 = p_rlo[library.pair_id]
                rt_hi_2 = p_rhi[library.pair_id]
                if rt_mod.valid:
                    p_pred = rt_mod.predict_pairs(pair_irt, pair_rt_feats).astype(np.float32)
                    pred_rt_2 = p_pred[library.pair_id]
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
        else:
            rt_lo_2 = empty_f32
            rt_hi_2 = empty_f32
            pred_rt_2 = None
            rt_sig_2 = 0.0

        t_p2 = time.perf_counter()
        h2 = _run_pass(ms2_tol, ms2_shift, ms1_tol, ms1_shift, sigma_sc, rt_lo_2, rt_hi_2, 3,
                       raw_pick_mix=0.25, do_xby=True, run_nnls=True,
                       pred_rt_all=pred_rt_2, rt_sigma_p=rt_sig_2, ms1_sig_p=ms1_sig, ms2_sig_p=ms2_sig)
        t_extract = time.perf_counter() - t_p2

        n_peaks_r = int(h2["prec_idx"].size) if h2 else 0
        win_part_r: dict[str, np.ndarray] | None = None
        rdiag_r: dict[str, Any] | None = None
        if h2 and n_peaks_r > 0:
            pidx2 = h2["prec_idx"]
            pid2 = library.pair_id[pidx2].astype(np.int64)
            dr2 = library.decoy_rank[pidx2]
            ist2 = dr2 == 0
            rt2 = h2["rt_apex"].astype(np.float64)
            fw2 = h2["fwhm_scans"].astype(np.float64)
            if pred_rt_2 is not None:
                rt_z2 = np.abs(rt2 - pred_rt_2[pidx2].astype(np.float64)) / max(0.1, rt_sig_2)
            else:
                rt_z2 = np.zeros(n_peaks_r, dtype=np.float64)
            base_s2 = h2["rank_score"] - 1.5 * np.minimum(rt_z2, 12.0)
            ek2 = pidx2.astype(np.int64)
            drp2 = _delta_rank_peak_contiguous(base_s2, ek2)
            ridx2 = np.zeros(n_peaks_r, dtype=np.int32)
            cv_gid2 = pair_cv_gid[pid2]
            chosen_r, sc_r, rtz_r, rdiag_r = _dia_group_cv_rescore_and_pick(
                h2["X_base"], drp2, feat_names, h2["is_staggered"].astype(bool),
                base_s2, ist2, pid2, ek2, h2["peak_rank"], ridx2, rt2, fw2,
                library.irt if has_distinct_decoy_irt else pair_irt,
                prec_rt_feats if has_distinct_decoy_irt and prec_rt_feats is not None else pair_rt_feats,
                [(rt_min_v, rt_max_v)], [rt_mod],
                [float(sigma_sc * 1.4142135623730951 * 2.35482)], m, n_threads,
                cv_group_id=cv_gid2,
                rt_key=pidx2.astype(np.int64) if has_distinct_decoy_irt else None,
                decoy_rank=dr2,
                run_fp_hashes=np.asarray([run_fp_h], dtype=np.uint64),
                contiguous_entities=True, max_fit_neg=400000,
            )
            # Keep only the single winning peak per precursor for this run (frees rejected peaks immediately!)
            win_part_r = {
                "prec_idx": pidx2[chosen_r],
                "peak_rank": h2["peak_rank"][chosen_r],
                "apex_scan_idx": h2["apex_scan_idx"][chosen_r],
                "rt_apex": h2["rt_apex"][chosen_r],
                "fwhm_scans": h2["fwhm_scans"][chosen_r],
                "run_idx": np.full(chosen_r.size, r_i, dtype=np.int32),
                "rt_z": rtz_r,
                "frag_med_ppm": h2["frag_med_ppm"][chosen_r],
                "frag_mad_ppm": h2["frag_mad_ppm"][chosen_r],
                "ms1_ppm": h2["ms1_ppm"][chosen_r],
                "ms1_area": h2["ms1_area"][chosen_r],
                "xic_area": h2["xic_area"][chosen_r],
                "rank_score": h2["rank_score"][chosen_r],
                "base_score": base_s2[chosen_r],
                "score": sc_r,
                "delta_rank_peak": drp2[chosen_r],
                "X_base": h2["X_base"][chosen_r],
                "frag_areas": h2["frag_areas"][chosen_r],
            }
            del h2, base_s2, drp2

        elapsed_r = time.perf_counter() - tr0
        strip_dts = [float(np.median(np.diff(rts[w_sc]))) for _, _, w_sc, _ in strips if w_sc.size > 1]
        strip_dts = [d for d in strip_dts if d > 0.0]
        med_dt_r = float(np.median(strip_dts)) if strip_dts else 0.05
        rt_tol_comp_r = max(0.05, 1.5 * max(0.02, sigma_sc * med_dt_r))
        cal_entry = {
            "n_windows": len(strips),
            "n_anchors": n_anch,
            "cal_round_anchors": cal_rounds_info,
            "ms2_shift_ppm": round(ms2_shift, 3),
            "ms2_sigma_ppm": round(ms2_sig, 3),
            "ms2_tol_ppm": round(ms2_tol, 3),
            "ms1_shift_ppm": round(ms1_shift, 3),
            "ms1_tol_ppm": round(ms1_tol, 3),
            "sigma_scans": round(sigma_sc, 3),
            "rt_sigma_min": round(float(rt_mod.sigma_rt), 4),
            "rt_ridge_used": bool(rt_mod.beta is not None),
            "rt_model_valid": bool(rt_mod.valid),
            "n_peaks_pass2": n_peaks_r,
            "pass2_extract_s": round(t_extract, 3),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dia",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(ms1_sig),
            "ms2_ppm_mad": float(ms2_sig),
            "rt_fwhm_scans": float(sigma_sc * 2.35482),
        }
        dia_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "fp_h": run_fp_h, "run_id": run_id,
            "win": win_part_r, "rdiag": rdiag_r, "meta": meta_entry, "cal": cal_entry,
            "ms2_tol": float(ms2_tol), "rt_tol_comp": rt_tol_comp_r, "s_lo": s_lo_arr,
        })
        del run, ms1_idx

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dia_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    run_meta_rows = []
    cal_diags: dict[str, Any] = {}
    res_diags_all: list[dict[str, Any]] = []
    win_parts: list[dict[str, np.ndarray]] = []
    run_ids: list[str] = []
    run_ms2_tol: list[float] = []
    run_rt_tol_comp: list[float] = []
    run_strip_lo: list[np.ndarray] = []
    for canon_ri, rec_r in enumerate(dia_runs):
        rid = rec_r["run_id"]
        run_ids.append(rid)
        run_meta_rows.append(rec_r["meta"])
        cal_diags[rid] = rec_r["cal"]
        run_ms2_tol.append(rec_r["ms2_tol"])
        run_rt_tol_comp.append(rec_r["rt_tol_comp"])
        run_strip_lo.append(rec_r["s_lo"])
        if rec_r["rdiag"] is not None:
            res_diags_all.append(rec_r["rdiag"])
        wp_r = rec_r["win"]
        if wp_r is not None:
            wp_r["run_idx"].fill(np.int32(canon_ri))
            win_parts.append(wp_r)

    if not win_parts:
        return _empty_result("dia", run_meta_rows, {"calibration": cal_diags})

    win_d = win_parts[0] if len(win_parts) == 1 else {k: np.concatenate([wp[k] for wp in win_parts], axis=0) for k in win_parts[0].keys()}
    del win_parts
    pidx_c = win_d["prec_idx"]
    ridx_c = win_d["run_idx"]
    pid_c = library.pair_id[pidx_c].astype(np.int32)
    dr_c = library.decoy_rank[pidx_c]
    ist_c = dr_c == 0
    rescored = _compete_dia_fragments(
        win_d["score"], pidx_c, pid_c, dr_c, ridx_c,
        win_d["rt_apex"], win_d["frag_areas"],
        library, run_ms2_tol, run_rt_tol_comp, run_strip_lo,
        n_threads=n_threads,
    )
    global_scores = _tail_align_multirun_scores(rescored, ist_c, pid_c, ridx_c, len(run_ids))
    run_id_arr = np.array(run_ids, dtype=object)

    precs_dict: dict[str, Any] = {
        "prec_idx": pidx_c,
        "peak_rank": win_d["peak_rank"],
        "apex_scan_idx": win_d["apex_scan_idx"],
        "rt_apex": win_d["rt_apex"],
        "fwhm_scans": win_d["fwhm_scans"],
        "run_idx": ridx_c,
        "run_id": run_id_arr[ridx_c],
        "pair_id": pid_c,
        "decoy_rank": dr_c,
        "is_target": ist_c,
        "charge": library.charge[pidx_c],
        "irt": library.irt[pidx_c],
        "rt_z": win_d["rt_z"],
        "frag_med_ppm": win_d["frag_med_ppm"],
        "frag_mad_ppm": win_d["frag_mad_ppm"],
        "ms1_ppm": win_d["ms1_ppm"],
        "ms1_area": win_d["ms1_area"],
        "xic_area": win_d["xic_area"],
        "rank_score": win_d["rank_score"],
        "base_score": win_d["base_score"],
        "score": rescored,
        "delta_rank_peak": win_d["delta_rank_peak"],
    }
    X_win = win_d["X_base"]
    for j, c in enumerate(feat_names):
        if c not in precs_dict:
            precs_dict[c] = X_win[:, j]
    fa_c = win_d["frag_areas"]
    for fi in range(12):
        precs_dict[f"fa_{fi}"] = fa_c[:, fi]
    del win_d, X_win
    res_diag: dict[str, Any] = res_diags_all[0] if len(res_diags_all) == 1 else {
        "per_run": res_diags_all,
        "n_rows_peaks": int(sum(d["n_rows_peaks"] for d in res_diags_all)),
        "used_rescoring": any(d["used_rescoring"] for d in res_diags_all),
        "converged": all(d["converged"] for d in res_diags_all),
    }

    # Precursor-level Multi-Knockoff+ q-values (global across runs: best score per prec_idx, compete within pair_id)
    prec_q, _ = collapse_and_fdr(global_scores, ist_c, pid_c.astype(np.int64), pidx_c.astype(np.int64), m)
    precs_dict["precursor_q"] = prec_q
    precs_dict["spectrum_q"] = prec_q

    # Peptide-level & picked protein-group FDR: map ONLY pair_ids present in winning hits
    uniq_pids, pid_inv = np.unique(pid_c, return_inverse=True)
    prot_lib = library.proteins
    il_to_id: dict[str, int] = {}
    uniq_il_for_pid = np.empty(uniq_pids.size, dtype=np.int32)
    pname_to_id: dict[str, int] = {}
    all_prots: list[str] = []
    il_prots: list[set[int]] = []
    for ui, pid_v in enumerate(uniq_pids.tolist()):
        ti = int(t_lib_idx[pid_v])
        il = pair_seqs[pid_v].replace("I", "L")
        iid = il_to_id.get(il)
        if iid is None:
            iid = len(il_to_id)
            il_to_id[il] = iid
            il_prots.append(set())
        uniq_il_for_pid[ui] = iid
        ps_set = il_prots[iid]
        for tok in prot_lib[ti].split(";"):
            if not tok:
                continue
            pp = pname_to_id.get(tok)
            if pp is None:
                pp = len(all_prots)
                pname_to_id[tok] = pp
                all_prots.append(tok)
            ps_set.add(pp)
    orig_ids = uniq_il_for_pid[pid_inv]
    pep_entity = orig_ids.astype(np.int64) * (m + 1) + dr_c.astype(np.int64)
    pep_q, pep_best_m = collapse_and_fdr(global_scores, ist_c, orig_ids.astype(np.int64), pep_entity, m)
    precs_dict["orig_pep_id"] = orig_ids
    precs_dict["peptide_q"] = pep_q

    # Build canonical protein-name-sorted CSR only for observed I/L peptides
    if all_prots:
        p_ord = sorted(range(len(all_prots)), key=all_prots.__getitem__)
        old_to_new = [0] * len(all_prots)
        for ni, oi in enumerate(p_ord):
            old_to_new[oi] = ni
        all_prots = [all_prots[oi] for oi in p_ord]
    else:
        old_to_new = []
    off_p = np.empty(len(il_prots) + 1, dtype=np.int64)
    off_p[0] = 0
    ids_p_list: list[int] = []
    for i, ps_set in enumerate(il_prots):
        ids_p_list.extend(sorted(old_to_new[p_old] for p_old in ps_set))
        off_p[i + 1] = len(ids_p_list)
    ids_p_arr = np.asarray(ids_p_list, dtype=np.int32)

    pb_idx = np.flatnonzero(pep_best_m)
    prot_rows, pep_to_pg = picked_protein_group_fdr(
        global_scores[pb_idx],
        ist_c[pb_idx],
        dr_c[pb_idx].astype(np.int32),
        orig_ids[pb_idx],
        off_p,
        ids_p_arr,
        all_prots,
        m,
    )
    proteins = pd.DataFrame(prot_rows) if prot_rows else pd.DataFrame(columns=_EMPTY_PROT_COLS)
    pg_q_map = dict(zip(proteins["protein_group"], proteins["protein_q"])) if not proteins.empty else {}

    # Materialize sequence/protein strings cleanly once for winning rows
    pidx_list = pidx_c.tolist()
    mod_seq_lib = library.mod_seq
    precs_dict["sequence"] = [library.pep_seq[i] for i in pidx_list]
    precs_dict["mod_sequence"] = [mod_seq_lib[i] for i in pidx_list]
    prot_strs = [prot_lib[i] for i in pidx_list]
    precs_dict["proteins"] = prot_strs
    pg_list = [pep_to_pg.get((op, dr), pr) for op, dr, pr in zip(orig_ids.tolist(), dr_c.tolist(), prot_strs)]
    precs_dict["protein_group"] = pg_list
    precs_dict["protein_q"] = np.fromiter((pg_q_map.get(g, 1.0) for g in pg_list), dtype=np.float64, count=len(pg_list))

    precs = pd.DataFrame(precs_dict)
    pb_ord = pb_idx[np.lexsort((-rescored[pb_idx], pep_q[pb_idx]))]
    peptides = precs.iloc[pb_ord].reset_index(drop=True)

    # Vectorized interference-weighted cross-run precursor quant -> MaxLFQ protein roll-up
    prot_mat, cnt_mat, norm_shifts = _quantify_dia_proteins(precs, run_ids, fdr)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    if design is not None:
        dd = design.set_index("run_id") if "run_id" in design.columns else design.copy()
        for col in dd.columns:
            run_obs[col] = dd[col].reindex(run_obs.index)

    diag = {
        "mode": "dia",
        "n_library_precursors_total": int(library.n_prec),
        "n_decoys_per_target": m,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": int(np.isnan(rescored).sum()),
        "inf_count": int(np.isinf(rescored).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    return CupellaResult(
        mode="dia", psms=precs, peptides=peptides, proteins=proteins,
        ptm_sites=pd.DataFrame(columns=_EMPTY_PTM_COLS), protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _quantify_dia_proteins(precs: pd.DataFrame, run_ids: list[str], fdr: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    conf_m = (
        precs["is_target"].to_numpy(dtype=bool)
        & (precs["precursor_q"].to_numpy(dtype=np.float64) <= fdr)
        & (precs["protein_q"].to_numpy(dtype=np.float64) <= fdr)
    )
    if not conf_m.any():
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    n_runs = len(run_ids)
    conf_idx = np.flatnonzero(conf_m)
    fa_cols = [f"fa_{i}" for i in range(6)]
    fa_mat = precs.iloc[conf_idx][fa_cols].to_numpy(dtype=np.float64)
    pidx = precs["prec_idx"].to_numpy(dtype=np.int64)[conf_idx]
    if "run_idx" in precs.columns:
        ridx = precs["run_idx"].to_numpy(dtype=np.int64)[conf_idx]
    else:
        run_pos = {r: i for i, r in enumerate(run_ids)}
        ridx = np.fromiter((run_pos[r] for r in precs["run_id"].iloc[conf_idx]), dtype=np.int64, count=conf_idx.size)
    pg_codes, pg_uniques = pd.factorize(precs["protein_group"].iloc[conf_idx], sort=True)
    n_pg = len(pg_uniques)

    # Sort once by (pg_code, prec_idx, run_idx) — zero pandas loops or iterrows!
    ord_q = np.lexsort((ridx, pidx, pg_codes))
    pg_s = pg_codes[ord_q]
    pi_s = pidx[ord_q]
    ri_s = ridx[ord_q]
    fa_s = fa_mat[ord_q]

    prot_arr = np.full((n_pg, n_runs), np.nan, dtype=np.float64)
    cnt_arr = np.zeros((n_pg, n_runs), dtype=np.int32)

    if n_runs == 1:
        # Fast exact single-run path: sum positive fragment areas per precursor, sum raw per protein group
        sums = np.sum(np.maximum(0.0, fa_s), axis=1)
        pos = sums > 0.0
        if pos.any():
            pg_p = pg_s[pos]
            tot_pg = np.bincount(pg_p, weights=sums[pos], minlength=n_pg)
            cnt_pg = np.bincount(pg_p, minlength=n_pg).astype(np.int32)
            ok = tot_pg > 0.0
            prot_arr[ok, 0] = np.log2(tot_pg[ok])
            cnt_arr[:, 0] = cnt_pg
    else:
        pg_starts = np.flatnonzero(np.concatenate(([True], pg_s[1:] != pg_s[:-1])))
        pg_ends = np.concatenate((pg_starts[1:], [pg_s.size]))
        for s_i, e_i in zip(pg_starts.tolist(), pg_ends.tolist()):
            g_id = int(pg_s[s_i])
            gp = pi_s[s_i:e_i]
            p_starts = np.flatnonzero(np.concatenate(([True], gp[1:] != gp[:-1])))
            p_ends = np.concatenate((p_starts[1:], [gp.size]))
            M = np.full((p_starts.size, n_runs), np.nan, dtype=np.float64)
            for row_i, (ps, pe) in enumerate(zip(p_starts.tolist(), p_ends.tolist())):
                F = np.zeros((n_runs, len(fa_cols)), dtype=np.float64)
                for k in range(s_i + ps, s_i + pe):
                    F[int(ri_s[k]), :] = fa_s[k]
                p_int, _ = interference_weighted_precursor_quant(F)
                ok = np.isfinite(p_int) & (p_int > 0.0)
                M[row_i, ok] = np.log2(p_int[ok])
            prot_arr[g_id, :] = maxlfq_rollup(M)
            cnt_arr[g_id, :] = np.sum(np.isfinite(M), axis=0).astype(np.int32)

    pg_names = pg_uniques.tolist()
    df_mat = pd.DataFrame(prot_arr, index=pg_names, columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame(cnt_arr, index=pg_names, columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


_EMPTY_PSM_COLS = ["run_id", "scan_num", "sequence", "charge", "score", "spectrum_q", "peptide_q", "protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_PEP_COLS = ["run_id", "sequence", "score", "peptide_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_PROT_COLS = ["group_id", "protein_group", "leading_protein", "is_target", "decoy_rank", "score", "protein_q", "is_picked_winner", "n_peptides", "n_razor_peptides"]
_EMPTY_PTM_COLS = ["run_id", "scan_num", "sequence", "localized_sites_1based", "localized_residues", "site_prob", "n_isomers", "is_target", "is_pala_decoy", "spectrum_q", "lflr", "global_flr", "passes_flr", "beta"]
_EMPTY_META_COLS = ["run_id", "file", "mode", "n_spectra"]


def _empty_result(mode: str, run_meta_rows: list[dict[str, Any]], diag: dict[str, Any]) -> CupellaResult:
    diag = {"converged": True, "nan_count": 0, "inf_count": 0, "cap_hit": False, **diag}
    if run_meta_rows:
        obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    else:
        obs = pd.DataFrame(columns=_EMPTY_META_COLS).set_index("run_id")
    rids = list(obs.index)
    pg_idx = pd.Index([], name="protein_group")
    return CupellaResult(
        mode=mode,
        psms=pd.DataFrame(columns=_EMPTY_PSM_COLS),
        peptides=pd.DataFrame(columns=_EMPTY_PEP_COLS),
        proteins=pd.DataFrame(columns=_EMPTY_PROT_COLS),
        ptm_sites=pd.DataFrame(columns=_EMPTY_PTM_COLS),
        protein_matrix=pd.DataFrame(index=pg_idx, columns=rids),
        precursor_counts=pd.DataFrame(index=pg_idx, columns=rids),
        run_metadata=obs,
        diagnostics=diag,
    )


def search(
    spectra: str | Path | Sequence[str | Path],
    fasta: str | Path | None = None,
    *,
    library: str | Path | SpectralLibrary | None = None,
    modifications: Sequence[str] | None = None,
    design: pd.DataFrame | str | Path | None = None,
    fdr: float = 0.01,
    flr: float = 0.01,
    threads: int | None = None,
) -> CupellaResult:
    """Run zero-tuning, entrapment-audited DDA or DIA proteomics search and quantification.

    Acquisition mode (DDA vs DIA), MS2 resolution (FTMS vs ITMS), mass shift/tolerance,
    retention-time alignment, and chromatographic peak width are all self-calibrated directly
    from the input spectra.
    """
    if not (0.0 < fdr < 1.0) or not (0.0 < flr < 1.0):
        raise ValueError("fdr and flr must lie strictly in (0, 1)")
    if isinstance(spectra, (str, Path)):
        paths = [Path(spectra)]
    else:
        paths = [Path(s) for s in spectra]
    if not paths:
        raise ValueError("At least one spectra file (.mzML or .mgf) is required")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Spectra file not found: {p}")
    paths = sorted(paths, key=lambda p: (p.name, str(p)))
    fasta_path = Path(fasta) if fasta is not None else None
    if fasta_path is None and library is None:
        raise ValueError("Provide a FASTA database, a spectral library, or both")
    if fasta_path is not None and not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    n_threads = int(threads) if threads is not None and threads > 0 else max(1, min(16, os.cpu_count() or 1))
    design_df = pd.read_csv(design, sep="\t") if isinstance(design, (str, Path)) else design
    if design_df is not None and "run_id" not in design_df.columns:
        raise ValueError("Design table must contain a required 'run_id' column")

    # Detect acquisition mode from the first run (unless library explicitly given)
    first_run = None
    if library is not None:
        mode = "dia"
    else:
        first_run = _load_run(paths[0], n_threads)
        m0 = first_run.metadata()
        mode = detect_acquisition_mode(m0)

    if mode == "dia":
        if isinstance(library, SpectralLibrary):
            lib_obj = library
        elif library is not None:
            lib_obj = load_tsv_library(library, n_decoys_per_target=_N_DECOYS_PER_TARGET, n_threads=n_threads)
        else:
            assert fasta_path is not None and first_run is not None
            m0 = first_run.metadata()
            ms2_m = m0["ms_level"] == 2
            lo_all = m0["iso_lower"][ms2_m]
            hi_all = m0["iso_upper"][ms2_m]
            mz_min = float(np.min(lo_all[lo_all > 0])) if np.any(lo_all > 0) else 380.0
            mz_max = float(np.max(hi_all[hi_all > 0])) if np.any(hi_all > 0) else 1000.0
            lib_obj = build_insilico_library(ext, fasta_path, mz_min=mz_min, mz_max=mz_max,
                                             n_decoys_per_target=_N_DECOYS_PER_TARGET)
        return _search_dia_pipeline(paths, fasta_path, lib_obj, fdr, flr, n_threads, design_df, first_run=first_run)

    assert fasta_path is not None
    ox_m, phos, pala, carbam = _parse_modifications(modifications)
    return _search_dda_pipeline(paths, fasta_path, ox_m, phos, pala, carbam, fdr, flr, n_threads, design_df, first_run=first_run)
