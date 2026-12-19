"""Unified zero-tuning proteomics engine (DDA, DIA, PTM localization, MaxLFQ quant)."""

from __future__ import annotations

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
    # Auto-detect pre-digested synthetic peptide FASTA (median length <= 28 and no K/R required)
    med_len = float(np.median([len(s) for s in seqs]))
    tryptic = med_len > 28.0
    max_var = 2 if (ox_m or phos or pala) else 0
    db = ext.build_digest_db(
        names, seqs, 6 if not tryptic else 7, 35, 2, _N_DECOYS_PER_TARGET,
        ox_m, phos, pala, max_var, carbam, tryptic, n_threads,
    )
    off_p, ids_p = db.pep_prot_csr()
    pnames = db.protein_names
    t_db = time.perf_counter() - t0

    all_hits_frames: list[pd.DataFrame] = []
    run_meta_rows: list[dict[str, Any]] = []
    ptm_rows_all: list[dict[str, Any]] = []
    cal_diags: dict[str, Any] = {}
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
        cal_diags[run_id] = {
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
        run_meta_rows.append({
            "run_id": run_id,
            "file": p.name,
            "mode": "dda",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(cal.pre_sigma_ppm),
            "ms2_ppm_mad": float(cal.frag_sigma_ppm if cal.is_high_res_ms2 else cal.frag_sigma_da * 1000.0),
            "is_high_res_ms2": bool(cal.is_high_res_ms2),
        })

        n_h = len(p2["spec_idx"])
        if n_h == 0:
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
        cal_diags[run_id]["rt_sigma_min"] = round(float(rt_sig), 4)
        cal_diags[run_id]["rt_model_valid"] = bool(rt_valid)

        # Select single best candidate per spectrum using comb + ll_rt and recompute delta_next within kept top-5
        sc_rk = comb_all + ll_rt
        sp_all = p2["spec_idx"]
        ord_rk = np.lexsort((p2["decoy_rank"], p2["pair_id"], -sc_rk, sp_all))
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
        all_hits_frames.append(df_r)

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
                ptm_rows_all.extend(raw_r)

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
    proteins = pd.DataFrame(prot_rows)
    pg_q_map = dict(zip(proteins["protein_group"], proteins["protein_q"])) if not proteins.empty else {}
    psms["protein_group"] = [pep_to_pg.get((int(op), int(dr)), pr) for op, dr, pr in zip(psms["orig_pep_id"], psms["decoy_rank"], psms["proteins"])]
    psms["protein_q"] = psms["protein_group"].map(lambda g: pg_q_map.get(g, 1.0))

    # MaxLFQ protein quantification from MS1 precursor log-intensity across runs (using peptide_q <= fdr & protein_q <= fdr)
    run_ids = [p.stem for p in paths]
    conf = psms[(psms["is_target"]) & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["ms1_log_int"] > 0.0)].copy()
    prot_mat, cnt_mat, norm_shifts = _quantify_dda_proteins(conf, run_ids)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    if design is not None:
        dd = design.set_index("run_id") if "run_id" in design.columns else design.copy()
        for col in dd.columns:
            run_obs[col] = dd[col].reindex(run_obs.index)

    # Finalize PTM localization strictly post-FDR so temperature & global FLR use only confident targets
    if ptm_rows_all:
        key_q = dict(zip(zip(psms["run_id"], psms["spec_idx"]), zip(psms["spectrum_q"], psms["score"])))
        for rec in ptm_rows_all:
            sq_v, sc_v = key_q.get((rec["row"]["run_id"], rec["row"]["spec_idx"]), (1.0, 0.0))
            rec["row"]["spectrum_q"] = float(sq_v)
            rec["row"]["score"] = float(sc_v)
        loc_rows, ptm_beta = finalize_phospho_localization(ptm_rows_all, fdr=fdr)
        ptm_df = pd.DataFrame(loc_rows)
    else:
        ptm_df = pd.DataFrame()

    nan_cnt = int(np.isnan(psms["score"].to_numpy()).sum() + np.isnan(psms["spectrum_q"].to_numpy()).sum())
    diag = {
        "mode": "dda",
        "tryptic_digest": bool(tryptic),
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
        return pd.DataFrame(columns=run_ids), pd.DataFrame(columns=run_ids), {r: 0.0 for r in run_ids}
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
) -> np.ndarray:
    """Deterministically select single best peak per entity_key."""
    if indices.size == 0:
        return indices
    ek = entity_key[indices]
    sc = scores[indices]
    pr = peak_rank[indices]
    ord_i = np.lexsort((pr, -sc, ek))
    ek_s = ek[ord_i]
    first = np.concatenate(([True], ek_s[1:] != ek_s[:-1]))
    return indices[ord_i[first]]


_DIA_STAG_COLS = (
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
)

_DIA_BASE_FEAT_COLS = (
    "lib_cos", "lib_nsa", "lib_cos_demux", "lib_cos_lin_demux",
    "lib_cos_log_demux", "lib_pearson_demux", "lib_cos_no_top1",
    "lib_cos_clipped", "lib_spearman", "lib_cos_coel",
    "n_frag_matched", "n_frag_demux", "n_frag_apex_both", "frac_frag_demux",
    "matched_lib_frac_raw", "matched_lib_frac_demux", "n_top3_demux", "top_frag_rank_match",
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
    "coelute_med", "coelute_mean", "coel_p_wmean", "coel_p_med",
    "coel_p_top3", "coel_p_raw_wmean", "coel_gauss_corr", "coel_peak_sym",
    "apex_snr", "frag_bg_snr", "delta_apex_sm",
    "poisson_ll", "idf_ll_raw", "idf_ll_demux", "idf_ll_w",
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm", "frag_norm_mad_ppm", "frag_ppm_trace_std",
    "ms1_iso_cos", "ms1_ms2_coelute", "ms1_iso_coelute", "ms1_m1_frac",
    "abs_ms1_z", "ms1_bg_snr", "log_xic_area", "log_ms1_area",
    "delta_rank_peak",
    "xby_n_hit", "xby_frac", "xby_n_both", "xby_idf_ll", "xby_hyperscore", "xby_series_cont",
    "xby_coel_p", "xby_gauss_corr", "xby_ppm_rms", "xby_int_frac",
    "lib_int_frac", "lib_log_ratio_mad", "frag_rt_disp", "ms1_ms2_rt_diff", "ms1_ms2_area_ratio",
    "nnls_frac", "nnls_cos", "nnls_interf_frac", "nnls_r2_gain", "nnls_n_comp",
)


def _dia_group_cv_rescore_and_pick(
    X_base: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Leak-free iterative group-CV deterministic C++ Newton-IRLS rescoring with peak re-picking & OOF RT refit."""
    n_rows, d_base = X_base.shape
    diag: dict[str, Any] = {
        "n_rows_peaks": int(n_rows),
        "n_features_raw": int(d_base + 4),
        "n_features_active": 0,
        "used_rescoring": False,
        "converged": True,
        "selected_lambdas": [],
        "n_iters": int(n_iters),
        "fold_pos_counts": [],
        "oof_rt_sigma_min": [],
    }
    all_idx = np.arange(n_rows, dtype=np.int32)

    def _fallback() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        b_idx = _best_peak_indices(all_idx, base_score, peak_rank, entity_key)
        rt_z = np.zeros(b_idx.size, dtype=np.float64)
        for ri, rm in enumerate(init_rt_mods):
            if rm.valid:
                m_r = run_idx[b_idx] == ri
                if m_r.any():
                    pp = pair_id[b_idx[m_r]]
                    rt_z[m_r] = np.abs(rt_apex[b_idx[m_r]] - rm.predict_pairs(pair_irt[pp], pair_rt_feats[pp])) / max(0.1, rm.sigma_rt)
        return b_idx, base_score[b_idx].astype(np.float64), rt_z, diag

    if n_rows < 50 or d_base == 0:
        return _fallback()

    X_f32 = np.ascontiguousarray(np.nan_to_num(X_base, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    X_dyn = np.zeros((n_rows, 4), dtype=np.float32)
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
    # Pre-list unique active pair_ids to avoid predicting on unobserved library pairs
    obs_pairs, obs_pinv = np.unique(pair_id, return_inverse=True)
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
            tr_best = _best_peak_indices(tr_idx, base_score, peak_rank, entity_key)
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

            # Zero-copy in-place median imputation for the tiny fraction of non-staggered edge strips (using ONLY tr_best!)
            if ns_orig is not None:
                tr_st = tr_best[is_staggered[tr_best]]
                if tr_st.size > 0:
                    stag_med = np.median(X_f32[tr_st[:, None], stag_col_idx[None, :]], axis=0).astype(np.float32)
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
            warm_th = np.zeros(d_base + 5, dtype=np.float64)
            tmp_scores = np.zeros(n_rows, dtype=np.float64)

            for it in range(n_iters):
                # Refit per-run monotone + Huber-Ridge(AA) RT strictly on training-fold positives
                if it > 0 or pos_idx.size >= 40:
                    new_mods, new_fw = [], []
                    pr_pos = run_idx[pos_idx]
                    for ri in range(n_runs):
                        m_r = pr_pos == ri
                        if int(m_r.sum()) >= 30:
                            rr = pos_idx[m_r]
                            pp = pair_id[rr]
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
                fit_idx = np.concatenate((pos_idx, neg_idx)).astype(np.int32)
                y_fit = np.empty(fit_idx.size, dtype=np.float32)
                y_fit[: pos_idx.size] = 1.0
                y_fit[pos_idx.size :] = 0.0

                # Compute standardization mean/std on deterministic training subsample (max 120k rows -> instant)
                st_sub = tr_best[:: max(1, tr_best.size // 120000)]
                mu_b = np.mean(X_f32[st_sub], axis=0, dtype=np.float64)
                sd_b = np.std(X_f32[st_sub], axis=0, dtype=np.float64)
                mu_d = np.mean(X_dyn[st_sub], axis=0, dtype=np.float64)
                sd_d = np.std(X_dyn[st_sub], axis=0, dtype=np.float64)
                mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
                sd = np.concatenate((sd_b, sd_d))
                inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
                n_act = int((inv_sd > 0.0).sum())
                if n_act == 0:
                    break
                diag["n_features_active"] = n_act

                # Inner 2-fold group-CV lambda selection once on iter 0 (deterministic 60k decoy cap for speed)
                if it == 0:
                    neg_cv = neg_idx[:: max(1, neg_idx.size // 60000)]
                    cv_idx = np.concatenate((pos_idx, neg_cv)).astype(np.int32)
                    cv_y = np.empty(cv_idx.size, dtype=np.float32)
                    cv_y[: pos_idx.size] = 1.0
                    cv_y[pos_idx.size :] = 0.0
                    g_cv = pair_id[cv_idx].astype(np.uint64)
                    ih = ((g_cv * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
                    best_lam = 30.0
                    best_ll = np.inf
                    w_in = [np.zeros(d_base + 5, dtype=np.float64), np.zeros(d_base + 5, dtype=np.float64)]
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
                                X_f32, X_dyn, cv_idx[im_t], cv_y[im_t], mu, inv_sd, lam, w_in[infold], 15, n_threads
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
                    X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, best_lam_final, warm_th, 18, n_threads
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
                    tr_best_new = _best_peak_indices(tr_idx, tmp_scores, peak_rank, entity_key)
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
                    rd = ext.score_linear_indexed(X_f32, X_dyn, neg_idx, mu, inv_sd, theta, n_threads)
                    d_med_final = float(np.median(rd))
                    d_mad_final = max(1e-3, 1.4826 * float(np.median(np.abs(rd - d_med_final))))

            if theta_final is None:
                return _fallback()

            diag["selected_lambdas"].append(float(best_lam_final))
            diag["fold_pos_counts"].append(int(pos_idx.size))
            diag["oof_rt_sigma_min"].append([round(float(rm.sigma_rt), 4) for rm in cur_rt_mods])

            # Score all held-out validation peaks with strictly training-fitted model & RT alignment
            raw_val = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
            sc_val = (raw_val - d_med_final) / d_mad_final
            tmp_scores[val_idx] = sc_val
            vb_idx = _best_peak_indices(val_idx, tmp_scores, peak_rank, entity_key)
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
    run_meta_rows = []
    cal_diags: dict[str, Any] = {}
    run_arrays: list[dict[str, np.ndarray]] = []
    rt_bounds: list[tuple[float, float]] = []
    init_rt_mods: list[_DiaRTModel] = []
    init_fwhm_med: list[float] = []

    # Precompute target precursor m/z, library index, permutation-invariant RT features & xby mask by pair_id
    n_pairs_u = int(library.pair_id.max()) + 1 if library.n_prec > 0 else 0
    t_pmz_arr = np.zeros(n_pairs_u, dtype=np.float64)
    t_lib_idx = np.full(n_pairs_u, -1, dtype=np.int32)
    pair_irt = np.zeros(n_pairs_u, dtype=np.float64)
    pair_charge = np.zeros(n_pairs_u, dtype=np.int32)
    pair_seqs = [""] * n_pairs_u
    pair_use_xby = np.zeros(n_pairs_u, dtype=np.uint8)
    if library.n_prec > 0:
        t_mask_lib = library.decoy_rank == 0
        t_pos = np.flatnonzero(t_mask_lib)
        t_pids = library.pair_id[t_pos]
        t_pmz_arr[t_pids] = library.precursor_mz[t_pos]
        t_lib_idx[t_pids] = t_pos.astype(np.int32)
        pair_irt[t_pids] = library.irt[t_pos]
        pair_charge[t_pids] = library.charge[t_pos]
        pseq_lib = library.pep_seq
        mseq_lib = library.mod_seq
        for pid_v, ti in zip(t_pids.tolist(), t_pos.tolist()):
            pair_seqs[pid_v] = pseq_lib[ti]
            if _is_standard_carbam_modseq(mseq_lib[ti]):
                pair_use_xby[pid_v] = 1
    pair_rt_feats = ext.compute_pair_rt_features(pair_seqs, pair_charge, pair_irt) if n_pairs_u > 0 else np.zeros((0, 26), dtype=np.float64)
    use_xby_all = pair_use_xby[library.pair_id] if library.n_prec > 0 else np.empty(0, dtype=np.uint8)
    ref_mz_all = t_pmz_arr[library.pair_id] if library.n_prec > 0 else np.array([], dtype=np.float64)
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

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        run = first_run if (r_i == 0 and first_run is not None) else _load_run(p, n_threads)
        meta = run.metadata()
        ms_level = np.asarray(meta["ms_level"])
        ms1_scans = np.flatnonzero(ms_level == 1).astype(np.int32)
        ms2_scans = np.flatnonzero(ms_level == 2).astype(np.int32)
        rts = np.asarray(meta["rt_min"], dtype=np.float32)
        rt_min_v = float(rts.min()) if rts.size else 0.0
        rt_max_v = float(rts.max()) if rts.size else 1.0
        rt_bounds.append((rt_min_v, rt_max_v))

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

        # Build disjoint m/z intersection strips carrying 0/1 staggered parity tags for overlapping windows
        edges = sorted({round(v, 3) for w_lo, w_hi, _ in raw_windows for v in (w_lo, w_hi)})
        strips: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for s_lo, s_hi in zip(edges[:-1], edges[1:]):
            if s_hi - s_lo < 0.05:
                continue
            mid = 0.5 * (s_lo + s_hi)
            enc = [w_sc for w_lo, w_hi, w_sc in raw_windows if w_lo <= mid < w_hi]
            if not enc:
                continue
            if len(enc) == 1:
                merged = enc[0]
                par = np.zeros(merged.size, dtype=np.int8)
            else:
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

        # O(n_prec log n_prec) assignment of each precursor to its OWN exact precursor_mz strip so target
        # and mutated decoy both preserve exact MS1-MS2 coupling; retain a pair_id iff all (1+m) fit.
        own_mz_all = library.precursor_mz
        win_precs: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in strips]
        if strips and own_mz_all.size > 0 and n_pairs_u > 0:
            s_lo_arr = np.array([s[0] for s in strips], dtype=np.float64)
            s_hi_arr = np.array([s[1] for s in strips], dtype=np.float64)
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
            ms2_tol: float, ms2_shift: float, ms1_tol: float, ms1_shift: float,
            sigma_sc: float, rt_lo_all: np.ndarray, rt_hi_all: np.ndarray, top_p: int,
            raw_pick_mix: float = 0.25, do_xby: bool = True, run_nnls: bool = False,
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
                h = ext.score_dia_window_indexed(
                    run, w_scans, w_par, ms1_idx, p_arr,
                    library.precursor_mz[p_arr], library.charge[p_arr],
                    rt_lo_all[p_arr], rt_hi_all[p_arr],
                    fo_arr, library.frag_mz[g_idx], library.frag_int[g_idx],
                    ms2_tol, ms2_shift, ms1_tol, ms1_shift, sigma_sc, top_p, n_threads,
                    raw_pick_mix, library.pair_id[p_arr], sb_use, so_use, ux_w, run_nnls,
                )
                if h["prec_idx"].size > 0:
                    for k, v in h.items():
                        chunks.setdefault(k, []).append(v)
            if not chunks:
                return {}
            return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}

        # Pass 1: full-RT calibration pass on deterministic pair-symmetric subset (~60k target-decoy pairs)
        n_pairs_lib = max(1, n_pairs_u)
        cal_stride = max(1, n_pairs_lib // 45000)
        cal_mask = (library.pair_id % cal_stride) == 0
        rt_lo_1 = np.where(cal_mask, rt_min_v, rt_max_v + 1.0).astype(np.float32)
        rt_hi_1 = np.where(cal_mask, rt_max_v, rt_min_v - 1.0).astype(np.float32)
        sig_1 = 2.0
        h1 = _run_pass(25.0, 0.0, 20.0, 0.0, sig_1, rt_lo_1, rt_hi_1, 1, raw_pick_mix=0.25, do_xby=False, run_nnls=False)

        ms2_shift, ms2_sig, ms2_tol = 0.0, 6.0, 20.0
        ms1_shift, ms1_sig, ms1_tol = 0.0, 5.0, 15.0
        sigma_sc = 2.5
        rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), rt_min_v, rt_max_v)
        n_anch = 0

        if h1:
            pidx1 = h1["prec_idx"]
            is_t1 = library.decoy_rank[pidx1] == 0
            pid1 = library.pair_id[pidx1]
            sc1 = h1["rank_score"]
            q1, w1 = multi_knockoff_qvalues(sc1, is_t1, pid1, m)
            anch = w1 & is_t1 & (q1 <= 0.01)
            if int(anch.sum()) < 30:
                anch = w1 & is_t1 & (q1 <= 0.05)
            n_anch = int(anch.sum())
            if n_anch >= 20:
                fp = h1["frag_med_ppm"][anch]
                fp = fp[np.isfinite(fp)]
                if fp.size >= 15:
                    ms2_shift = float(np.median(fp))
                    fm_ind = h1["frag_mad_ppm"][anch]
                    fm_ind = fm_ind[np.isfinite(fm_ind) & (fm_ind > 0.0)]
                    ms2_sig = max(2.0, float(np.median(fm_ind))) if fm_ind.size >= 15 else robust_mad(fp - ms2_shift, floor=2.0)
                    ms2_tol = float(np.clip(5.5 * ms2_sig, 14.5, 35.0))
                mp = h1["ms1_ppm"][anch]
                mp = mp[np.isfinite(mp) & (mp != 0.0)]
                if mp.size >= 15:
                    ms1_shift = float(np.median(mp))
                    ms1_sig = robust_mad(mp - ms1_shift, floor=1.0)
                    ms1_tol = float(np.clip(5.0 * ms1_sig, 10.0, 25.0))
                fw = h1["fwhm_scans"][anch]
                fw = fw[np.isfinite(fw) & (fw > 0.0)]
                if fw.size >= 15:
                    sig_sm = float(np.median(fw)) / 2.35482
                    sig_true = float(np.sqrt(max(0.5, sig_sm * sig_sm - sig_1 * sig_1)))
                    sigma_sc = float(np.clip(sig_true, 1.0, 12.0))
                apids = pid1[anch]
                rt_mod = _fit_dia_rt_model(pair_irt[apids], h1["rt_apex"][anch], rt_min_v, rt_max_v, pair_rt_feats[apids])

        # Pass 2: calibrated RT window (exact identical window for target & all paired decoys via pair_id!),
        # complementary b/y scoring, & joint chimeric NNLS deconvolution (top 3 peaks)
        if n_pairs_u > 0:
            p_rlo, p_rhi = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=5.0)
            rt_lo_2 = p_rlo[library.pair_id]
            rt_hi_2 = p_rhi[library.pair_id]
        else:
            rt_lo_2 = np.empty(0, dtype=np.float32)
            rt_hi_2 = np.empty(0, dtype=np.float32)
        h2 = _run_pass(ms2_tol, ms2_shift, ms1_tol, ms1_shift, sigma_sc, rt_lo_2, rt_hi_2, 3, raw_pick_mix=0.25, do_xby=True, run_nnls=True)
        elapsed_r = time.perf_counter() - tr0
        cal_diags[run_id] = {
            "n_windows": len(strips),
            "n_anchors": n_anch,
            "ms2_shift_ppm": round(ms2_shift, 3),
            "ms2_sigma_ppm": round(ms2_sig, 3),
            "ms2_tol_ppm": round(ms2_tol, 3),
            "ms1_shift_ppm": round(ms1_shift, 3),
            "ms1_tol_ppm": round(ms1_tol, 3),
            "sigma_scans": round(sigma_sc, 3),
            "rt_sigma_min": round(float(rt_mod.sigma_rt), 4),
            "rt_ridge_used": bool(rt_mod.beta is not None),
            "rt_model_valid": bool(rt_mod.valid),
            "wall_s": round(elapsed_r, 3),
        }
        run_meta_rows.append({
            "run_id": run_id,
            "file": p.name,
            "mode": "dia",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(ms1_sig),
            "ms2_ppm_mad": float(ms2_sig),
            "rt_fwhm_scans": float(sigma_sc * 2.35482),
        })
        init_rt_mods.append(rt_mod)
        init_fwhm_med.append(float(sigma_sc * 2.35482))
        if not h2:
            continue

        pidx2 = h2["prec_idx"]
        pid2 = library.pair_id[pidx2]
        rt2 = h2["rt_apex"].astype(np.float64)
        if rt_mod.valid:
            up2, inv2 = np.unique(pid2, return_inverse=True)
            pred2 = rt_mod.predict_pairs(pair_irt[up2], pair_rt_feats[up2])
            rt_z2 = np.abs(rt2 - pred2[inv2]) / max(0.1, rt_mod.sigma_rt)
        else:
            rt_z2 = np.zeros(pidx2.size, dtype=np.float64)
        h2["run_idx"] = np.full(pidx2.size, r_i, dtype=np.int32)
        h2["base_score"] = h2["rank_score"] - 1.5 * np.minimum(rt_z2, 12.0)
        h2["abs_ms1_z"] = np.where(h2["ms1_area"] > 0.0, np.abs(h2["ms1_ppm"]) / max(1.0, ms1_sig), 3.0)
        h2["frag_abs_med_ppm"] = np.abs(h2["frag_med_ppm"]) / max(1.0, ms2_tol)
        h2["frag_norm_mad_ppm"] = h2["frag_mad_ppm"] / max(1.0, ms2_tol)
        h2["log_xic_area"] = np.log1p(np.maximum(0.0, h2["xic_area"]))
        h2["log_ms1_area"] = np.log1p(np.maximum(0.0, h2["ms1_area"]))
        # Score gap between each peak and best rival peak of the same precursor
        rs = h2["base_score"]
        ek_r = pidx2.astype(np.int64)
        ord_r = np.lexsort((h2["peak_rank"], -rs, ek_r))
        ek_s = ek_r[ord_r]
        rs_s = rs[ord_r]
        is_first = np.concatenate(([True], ek_s[1:] != ek_s[:-1]))
        fpos = np.flatnonzero(is_first)
        top1_per_grp = rs_s[fpos]
        has_2 = (fpos + 1 < ek_s.size) & (ek_s[np.minimum(fpos + 1, ek_s.size - 1)] == ek_s[fpos])
        top2_per_grp = np.where(has_2, rs_s[np.minimum(fpos + 1, ek_s.size - 1)], rs_s[fpos] - 5.0)
        gid_s = np.cumsum(is_first) - 1
        delta_s = np.where(is_first, top1_per_grp[gid_s] - top2_per_grp[gid_s], rs_s - top1_per_grp[gid_s])
        delta_r = np.empty(pidx2.size, dtype=np.float64)
        delta_r[ord_r] = delta_s
        h2["delta_rank_peak"] = delta_r
        run_arrays.append(h2)

    if not run_arrays:
        return _empty_result("dia", run_meta_rows, {"calibration": cal_diags})

    all_d = run_arrays[0] if len(run_arrays) == 1 else {k: np.concatenate([ra[k] for ra in run_arrays], axis=0) for k in run_arrays[0].keys()}
    del run_arrays
    pidx_all = all_d["prec_idx"]
    ridx_all = all_d["run_idx"]
    pid_all = library.pair_id[pidx_all].astype(np.int64)
    dr_all = library.decoy_rank[pidx_all]
    ist_all = dr_all == 0
    rt_all = all_d["rt_apex"].astype(np.float64)
    fwhm_all = all_d["fwhm_scans"].astype(np.float64)
    stag_all = all_d["is_staggered"].astype(bool)
    stride_e = int(max(1, library.n_prec)) + 1
    entity_all = ridx_all.astype(np.int64) * stride_e + pidx_all.astype(np.int64)

    # Canonical I/L-normalized target peptide ID per pair_id so z=2/z=3 and all paired decoys share one CV fold
    obs_p_u, obs_p_inv = np.unique(pid_all, return_inverse=True)
    obs_il_strs = sorted({pair_seqs[int(pv)].replace("I", "L") for pv in obs_p_u.tolist()})
    obs_il_map = {s: i for i, s in enumerate(obs_il_strs)}
    cv_gid_u = np.array([obs_il_map[pair_seqs[int(pv)].replace("I", "L")] for pv in obs_p_u.tolist()], dtype=np.int64)
    cv_gid_all = cv_gid_u[obs_p_inv]

    feat_list = list(_DIA_BASE_FEAT_COLS)
    X_base = np.empty((pidx_all.size, len(feat_list)), dtype=np.float32)
    for j, c in enumerate(feat_list):
        X_base[:, j] = all_d[c]

    chosen, rescored, out_rtz, res_diag = _dia_group_cv_rescore_and_pick(
        X_base, feat_list, stag_all, all_d["base_score"], ist_all, pid_all,
        entity_all, all_d["peak_rank"], ridx_all, rt_all, fwhm_all,
        pair_irt, pair_rt_feats, rt_bounds, init_rt_mods, init_fwhm_med, m, n_threads,
        cv_group_id=cv_gid_all,
    )

    # Slice down to the single winning peak per (run, precursor) BEFORE materializing strings/DataFrame!
    pidx_c = pidx_all[chosen]
    ridx_c = ridx_all[chosen]
    pid_c = pid_all[chosen].astype(np.int32)
    dr_c = dr_all[chosen]
    ist_c = ist_all[chosen]
    run_ids = [p.stem for p in paths]
    run_id_arr = np.array(run_ids, dtype=object)

    precs_dict: dict[str, Any] = {
        "prec_idx": pidx_c,
        "peak_rank": all_d["peak_rank"][chosen],
        "apex_scan_idx": all_d["apex_scan_idx"][chosen],
        "rt_apex": all_d["rt_apex"][chosen],
        "fwhm_scans": all_d["fwhm_scans"][chosen],
        "run_idx": ridx_c,
        "run_id": run_id_arr[ridx_c],
        "pair_id": pid_c,
        "decoy_rank": dr_c,
        "is_target": ist_c,
        "charge": library.charge[pidx_c],
        "irt": library.irt[pidx_c],
        "rt_z": out_rtz,
        "frag_med_ppm": all_d["frag_med_ppm"][chosen],
        "frag_mad_ppm": all_d["frag_mad_ppm"][chosen],
        "ms1_ppm": all_d["ms1_ppm"][chosen],
        "ms1_area": all_d["ms1_area"][chosen],
        "xic_area": all_d["xic_area"][chosen],
        "rank_score": all_d["rank_score"][chosen],
        "base_score": all_d["base_score"][chosen],
        "score": rescored,
    }
    for c in feat_list:
        if c not in precs_dict:
            precs_dict[c] = all_d[c][chosen]
    fa_c = all_d["frag_areas"][chosen]
    for fi in range(8):
        precs_dict[f"fa_{fi}"] = fa_c[:, fi]
    del all_d, X_base

    # Precursor-level Multi-Knockoff+ q-values (global across runs: best score per prec_idx, compete within pair_id)
    prec_q, _ = collapse_and_fdr(rescored, ist_c, pid_c.astype(np.int64), pidx_c.astype(np.int64), m)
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
    pep_q, pep_best_m = collapse_and_fdr(rescored, ist_c, orig_ids.astype(np.int64), pep_entity, m)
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
        rescored[pb_idx],
        ist_c[pb_idx],
        dr_c[pb_idx].astype(np.int32),
        orig_ids[pb_idx],
        off_p,
        ids_p_arr,
        all_prots,
        m,
    )
    proteins = pd.DataFrame(prot_rows)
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
        ptm_sites=pd.DataFrame(), protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _quantify_dia_proteins(precs: pd.DataFrame, run_ids: list[str], fdr: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    conf_m = (
        precs["is_target"].to_numpy(dtype=bool)
        & (precs["precursor_q"].to_numpy(dtype=np.float64) <= fdr)
        & (precs["protein_q"].to_numpy(dtype=np.float64) <= fdr)
    )
    if not conf_m.any():
        return pd.DataFrame(columns=run_ids), pd.DataFrame(columns=run_ids), {r: 0.0 for r in run_ids}
    n_runs = len(run_ids)
    conf_idx = np.flatnonzero(conf_m)
    fa_cols = [f"fa_{i}" for i in range(8)]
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
                F = np.zeros((n_runs, 8), dtype=np.float64)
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


def _empty_result(mode: str, run_meta_rows: list[dict[str, Any]], diag: dict[str, Any]) -> CupellaResult:
    diag = {"converged": True, "nan_count": 0, "inf_count": 0, "cap_hit": False, **diag}
    obs = pd.DataFrame(run_meta_rows).set_index("run_id") if run_meta_rows else pd.DataFrame()
    rids = list(obs.index)
    return CupellaResult(
        mode=mode, psms=pd.DataFrame(), peptides=pd.DataFrame(), proteins=pd.DataFrame(),
        ptm_sites=pd.DataFrame(), protein_matrix=pd.DataFrame(columns=rids), precursor_counts=pd.DataFrame(columns=rids),
        run_metadata=obs, diagnostics=diag,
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
    """Run zero-tuning, entrapment-calibrated DDA or DIA proteomics search and quantification.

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
