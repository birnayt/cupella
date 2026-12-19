"""Probabilistic PTM site localization and temperature-calibrated global FLR."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

# Theoretical inverse-temperature prior center: complementary b/y pairs yield ~2x ion redundancy (beta0 = 0.5).
_BETA_PRIOR_CENTER = 0.5
_BETA_PRIOR_LOG_SD = 0.6


def isomer_posteriors(
    ll_scores: np.ndarray,
    isomer_sites: list[list[int]],
    beta: float = 1.0,
) -> tuple[np.ndarray, dict[int, float]]:
    """Compute overflow-safe isomer posterior P(c | X) and per-site marginal localization probability."""
    ll = np.asarray(ll_scores, dtype=np.float64)
    if ll.size == 0:
        return np.array([], dtype=np.float64), {}
    scaled = beta * ll
    log_z = float(logsumexp(scaled))
    post = np.exp(scaled - log_z)
    site_prob: dict[int, float] = {}
    for p, sites in zip(post.tolist(), isomer_sites):
        for s in sites:
            site_prob[int(s)] = site_prob.get(int(s), 0.0) + float(p)
    return post, site_prob


def calibrate_inverse_temperature_from_pala(
    isomer_records: list[dict[str, Any]],
) -> float:
    """Calibrate scalar inverse-temperature beta > 0 strictly from impossible pAla decoy sites.

    Minimizes the regularized tie-invariant marginal negative log-likelihood of placing the true modification
    on a chemically valid S/T/Y isomer rather than a decoy pAla isomer:
        L(beta) = -sum_i [logsumexp_{c not in A_i}(beta * ll_ic) - logsumexp_c(beta * ll_ic)]
                  + (log(beta) - log(beta_0))^2 / (2 * tau^2)
    Strictly invariant to exact score ties (constant in beta on tied isomers) and smoothly bounded
    by a weak log-normal prior when few or zero pAla wins occur in a small run.
    """
    if not isomer_records:
        return _BETA_PRIOR_CENTER
    valid: list[tuple[np.ndarray, np.ndarray]] = []
    for r in isomer_records:
        am = np.asarray(r.get("is_ala_isomer", []), dtype=bool)
        if am.size >= 2 and bool(am.any()) and bool((~am).any()):
            ll = np.asarray(r["ll"], dtype=np.float64)
            if ll.size == am.size and np.all(np.isfinite(ll)):
                valid.append((ll, am))
    if not valid:
        return _BETA_PRIOR_CENTER

    log_b0 = math.log(_BETA_PRIOR_CENTER)
    inv_2tau2 = 0.5 / (_BETA_PRIOR_LOG_SD * _BETA_PRIOR_LOG_SD)

    def calib_loss(log_beta: float) -> float:
        beta = math.exp(log_beta)
        nll = 0.0
        for ll, am in valid:
            sc = beta * ll
            nll -= float(logsumexp(sc[~am]) - logsumexp(sc))
        diff = log_beta - log_b0
        return float(nll + inv_2tau2 * diff * diff)

    res = minimize_scalar(calib_loss, bounds=(math.log(0.02), math.log(1.0)), method="bounded")
    return float(math.exp(res.x)) if res.success else _BETA_PRIOR_CENTER


def compute_global_flr(site_probs: np.ndarray) -> np.ndarray:
    """Cumulative mean local FLR = (1/k) * sum_{i<=k} (1 - p_i) sorted descending by p_i."""
    p = np.clip(np.asarray(site_probs, dtype=np.float64), 0.0, 1.0)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    ord_idx = np.argsort(-p, kind="mergesort")
    lflr = 1.0 - p[ord_idx]
    gflr_ord = np.cumsum(lflr) / np.arange(1, n + 1, dtype=np.float64)
    gflr_ord = np.minimum(1.0, np.minimum.accumulate(gflr_ord[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = gflr_ord
    return out


def score_phospho_psms_raw(
    ext: Any,
    run: Any,
    psms: list[dict[str, Any]],
    frag_tol_ppm: float,
    frag_tol_da: float,
    frag_shift_ppm: float,
    frag_shift_da: float,
    include_pala_decoy: bool = False,
    static_carbam_c: bool = True,
    model_psms: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Score positional isomer log-Bayes-factors for one run without retaining spectrum arrays.

    Fits the conditional-on-active-slot fragmentation model strictly from non-site-determining
    fragments of `model_psms` (confident target anchors, sorted deterministically for exact
    thread and database-order invariance).
    """
    if not psms:
        return []
    anchors = model_psms if model_psms is not None else [r for r in psms if r.get("is_target", True)]
    anchors_sorted = sorted(
        anchors,
        key=lambda r: (str(r.get("run_id", "")), int(r.get("scan_num", 0)), int(r["spec_idx"]), str(r["sequence"])),
    )
    if anchors_sorted:
        frag_model = ext.estimate_ptm_frag_model(
            run,
            [int(r["spec_idx"]) for r in anchors_sorted],
            [str(r["sequence"]) for r in anchors_sorted],
            [int(r.get("charge", 2)) for r in anchors_sorted],
            [int(r.get("k_phospho", 1)) for r in anchors_sorted],
            [[int(x) for x in r.get("fixed_var_pos", [])] for r in anchors_sorted],
            [[float(x) for x in r.get("fixed_var_mass", [])] for r in anchors_sorted],
            79.96633089,
            float(frag_tol_ppm),
            float(frag_tol_da),
            float(frag_shift_ppm),
            float(frag_shift_da),
            bool(static_carbam_c),
        )
    else:
        frag_model = ext.PtmFragModel()

    raw_records: list[dict[str, Any]] = []
    for row in psms:
        seq = str(row["sequence"])
        k = int(row.get("k_phospho", 1))
        if k <= 0:
            continue
        sites = [i for i, c in enumerate(seq) if c in ("S", "T", "Y") or (include_pala_decoy and c == "A")]
        if len(sites) < k:
            continue
        scores = ext.score_ptm_isomers_bayes(
            run,
            int(row["spec_idx"]),
            seq,
            sites,
            k,
            79.96633089,
            True,
            int(row.get("charge", 2)),
            float(frag_tol_ppm),
            float(frag_tol_da),
            float(frag_shift_ppm),
            float(frag_shift_da),
            bool(static_carbam_c),
            [int(x) for x in row.get("fixed_var_pos", [])],
            [float(x) for x in row.get("fixed_var_mass", [])],
            frag_model,
        )
        if not scores:
            continue
        ll = np.array([float(s["ll_site_det"]) for s in scores], dtype=np.float64)
        isomer_sites = [[int(x) for x in s["sites"]] for s in scores]
        is_ala = [any(seq[x] == "A" for x in st) for st in isomer_sites]
        raw_records.append({
            "row": dict(row),
            "scores": scores,
            "ll": ll,
            "isomer_sites": isomer_sites,
            "is_ala_isomer": is_ala,
        })
    return raw_records


def finalize_phospho_localization(
    raw_records: list[dict[str, Any]],
    fdr: float = 0.01,
    flr: float = 0.01,
) -> tuple[list[dict[str, Any]], float]:
    """Calibrate beta strictly on confident target PSMs and compute non-diluted global FLR."""
    if not raw_records:
        return [], 1.0

    # Deterministic order guarantees identical floating-point summation across threads and DB orders
    ordered = sorted(
        raw_records,
        key=lambda rec: (
            str(rec["row"].get("run_id", "")),
            int(rec["row"].get("scan_num", 0)),
            int(rec["row"].get("spec_idx", 0)),
            str(rec["row"].get("sequence", "")),
            int(rec["row"].get("decoy_rank", 0)),
        ),
    )

    q_cal = max(1e-6, float(fdr))
    cal_pool = [
        r for r in ordered
        if bool(r["row"].get("is_target", True)) and float(r["row"].get("spectrum_q", 0.0)) <= q_cal
    ]
    if len(cal_pool) < 20:
        cal_pool = [
            r for r in ordered
            if bool(r["row"].get("is_target", True)) and float(r["row"].get("spectrum_q", 0.0)) <= max(q_cal, 0.05)
        ]
    if len(cal_pool) < 10:
        cal_pool = [r for r in ordered if bool(r["row"].get("is_target", True))]

    beta = calibrate_inverse_temperature_from_pala(cal_pool)
    out: list[dict[str, Any]] = []
    q_eval = max(q_cal, 0.05)
    ambig_idx: list[int] = []
    ambig_probs: list[float] = []

    for rec in ordered:
        post, site_prob = isomer_posteriors(rec["ll"], rec["isomer_sites"], beta=beta)
        best_i = int(np.argmax(post))
        best_sites_0 = rec["isomer_sites"][best_i]
        best_sites_1 = [s + 1 for s in best_sites_0]
        seq = str(rec["row"]["sequence"])
        best_p = float(post[best_i])
        second_p = float(np.sort(post)[-2]) if post.size >= 2 else 0.0
        ll_s = np.sort(rec["ll"])
        delta_ll = float(ll_s[-1] - ll_s[-2]) if ll_s.size >= 2 else float(ll_s[-1])
        is_pala = any(seq[s] == "A" for s in best_sites_0)
        is_tgt = bool(rec["row"].get("is_target", True))
        spec_q = float(rec["row"].get("spectrum_q", 0.0))
        entry = dict(rec["row"])
        entry.update({
            "localized_sites_1based": best_sites_1,
            "localized_residues": "".join(seq[s] for s in best_sites_0),
            "site_prob": best_p,
            "min_residue_prob": float(min(site_prob[s] for s in best_sites_0)),
            "delta_ll": delta_ll,
            "delta_prob": best_p - second_p,
            "n_isomers": int(post.size),
            "n_det_matched": int(rec["scores"][best_i]["n_det_matched"]),
            "n_det_total": int(rec["scores"][best_i]["n_det_total"]),
            "is_pala_decoy": bool(is_pala),
            "lflr": 1.0 - best_p,
            "beta": float(beta),
            "global_flr": 1.0,
            "passes_flr": False,
        })
        if is_tgt and (not is_pala) and spec_q <= q_eval:
            if post.size == 1:
                entry["global_flr"] = float(spec_q)
            else:
                ambig_idx.append(len(out))
                ambig_probs.append(best_p)
        out.append(entry)

    if ambig_idx:
        gflr = compute_global_flr(np.asarray(ambig_probs, dtype=np.float64))
        for idx, g in zip(ambig_idx, gflr.tolist()):
            # Floor: a localized site cannot have lower error than its parent PSM q-value
            out[idx]["global_flr"] = float(max(g, float(out[idx].get("spectrum_q", 0.0))))
    for row in out:
        row["passes_flr"] = bool(row.get("is_target", False) and (not row.get("is_pala_decoy", False)) and float(row["global_flr"]) <= flr)
    return out, float(beta)


def localize_phospho_psms(
    ext: Any,
    run: Any,
    psms: list[dict[str, Any]],
    frag_tol_ppm: float,
    frag_tol_da: float,
    frag_shift_ppm: float,
    frag_shift_da: float,
    include_pala_decoy: bool = False,
    static_carbam_c: bool = True,
    fdr: float = 0.01,
) -> tuple[list[dict[str, Any]], float]:
    """Localize phosphorylation sites on a list of modified PSM dicts using active-slot Bayes scoring."""
    raw = score_phospho_psms_raw(
        ext, run, psms, frag_tol_ppm, frag_tol_da, frag_shift_ppm, frag_shift_da,
        include_pala_decoy=include_pala_decoy, static_carbam_c=static_carbam_c,
    )
    return finalize_phospho_localization(raw, fdr=fdr)
