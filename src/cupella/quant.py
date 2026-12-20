"""Interference-robust MaxLFQ protein quantification and AnnData export."""

from __future__ import annotations

from collections import deque
import warnings
from typing import Any

import numpy as np
import pandas as pd


def _log2sumexp(vals: np.ndarray) -> float:
    """Overflow/underflow-safe log2(sum(2**vals)) for a non-empty finite 1D array."""
    m = float(np.max(vals))
    with np.errstate(under="ignore"):
        return m + float(np.log2(np.sum(np.power(2.0, vals - m))))


def maxlfq_rollup(log2_mat: np.ndarray) -> np.ndarray:
    """Exact MaxLFQ pairwise median log2-ratio least squares (Cox et al. MCP 2014).

    Parameters
    ----------
    log2_mat : (n_features, n_runs) float64 array
        Log2 precursor/peptide intensities; missing entries are NaN.

    Returns
    -------
    prof : (n_runs,) float64 array
        Estimated log2 protein abundance per run (NaN for runs with zero observed features).
        Each connected component is pinned to preserve the median/total raw intensity scale.
    """
    M = np.asarray(log2_mat, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] == 0:
        return np.array([], dtype=np.float64)
    n_feat, n_runs = M.shape
    prof = np.full(n_runs, np.nan, dtype=np.float64)
    if n_feat == 0:
        return prof

    obs = np.isfinite(M)
    has_any = obs.any(axis=0)
    if not has_any.any():
        return prof

    # Build weighted pairwise graph of median log2 ratios r_ij = median_f(M[f, i] - M[f, j])
    adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        if not has_any[i]:
            continue
        for j in range(i + 1, n_runs):
            if not has_any[j]:
                continue
            both = obs[:, i] & obs[:, j]
            cnt = int(both.sum())
            if cnt == 0:
                continue
            diffs = M[both, i] - M[both, j]
            r_ij = float(np.median(diffs))
            # Weight by sqrt(cnt) so abundant overlap dominates cleanly without ignoring singletons
            w_ij = float(np.sqrt(cnt))
            adj[i].append((j, r_ij, w_ij))
            adj[j].append((i, -r_ij, w_ij))

    # Solve per connected component: min sum w_ij (x_i - x_j - r_ij)^2 with sum(x) pinned
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not has_any[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        if k == 1:
            u = comp[0]
            prof[u] = _log2sumexp(M[obs[:, u], u])
            continue
        pos = {u: idx for idx, u in enumerate(comp)}
        L = np.zeros((k + 1, k), dtype=np.float64)
        rhs = np.zeros(k + 1, dtype=np.float64)
        for u in comp:
            iu = pos[u]
            for v, r_uv, w_uv in adj[u]:
                if v <= u:
                    continue
                iv = pos[v]
                L[iu, iu] += w_uv
                L[iv, iv] += w_uv
                L[iu, iv] -= w_uv
                L[iv, iu] -= w_uv
                rhs[iu] += w_uv * r_uv
                rhs[iv] -= w_uv * r_uv
        # Pin mean(x) = 0 cleanly via extra soft/exact constraint row
        L[k, :] = 1.0
        rhs[k] = 0.0
        x, _, _, _ = np.linalg.lstsq(L, rhs, rcond=None)
        # Preserve total raw intensity sum across runs in the component in log2 space
        comp_vals = np.concatenate([M[obs[:, u], u] for u in comp])
        shift = _log2sumexp(comp_vals) - _log2sumexp(x)
        for idx, u in enumerate(comp):
            prof[u] = float(x[idx] + shift)
    return prof


def _pairwise_median_shifts(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-iterative pairwise median log2-ratio least squares for (n_runs, n_frags) log2 matrix.

    Solves each connected run component directly (matching ``maxlfq_rollup``), avoiding
    alternating median-polish slow contraction or 2-cycle stalling under sparse chained dropout.
    """
    n_runs, _ = L.shape
    obs = np.isfinite(L)
    has_any = obs.any(axis=1)
    adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        if not has_any[i]:
            continue
        for j in range(i + 1, n_runs):
            if not has_any[j]:
                continue
            both = obs[i] & obs[j]
            cnt = int(both.sum())
            if cnt == 0:
                continue
            r_ij = float(np.median(L[i, both] - L[j, both]))
            w_ij = float(np.sqrt(cnt))
            adj[i].append((j, r_ij, w_ij))
            adj[j].append((i, -r_ij, w_ij))

    row_shift = np.full(n_runs, np.nan, dtype=np.float64)
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not has_any[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        if k == 1:
            row_shift[comp[0]] = 0.0
            continue
        pos = {u: idx for idx, u in enumerate(comp)}
        A = np.zeros((k + 1, k), dtype=np.float64)
        rhs = np.zeros(k + 1, dtype=np.float64)
        for u in comp:
            iu = pos[u]
            for v, r_uv, w_uv in adj[u]:
                if v <= u:
                    continue
                iv = pos[v]
                A[iu, iu] += w_uv
                A[iv, iv] += w_uv
                A[iu, iv] -= w_uv
                A[iv, iu] -= w_uv
                rhs[iu] += w_uv * r_uv
                rhs[iv] -= w_uv * r_uv
        A[k, :] = 1.0
        rhs[k] = 0.0
        x, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        x -= float(np.median(x))
        for idx, u in enumerate(comp):
            row_shift[u] = float(x[idx])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rs = np.where(np.isfinite(row_shift), row_shift, 0.0)
        col_med = np.nanmedian(L - rs[:, None], axis=0)
        row_med = np.nanmedian(L - col_med[None, :], axis=1)
    return col_med, row_med


def interference_weighted_precursor_quant(
    frag_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-run interference-robust precursor abundance from fragment-ion area matrix.

    Fragments observed in only one run are excluded from cross-run ratio estimation and
    component reference sums so a single-run interference-only fragment cannot inflate
    every run in its component or collapse residual MAD to zero. Consequently, absolute
    precursor scale reflects shared fragments (>= 2 runs) only, matching ratio-based
    downstream MaxLFQ protein rollup. Runs possessing only singleton fragments retain
    their raw observed sum (independently scaled, ``interf_score = 0``).

    Run offsets are initialized via non-iterative pairwise median log2-ratio least squares
    (matching ``maxlfq_rollup``; exact on cycle-consistent data and free of median-polish
    iteration caps or 2-cycle stalling under sparse chained dropout).

    Parameters
    ----------
    frag_areas : (n_runs, n_frags) float64 array (0 = missing/absent)

    Returns
    -------
    prec_int : (n_runs,) float64 precursor intensity (NaN where absent)
    interf_score : (n_runs,) float64 median excess residual (0 = clean)
    """
    F = np.asarray(frag_areas, dtype=np.float64)
    n_runs, n_frags = F.shape
    prec_int = np.full(n_runs, np.nan, dtype=np.float64)
    interf = np.zeros(n_runs, dtype=np.float64)
    if n_runs == 0 or n_frags == 0:
        return prec_int, interf
    pos = np.isfinite(F) & (F > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(pos, np.log2(np.where(pos, F, 1.0)), np.nan)
    if n_runs == 1:
        s = float(np.sum(F[0, pos[0]]))
        if s > 0.0:
            prec_int[0] = s
        return prec_int, interf

    # Restrict cross-run estimation to fragments observed in >= 2 runs so 1-run
    # interference-only fragments cannot inflate component reference sums or mask MAD.
    shared = pos.sum(axis=0) >= 2
    L_use = np.where(shared[None, :], L, np.nan)

    # Non-iterative pairwise median log2-ratio least squares (exact on chained dropout).
    col_med, row_med = _pairwise_median_shifts(L_use)
    resid = (L_use - col_med[None, :]) - row_med[:, None]
    # Interference inflates a single fragment in a single run (positive residual >> 0)
    abs_res = np.abs(resid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mad = float(np.nanmedian(abs_res))
    scale = max(0.25, 1.4826 * mad) if np.isfinite(mad) else 0.5
    # Huber/Cauchy continuous weight (stronger down-weighting on positive interference spikes)
    z = resid / scale
    w = np.where(np.isfinite(z), np.where(z > 0.0, 1.0 / (1.0 + z * z), 1.0 / (1.0 + 0.25 * z * z)), 0.0)

    # Pin each run to the consensus fragment sum of its connected fragment-co-occurrence
    # component so missing fragments in a subset of runs do not inject a scale-drop bias,
    # while disjoint fragment components remain independently scaled.
    obs_mat = np.isfinite(L_use) & (w > 0.0)
    parent = list(range(n_frags))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in range(n_runs):
        cols = np.flatnonzero(obs_mat[r])
        if cols.size > 1:
            r0 = _find(int(cols[0]))
            for c in cols[1:]:
                rc = _find(int(c))
                if rc != r0:
                    parent[rc] = r0

    comp_cols: dict[int, list[int]] = {}
    for f in range(n_frags):
        if np.isfinite(col_med[f]):
            comp_cols.setdefault(_find(f), []).append(f)
    comp_log2_ref = {
        root: _log2sumexp(col_med[cols])
        for root, cols in comp_cols.items()
    }

    for r in range(n_runs):
        valid = obs_mat[r]
        if valid.any():
            wr = w[r, valid]
            # Weighted geometric-ratio-consistent log2 intensity, rescaled to component consensus sum
            est_shift = float(np.sum(wr * (L_use[r, valid] - col_med[valid])) / np.sum(wr))
            first_col = int(np.flatnonzero(valid)[0])
            with np.errstate(over="ignore", under="ignore"):
                prec_int[r] = float(np.exp2(comp_log2_ref[_find(first_col)] + est_shift))
            interf[r] = float(np.median(np.maximum(0.0, resid[r, valid])))
        elif not np.isfinite(L_use[r]).any() and pos[r].any():
            # Fallback only for runs with zero shared (>=2-run) fragments
            prec_int[r] = float(np.sum(F[r, pos[r]]))
    return prec_int, interf


def delayed_normalize_runs(prot_log2: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pairwise median-ratio least-squares cross-run normalization (Cox et al. MCP 2014).

    Avoids singleton-zero and missing-subset bias when run completeness differs across conditions.
    """
    if prot_log2.empty or prot_log2.shape[1] <= 1:
        return prot_log2.copy(), {c: 0.0 for c in prot_log2.columns}
    M = prot_log2.to_numpy(dtype=np.float64)
    n_runs = M.shape[1]
    obs = np.isfinite(M)
    adj: list[list[tuple[int, float, float]]] = [[] for _ in range(n_runs)]
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            both = obs[:, i] & obs[:, j]
            cnt = int(both.sum())
            if cnt == 0:
                continue
            r_ij = float(np.median(M[both, i] - M[both, j]))
            w_ij = float(np.sqrt(cnt))
            adj[i].append((j, r_ij, w_ij))
            adj[j].append((i, -r_ij, w_ij))
    shifts = np.zeros(n_runs, dtype=np.float64)
    visited = np.zeros(n_runs, dtype=bool)
    for start in range(n_runs):
        if visited[start] or not adj[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        k = len(comp)
        pos = {u: idx for idx, u in enumerate(comp)}
        L = np.zeros((k + 1, k), dtype=np.float64)
        rhs = np.zeros(k + 1, dtype=np.float64)
        for u in comp:
            iu = pos[u]
            for v, r_uv, w_uv in adj[u]:
                if v <= u:
                    continue
                iv = pos[v]
                L[iu, iu] += w_uv
                L[iv, iv] += w_uv
                L[iu, iv] -= w_uv
                L[iv, iu] -= w_uv
                rhs[iu] += w_uv * r_uv
                rhs[iv] -= w_uv * r_uv
        L[k, :] = 1.0
        rhs[k] = 0.0
        x, _, _, _ = np.linalg.lstsq(L, rhs, rcond=None)
        x -= float(np.median(x))
        for idx, u in enumerate(comp):
            shifts[u] = float(x[idx])
    out = pd.DataFrame(M - shifts[None, :], index=prot_log2.index, columns=prot_log2.columns)
    return out, {c: float(s) for c, s in zip(prot_log2.columns, shifts.tolist())}


def build_anndata(
    prot_log2: pd.DataFrame,
    prot_counts: pd.DataFrame,
    prot_var: pd.DataFrame,
    run_obs: pd.DataFrame,
) -> Any:
    """Construct an AnnData (runs x protein_groups) compatible with Isocline and Ventris."""
    import anndata as ad

    # Align indices: obs = runs, var = protein_groups
    runs = list(prot_log2.columns)
    prots = list(prot_log2.index)
    X_log2 = prot_log2.T.to_numpy(dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        X_raw = np.where(np.isfinite(X_log2), np.power(2.0, X_log2), 0.0).astype(np.float32)
    X_cnt = prot_counts.reindex(index=prots, columns=runs).fillna(0).T.to_numpy(dtype=np.int32)
    X_det = np.isfinite(X_log2).astype(np.uint8)
    obs = run_obs.reindex(runs).copy()
    obs.index = obs.index.astype(str)
    var = prot_var.reindex(prots).copy()
    var.index = var.index.astype(str)
    adata = ad.AnnData(
        X=X_log2,
        obs=obs,
        var=var,
        layers={
            "raw_intensity": X_raw,
            "precursor_count": X_cnt,
            "is_detected": X_det,
        },
    )
    return adata
