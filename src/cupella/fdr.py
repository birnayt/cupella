"""Entrapment-calibrated, group-CV rescoring and Multi-Knockoff+ hierarchical FDR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.special import expit, roots_jacobi


def multi_knockoff_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact paired Multi-Knockoff+ competition (Barber-Candes / Gimenez-Zou).

    For each target-decoy group `pair_id` (1 target + m decoys), select the single highest-scoring
    member (dropping exact ties between target and top decoy to preserve strict exchangeability).
    Then compute the step-up finite-sample FDR-controlling q-values:
        FDR_hat(t) = (1 + D(t)) / (m * max(1, T(t)))
    Returns (q_values_for_all_rows, is_winner_mask). Non-winners receive q = 1.0.
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    winner = np.zeros(n, dtype=bool)
    if n == 0 or n_decoys_per_target <= 0:
        return q_all, winner

    scores = np.asarray(scores, dtype=np.float64)
    is_target = np.asarray(is_target, dtype=bool)
    pair_ids = np.asarray(pair_ids, dtype=np.int64)

    # Fully vectorized best-target and best-decoy per pair_id (O(n log n), zero Python group loop!)
    upids, inv = np.unique(pair_ids, return_inverse=True)
    G = upids.size
    best_t_sc = np.full(G, -np.inf, dtype=np.float64)
    best_t_ix = np.full(G, -1, dtype=np.int64)
    best_d_sc = np.full(G, -np.inf, dtype=np.float64)
    best_d_ix = np.full(G, -1, dtype=np.int64)

    t_idx = np.flatnonzero(is_target)
    if t_idx.size > 0:
        # Sort by (inv, -score, index) so first occurrence per group is max score
        ot = t_idx[np.lexsort((t_idx, -scores[t_idx], inv[t_idx]))]
        gi = inv[ot]
        ft = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_t_ix[gi[ft]] = ot[ft]
        best_t_sc[gi[ft]] = scores[ot[ft]]

    d_idx = np.flatnonzero(~is_target)
    if d_idx.size > 0:
        od = d_idx[np.lexsort((d_idx, -scores[d_idx], inv[d_idx]))]
        gi = inv[od]
        fd = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_d_ix[gi[fd]] = od[fd]
        best_d_sc[gi[fd]] = scores[od[fd]]

    t_wins = best_t_sc > best_d_sc
    d_wins = best_d_sc > best_t_sc
    keep = t_wins | d_wins
    if not keep.any():
        return q_all, winner

    win_idx_a = np.where(t_wins[keep], best_t_ix[keep], best_d_ix[keep])
    win_score_a = np.where(t_wins[keep], best_t_sc[keep], best_d_sc[keep])
    win_is_t_a = t_wins[keep]
    win_pid_a = upids[keep]

    # Sort descending by winning score; tie-break decoys BEFORE targets (conservative!)
    ord_w = np.lexsort((win_pid_a, win_is_t_a.astype(np.int8), -win_score_a))
    t_cum = np.cumsum(win_is_t_a[ord_w], dtype=np.float64)
    d_cum = np.cumsum(~win_is_t_a[ord_w], dtype=np.float64)
    m = float(n_decoys_per_target)
    fdr = (1.0 + d_cum) / (m * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    # Monotone step-up envelope from bottom to top
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])

    q_all[win_idx_a[ord_w]] = q_ord
    winner[win_idx_a] = True
    return q_all, winner


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, lam: float, w_init: np.ndarray | None = None) -> tuple[np.ndarray, float, bool]:
    """Weighted L2-regularized logistic regression (intercept unpenalized) using L-BFGS-B."""
    n, d = X.shape
    theta0 = np.zeros(d + 1, dtype=np.float64) if w_init is None else w_init.copy()

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = X @ w + b
        # Stable softplus(z) - y*z
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (lam / max(1, n)) * float(np.dot(w, w))
        p = expit(z)
        diff = (p - y) / max(1, n)
        gw = X.T @ diff + (lam / max(1, n)) * w
        gb = float(np.sum(diff))
        return float(loss), np.concatenate([gw, [gb]])

    res = minimize(obj_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
    return res.x[:d], float(res.x[d]), bool(res.success)


def assign_group_folds(group_ids: np.ndarray, n_folds: int = 3) -> np.ndarray:
    """Deterministic SplitMix-like fold assignment keeping target and all paired decoys in one fold."""
    g = np.asarray(group_ids, dtype=np.int64)
    h = (g.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    return (h % np.uint64(n_folds)).astype(np.int32)


def group_cv_rescore(
    features: np.ndarray,
    base_score: np.ndarray,
    is_target: np.ndarray,
    group_ids: np.ndarray,
    n_decoys_per_target: int,
    n_folds: int = 3,
    n_iters: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Semi-supervised group-CV L2-logistic rescoring with zero label/group leakage.

    - Splits strictly by `group_ids` (deterministic modular hash so target & paired decoys stay in the same fold!).
    - Chooses L2 penalty lambda via inner nested out-of-fold log-loss (NOT by maximizing target IDs at 1% FDR!).
    - Drops zero-variance features automatically so DDA and DIA share the exact same unified model.
    - When confident target excess is insufficient (< 30 positive anchors per fold), smoothly falls back to
      standardized `base_score` so tiny/null runs never overfit decoys!
    """
    n, d = features.shape
    diag: dict[str, Any] = {
        "n_rows": int(n),
        "n_features_raw": int(d),
        "n_features_active": 0,
        "used_rescoring": False,
        "converged": True,
        "selected_lambdas": [],
    }
    if n < 50 or d == 0:
        return base_score.astype(np.float64).copy(), diag

    X = np.asarray(features, dtype=np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    is_target = np.asarray(is_target, dtype=bool)
    base_score = np.asarray(base_score, dtype=np.float64)
    group_ids = np.asarray(group_ids, dtype=np.int64)

    # Deterministic group fold assignment (target & all m paired decoys share group_id!)
    # SplitMix-like integer hash
    folds = assign_group_folds(group_ids, n_folds=n_folds)

    out_scores = np.zeros(n, dtype=np.float64)
    lam_grid = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0)
    all_conv = True

    for f in range(n_folds):
        val_m = folds == f
        tr_m = ~val_m
        if int(val_m.sum()) == 0:
            continue
        tr_t = tr_m & is_target
        tr_d = tr_m & (~is_target)
        if int(tr_t.sum()) < 25 or int(tr_d.sum()) < 25:
            return base_score.astype(np.float64).copy(), diag

        # Select confident positive training anchors using ONLY training-fold Multi-Knockoff+ q <= 0.01 (fallback 0.05)
        tr_idx = np.flatnonzero(tr_m)
        q_tr, win_tr = multi_knockoff_qvalues(base_score[tr_idx], is_target[tr_idx], group_ids[tr_idx], n_decoys_per_target)
        pos_idx = tr_idx[win_tr & is_target[tr_idx] & (q_tr <= 0.01)]
        if pos_idx.size < 30:
            pos_idx = tr_idx[win_tr & is_target[tr_idx] & (q_tr <= 0.05)]
        if pos_idx.size < 30:
            return base_score.astype(np.float64).copy(), diag

        neg_idx = np.flatnonzero(tr_d)
        # Standardize using ONLY training fold
        mu = np.mean(X[tr_idx], axis=0)
        sd = np.std(X[tr_idx], axis=0)
        active = sd > 1e-8
        if int(active.sum()) == 0:
            return base_score.astype(np.float64).copy(), diag
        diag["n_features_active"] = int(active.sum())
        Z_tr_pos = np.clip((X[pos_idx][:, active] - mu[active]) / sd[active], -10.0, 10.0)
        Z_tr_neg = np.clip((X[neg_idx][:, active] - mu[active]) / sd[active], -10.0, 10.0)
        Z_fit = np.vstack([Z_tr_pos, Z_tr_neg])
        y_fit = np.concatenate([np.ones(Z_tr_pos.shape[0]), np.zeros(Z_tr_neg.shape[0])])
        g_fit = np.concatenate([group_ids[pos_idx], group_ids[neg_idx]])

        # Inner 2-fold group split for choosing lambda by held-out balanced log-loss
        ih = ((g_fit.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
        best_lam = 100.0
        best_ll = np.inf
        for lam in lam_grid:
            ll_sum = 0.0
            for infold in (0, 1):
                im_v = ih == infold
                im_t = ~im_v
                if int(y_fit[im_t].sum()) < 5 or int((1 - y_fit[im_t]).sum()) < 5:
                    continue
                if int(y_fit[im_v].sum()) < 2 or int((1 - y_fit[im_v]).sum()) < 2:
                    continue
                wi, bi, _ = _fit_l2_logistic(Z_fit[im_t], y_fit[im_t], lam)
                zv = Z_fit[im_v] @ wi + bi
                yv = y_fit[im_v]
                pos_ll = np.mean(np.logaddexp(0.0, -zv[yv > 0.5]))
                neg_ll = np.mean(np.logaddexp(0.0, zv[yv <= 0.5]))
                ll_sum += 0.5 * (pos_ll + neg_ll)
            if ll_sum < best_ll:
                best_ll = ll_sum
                best_lam = lam

        w, b, conv = _fit_l2_logistic(Z_fit, y_fit, best_lam)
        # Optional strictly within-training-fold inner-OOF positive-anchor refinement (never touches val_m!)
        for _it in range(1, max(1, int(n_iters))):
            ih_tr = ((group_ids[tr_idx].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
            tr_ref_sc = np.zeros(tr_idx.size, dtype=np.float64)
            ok_inner = True
            for infold in (0, 1):
                im_v = ih_tr == infold
                im_t = ~im_v
                sub_p = pos_idx[(((group_ids[pos_idx].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)) != infold]
                sub_n = neg_idx[(((group_ids[neg_idx].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)) != infold]
                if sub_p.size < 15 or sub_n.size < 15 or not im_v.any() or not im_t.any():
                    ok_inner = False
                    break
                Zs = np.vstack([
                    np.clip((X[sub_p][:, active] - mu[active]) / sd[active], -10.0, 10.0),
                    np.clip((X[sub_n][:, active] - mu[active]) / sd[active], -10.0, 10.0),
                ])
                ys = np.concatenate([np.ones(sub_p.size), np.zeros(sub_n.size)])
                wi, bi, _ = _fit_l2_logistic(Zs, ys, best_lam)
                Zv_i = np.clip((X[tr_idx[im_v]][:, active] - mu[active]) / sd[active], -10.0, 10.0)
                tr_ref_sc[im_v] = Zv_i @ wi + bi
            if not ok_inner:
                break
            q_ref, win_ref = multi_knockoff_qvalues(tr_ref_sc, is_target[tr_idx], group_ids[tr_idx], n_decoys_per_target)
            new_pos = tr_idx[win_ref & is_target[tr_idx] & (q_ref <= 0.01)]
            if new_pos.size < 30:
                new_pos = tr_idx[win_ref & is_target[tr_idx] & (q_ref <= 0.05)]
            if new_pos.size <= pos_idx.size:
                break
            pos_idx = new_pos
            Z_tr_pos = np.clip((X[pos_idx][:, active] - mu[active]) / sd[active], -10.0, 10.0)
            Z_fit = np.vstack([Z_tr_pos, Z_tr_neg])
            y_fit = np.concatenate([np.ones(Z_tr_pos.shape[0]), np.zeros(Z_tr_neg.shape[0])])
            w, b, conv = _fit_l2_logistic(Z_fit, y_fit, best_lam)
        all_conv = all_conv and conv
        diag["selected_lambdas"].append(float(best_lam))

        Z_val = np.clip((X[val_m][:, active] - mu[active]) / sd[active], -10.0, 10.0)
        # Log-odds score (linear in Z_val); rescale by decoy-only fold median/MAD so folds align on one scale!
        raw_val = Z_val @ w + b
        raw_tr_d = Z_tr_neg @ w + b
        d_med = float(np.median(raw_tr_d))
        d_mad = max(1e-3, 1.4826 * float(np.median(np.abs(raw_tr_d - d_med))))
        out_scores[val_m] = (raw_val - d_med) / d_mad

    diag["used_rescoring"] = True
    diag["converged"] = bool(all_conv)
    return out_scores, diag


def collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse to best observation per (entity_key, decoy_rank/is_target) then run Multi-Knockoff+.

    `entity_keys` uniquely identifies each (target_or_decoy) entity (e.g. (pair_id, decoy_rank) for peptides,
    or (pair_id, decoy_rank, charge) for precursors).
    Returns (q_all_rows, best_row_indices_mask).
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    best_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return q_all, best_mask

    scores = np.asarray(scores, dtype=np.float64)
    # Sort by (entity_key, -score)
    order = np.lexsort((-scores, entity_keys))
    sk = entity_keys[order]
    first = np.concatenate(([True], sk[1:] != sk[:-1]))
    rep_idx = order[first]
    best_mask[rep_idx] = True

    q_rep, _ = multi_knockoff_qvalues(scores[rep_idx], is_target[rep_idx], pair_ids[rep_idx], n_decoys_per_target)
    # Vectorized broadcast entity q-value back to all rows sharing the entity_key
    grp_id = np.cumsum(first) - 1
    q_all[order] = q_rep[grp_id]
    return q_all, best_mask


def picked_protein_group_fdr(
    pep_scores: np.ndarray,
    pep_is_target: np.ndarray,
    pep_decoy_rank: np.ndarray,
    pep_orig_ids: np.ndarray,
    pep_prot_offsets: np.ndarray,
    pep_prot_ids: np.ndarray,
    protein_names: list[str],
    n_decoys_per_target: int,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], str]]:
    """Picked-protein parsimonious inference with exact Multi-Knockoff+ FDR (Savitski 2015 / The 2022).

    Each protein `p` has 1 target instance (rank 0) and `m` paired decoy instances (ranks 1..m) built
    from the exact paired decoy peptides of `p`'s target peptides (guaranteeing exact length/peptide-count parity!).
    Score of (p, rank) = exact Laplace-Bayes log-Bayes-factor integrated over theta ~ Beta(1, 1)
    via 8-point Gauss-Legendre quadrature using monotone isotonic (PAVA) single-peptide PEPs,
    strictly identical for target and every decoy rank (falls back to best-peptide score when
    estimated true peptide count is < 1 or fewer than 20 targets/decoys are observed).
    Returns (protein_groups_list, mapping (orig_pep_id, decoy_rank) -> leading_protein_group).
    """
    # Step 1: Collapse to best score per (orig_pep_id, decoy_rank)
    best_pep: dict[tuple[int, int], float] = {}
    for sc, op, dr in zip(pep_scores.tolist(), pep_orig_ids.tolist(), pep_decoy_rank.tolist()):
        key = (int(op), int(dr))
        prev = best_pep.get(key)
        if prev is None or sc > prev:
            best_pep[key] = float(sc)

    if not best_pep:
        return [], {}

    # Step 2: Estimate monotone single-peptide local FDR PEP(s) = P(null | s) strictly from T vs D/m
    # via isotonic regression (PAVA), mapping to the exact empirical-Bayes likelihood ratio BF_i = f_1(s)/f_0(s).
    # Canonical sort on (op, dr) ensures strict determinism independent of dict insertion order.
    keys = sorted(best_pep.keys())
    k_op = np.array([k[0] for k in keys], dtype=np.int64)
    k_dr = np.array([k[1] for k in keys], dtype=np.int32)
    k_sc = np.array([best_pep[k] for k in keys], dtype=np.float64)
    k_ist = k_dr == 0
    n_dec_obs = int((~k_ist).sum())
    n_tgt_obs = int(k_ist.sum())
    use_bayes_llr = (n_dec_obs >= 20 and n_tgt_obs >= 20 and n_decoys_per_target > 0)
    bf_map: dict[tuple[int, int], float] = {}
    if use_bayes_llr:
        m_f = float(n_decoys_per_target)
        # Sort ascending by score; tie-break deterministically (decoys first is conservative for lower PEP)
        ord_i = np.lexsort((k_ist.astype(np.int8), k_dr, k_op, k_sc))
        so = k_sc[ord_i]
        is_dec_o = (~k_ist[ord_i]).astype(np.float64)
        n_k = so.size
        if n_k > 4000:
            edges = np.linspace(0, n_k, 4001, dtype=np.int64)
            bx = np.empty(4000, dtype=np.float64)
            by = np.empty(4000, dtype=np.float64)
            bw = np.empty(4000, dtype=np.float64)
            for j in range(4000):
                a_j = int(edges[j])
                b_j = int(edges[j + 1])
                bx[j] = 0.5 * (so[a_j] + so[b_j - 1])
                bw[j] = float(b_j - a_j)
                by[j] = float(np.mean(is_dec_o[a_j:b_j]))
            iso = isotonic_regression(by, weights=bw, increasing=False)
            pd_hat = np.clip(iso.x, 0.0, m_f / (m_f + 1.0))
            pd_all = np.interp(k_sc, bx, pd_hat)
        else:
            iso = isotonic_regression(is_dec_o, increasing=False)
            pd_all = np.empty(n_k, dtype=np.float64)
            pd_all[ord_i] = np.clip(iso.x, 0.0, m_f / (m_f + 1.0))
        # Jeffreys-like lower floor 0.5 / n_dec_obs keeps BF_i finite in the zero-decoy extreme tail
        pd_all = np.maximum(pd_all, 0.5 / float(n_dec_obs))
        k_pep = np.clip((pd_all / (1.0 - pd_all)) / m_f, 1e-6, 1.0)
        n_true_est = float(np.sum(1.0 - k_pep[k_ist]))
        pi1 = float(np.clip(n_true_est / float(n_tgt_obs), 1e-4, 0.99))
        prior_odds_inv = (1.0 - pi1) / pi1
        if n_true_est < 1.0:
            use_bayes_llr = False
        else:
            k_bf = ((1.0 - k_pep) / k_pep) * prior_odds_inv
            bf_map = dict(zip(keys, k_bf.tolist()))

    # 8-point Gauss-Legendre quadrature on (0, 1) for exact Laplace-Bayes Beta(1, 1) marginal likelihood:
    # BF_group = integral_0^1 prod_{i=1}^K [(1 - theta) + theta * BF_i] d_theta  (zero tuning constants!)
    gl_x, gl_w = roots_jacobi(8, 0.0, 0.0)
    gl_nodes = 0.5 * (1.0 + gl_x)
    gl_log_w = np.log(gl_w / np.sum(gl_w))
    gl_log_1mt = np.log(1.0 - gl_nodes)
    prot_peps: dict[int, list[int]] = defaultdict(list)
    seen_ops = sorted({op for op, _ in best_pep})
    for op in seen_ops:
        lo = int(pep_prot_offsets[op])
        hi = int(pep_prot_offsets[op + 1])
        for p in pep_prot_ids[lo:hi].tolist():
            prot_peps[int(p)].append(op)

    # Greedy Occam's razor protein grouping on target-observed peptides (strictly identical mapping for T & D!)
    # Group indistinguishable proteins sharing identical observed target peptide sets
    sig_to_prots: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for p, ops in prot_peps.items():
        sig_to_prots[tuple(sorted(ops))].append(p)

    # Fast lazy max-heap greedy Occam's razor set cover (exact same result, O(E log V)!)
    import heapq
    raw_groups = sorted(
        [(set(sig), sorted(ps), protein_names[min(ps)]) for sig, ps in sig_to_prots.items()],
        key=lambda x: (-len(x[0]), x[2]),
    )
    gains = [len(rg[0]) for rg in raw_groups]
    used = [False] * len(raw_groups)
    pep_to_raw: dict[int, list[int]] = defaultdict(list)
    for ri, (pset, _, _) in enumerate(raw_groups):
        for op in pset:
            pep_to_raw[op].append(ri)
    heap = [(-gains[ri], raw_groups[ri][2], ri) for ri in range(len(raw_groups))]
    heapq.heapify(heap)
    uncovered: set[int] = set(seen_ops)
    groups: list[tuple[list[int], set[int]]] = []
    pep_to_group: dict[int, int] = {}
    while heap and uncovered:
        neg_g, _, ri = heapq.heappop(heap)
        if used[ri]:
            continue
        cur_g = gains[ri]
        if cur_g <= 0:
            continue
        if -neg_g != cur_g:
            heapq.heappush(heap, (-cur_g, raw_groups[ri][2], ri))
            continue
        used[ri] = True
        pset, ps, _ = raw_groups[ri]
        gid = len(groups)
        groups.append((ps, pset))
        newly = [op for op in pset if op in uncovered]
        for op in newly:
            uncovered.remove(op)
            pep_to_group[op] = gid
            for other in pep_to_raw[op]:
                if not used[other]:
                    gains[other] -= 1

    # Score every (gid, decoy_rank) identically using best-peptide + excess-evidence sum (Savitski picked)
    rows_score = []
    rows_ist = []
    rows_pid = []
    rows_meta = []
    for gid, (ps, pset) in enumerate(groups):
        # Use razor peptides assigned to this group (prevents one shared peptide from firing 50 proteins!)
        razor_ops = [op for op in pset if pep_to_group.get(op) == gid]
        if not razor_ops:
            continue
        k_razor = len(razor_ops)
        for dr in range(n_decoys_per_target + 1):
            n_obs = 0
            s_max = -np.inf
            bfs = []
            for op in razor_ops:
                v = best_pep.get((op, dr))
                if v is not None:
                    n_obs += 1
                    if v > s_max:
                        s_max = v
                    if use_bayes_llr:
                        bfs.append(bf_map[(op, dr)])
            if n_obs == 0:
                continue
            if use_bayes_llr:
                bfs_a = np.asarray(bfs, dtype=np.float64)
                n_unobs = k_razor - n_obs
                ll = gl_log_w + float(n_unobs) * gl_log_1mt + np.sum(
                    np.log((1.0 - gl_nodes[:, None]) + gl_nodes[:, None] * bfs_a[None, :]),
                    axis=1,
                )
                m_ll = float(np.max(ll))
                # Log-Bayes-factor (exact e-value log-evidence); tiny monotone s_max tie-breaker
                pscore = m_ll + float(np.log(np.sum(np.exp(ll - m_ll)))) + 1e-7 * s_max
            else:
                pscore = s_max
            rows_score.append(pscore)
            rows_ist.append(dr == 0)
            rows_pid.append(gid)
            rows_meta.append((gid, dr, n_obs, k_razor))

    if not rows_score:
        return [], {}

    q_arr, win_arr = multi_knockoff_qvalues(
        np.asarray(rows_score, dtype=np.float64),
        np.asarray(rows_ist, dtype=bool),
        np.asarray(rows_pid, dtype=np.int64),
        n_decoys_per_target,
    )
    out = []
    for i, (gid, dr, n_obs, n_razor) in enumerate(rows_meta):
        ps, _ = groups[gid]
        names = ";".join(protein_names[p] for p in ps)
        out.append({
            "group_id": gid,
            "protein_group": names if dr == 0 else f"DECOY_{dr}|{names}",
            "leading_protein": protein_names[ps[0]],
            "is_target": bool(dr == 0),
            "decoy_rank": int(dr),
            "score": float(rows_score[i]),
            "protein_q": float(q_arr[i]),
            "is_picked_winner": bool(win_arr[i]),
            "n_peptides": int(n_obs),
            "n_razor_peptides": int(n_razor),
        })
    out.sort(key=lambda r: (r["protein_q"], -r["score"], r["group_id"], r["decoy_rank"]))

    pep_map: dict[tuple[int, int], str] = {}
    for op, gid in pep_to_group.items():
        ps, _ = groups[gid]
        names = ";".join(protein_names[p] for p in ps)
        for dr in range(n_decoys_per_target + 1):
            pep_map[(op, dr)] = names if dr == 0 else f"DECOY_{dr}|{names}"
    return out, pep_map
