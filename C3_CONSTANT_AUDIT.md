# CUPELLA 0.3.0 — Constant-Cliff Audit (`C3`)

CUPELLA exposes zero user-facing tuning knobs, though it is not literally constant-free. Below are the full AST/C++ literal inventory and `0.5x / 2x` perturbation sweeps covering 36 key algorithmic constants (out of 933 Python and 1457 C++20 inline literals) on `src_sha256 = 9aebfd73fabbac778d1138ea9aabf2b206706c1bbceaa500e0d51c7cb138093d`.

## 1. Literal Inventory Summary

- **Python named constants:** 17
- **Python non-trivial inline literals:** 933
- **C++20 `constexpr` constants:** 90
- **C++20 non-trivial inline literals:** 1457
- **Open constants remaining:** **10** (**4** `CLIFF/HEURISTIC`: `ms2_rho_ref`, `ms2_rho_mult` ceiling, `pre_tol` multiplier, `rt_w_coel`; plus **6** swept hand-set seed-path constants: `rt_w_rank`, `rt_clip`, `n_anch_thr`, `n_pos_thr`, `n_min_pos`, `n_min_neg`).

## 2. Replaced Constants (With Small-Sample Fallbacks)

- **Sinkhorn affinity scales `tau_m`, `tau_w`:** Derived as mean `m`-th nearest safe-neighbor distance across 20 amino acids (15.46 Da for `m = 3`).
- **Library fragment `m/z` slack:** Tightened from ±1.0 Da to floating-point guard ±1e-4 Da.
- **`_BETA_PRIOR_CENTER` (0.5) & `_BETA_PRIOR_LOG_SD` (0.6) (`src/cupella/ptm.py:105`):** Replaced by the Godambe composite-likelihood sandwich estimator over active non-site-determining backbone cuts (`0.5` / `0.6` remain as a small-sample fallback when fewer than 10 anchor PSMs carry non-site-determining cuts).
- **`HGB max_iter` (200) (`src/cupella/engine.py:1779`):** Replaced by deterministic I/L-grouped paired-SE (`2.0 * SE`) inner early stopping with full outer-fold refit (`200` remains as a small-sample fallback when inner split is below 20/50/50). The upper limit of 600 trees is a **binding runtime ceiling** on deep DIA (selected in 8/9 folds across Mouse [600,600,600], HeLa 2h [600,600,600], and SWATH [600,500,600]; HeLa 0.5h 6-frag sweep: 300 -> 28,581/136 [247 s], 600 -> 28,694/122 [281 s], 1,200 -> 28,775/118 [465 s] — flat 0.4% outcome, non-flat runtime).

## 3. Master Classification Table (10 Open Constants: 4 Cliffs + 6 Seed-Path)

Reference 0.3.0 1x baselines: DDA 2 fmol 8,644/38 PSMs, DIA *E. coli* 6-frag 9,713/112 precs (PG 1,512/37), SWATH Kidney 10,174/88 precs (PG 1,803/19).

| Constant / Rule | Location | Value | Perturbation sweep (`0.5x / 1x / 2x` or ablation) | Class | Status / Note |
|---|---|---|---|---|---|
| `ms2_rho_ref` | `src/cupella/engine.py:2415` | 2.5e5 | Clip-saturated on *E. coli*; active on HeLa (mult 5.4..6.9) | `CLIFF/HEURISTIC` | **OPEN (1/10)** — needs C++ XIC density |
| `ms2_rho_mult` ceil | `src/cupella/engine.py:2415` | 9.0 | `[0.2.0]` *E. coli* 6f: 4.5 -> 9,367 (-3.5%), 9.0 -> 9,707, 18.0 -> 9,741 | `CLIFF/HEURISTIC` | **OPEN (2/10)** — coupled with `ms2_rho_ref` |
| `pre_tol` mult | `src/cupella/calibration.py:132` | clip(6*sig, 4, 40) | `[0.2.0]` 3.5*sig loses -1,480 PSMs; 8*sig spikes sulfation 12->23 | `CLIFF/HEURISTIC` | **OPEN (3/10)** — Student-t min-tau regressed open DDA -5.6%..-8.0% |
| `rt_w_coel` | `src/cupella/engine.py:1326` | 0.1 | `[0.3.0]` SWATH: 0.05 10,828/87 · 0.1 10,174/88 · 0.2 11,786/99 (+15.8%); *E. coli* 6f 0.00% | `CLIFF/HEURISTIC` | **OPEN (4/10)** — dual `drp` in 0.3.1 |
| `rt_w_rank` | `src/cupella/engine.py:1311` | 1.5 | `[0.3.0]` *E. coli* 6f: 0.75 9,700/105 · 1.5 9,713/112 · 3.0 9,690/105 (±0.24%) | `HARMLESS_FLAT` | **OPEN (5/10)** — seed-path target |
| `rt_clip` | `src/cupella/engine.py:1311` | 12.0 | `[0.3.0]` *E. coli* 6f: 6 9,703/106 · 12 9,713/112 · 24 9,713/112 (±0.10%) | `HARMLESS_FLAT` | **OPEN (6/10)** — seed-path target |
| `n_anch_thr` | `src/cupella/engine.py:1342` | 40 | `[0.3.0]` *E. coli* 6f: 20 / 40 / 80 all 9,713/112 (0.00%) | `INFRA/TILE` | **OPEN (7/10)** — 1%->5% anchor switch |
| `n_pos_thr` | `src/cupella/engine.py:1378` | 30 | `[0.3.0]` *E. coli* 6f: 15 / 30 / 60 all 9,713/112 (0.00%) | `INFRA/TILE` | **OPEN (8/10)** — 1%->5% fold pos switch |
| `n_min_pos` | `src/cupella/engine.py:1381` | 15 | `[0.3.0]` *E. coli* 6f: 8 / 15 / 30 all 9,713/112 (0.00%) | `INFRA/TILE` | **OPEN (9/10)** — Pass-1 abstention floor |
| `n_min_neg` | `src/cupella/engine.py:1381` | 50 | `[0.3.0]` *E. coli* 6f: 25 / 50 / 100 all 9,713/112 (0.00%) | `INFRA/TILE` | **OPEN (10/10)** — Pass-1 abstention floor |
| `w_thr` Occam | `src/cupella/fdr.py:441` | 0.50 | `[0.3.0]` HeLa 2h: 0.25 6,336/85 · 0.50 6,318/91 · 0.75 6,268/81 | `DERIVED` | Exact Bayes 0–1 MAP boundary |
| `m` decoys | `src/cupella/engine.py` | 3 | Exact Multi-Knockoff+ `1/(1+m)` | `DERIVED` | Structural resolution |
| `K` CV folds | `src/cupella/fdr.py:157` | 3 / 5 | 3-fold rescoring; 5-fold PG-disjoint OOF PAVA | `INFRA/TILE` | Deterministic SplitMix64 partition |
| `IRLS max_iter` | `src/cupella/engine.py:1670` | 50 | Early-stops at Newton tolerance (raised from 18) | `INFRA/TILE` | Eliminates IRLS `converged=false` |
| `HGB z_thr` | `src/cupella/engine.py:1779` | 2.0 | `[0.3.0]` *E. coli* 6f: 1.0 9,708/107 · 2.0 9,664/104 · 4.0 9,683/106 | `HARMLESS_FLAT` | Paired balanced-deviance SE stop |
| `HGB cap` | `src/cupella/engine.py:1779` | 600 | HeLa 0.5h 6f: 300 28,581 (247 s) · 600 28,694 (281 s) · 1,200 28,775 (465 s) | `HARMLESS_FLAT` | **Binding runtime ceiling** (0.4% outcome) |
| `lib_ridge lam` | `src/cupella/_core/lib_core.hpp:282` | max(10.0, 1e-4*n) | Prevents singular 124-param probit Ridge on tiny libraries | `INFRA/TILE` | Scales linearly with `n` |
| `lib_prior` | `src/cupella/_core/lib_core.hpp:563` | 20.0 | `[0.3.0]` *E. coli* 12f: 10 9,826/128 · 20 9,823/129 · 40 9,785/132 | `HARMLESS_FLAT` | Decoy Dirichlet pseudo-count (±0.39%) |
| `decoy att` | `src/cupella/_core/lib_core.hpp:691` | 24 / 28 / 40 / 56 | `[0.3.0]` *E. coli* 12f: 12 9,755/120 · 24 9,823/129 · 48 9,690/122 | `HARMLESS_FLAT` | Collision-free retry ladder (±1.35%) |
| `DDA K0` | `src/cupella/_core/dda_core.hpp:1432` | 48 | `[0.3.0]` Cond. A: 24 63,711/159 · 48 63,717/160 · 96 63,715/159 | `INFRA/TILE` | Initial exact heap warm-up (±0.009%) |
| `DDA ub_w` | `src/cupella/_core/dda_core.hpp:1432` | 0.45 / 0.70 / 0.85 | `[0.3.0]` Cond. A: 0.5x 63,629/166 · 1x 63,717/160 · 1.5x 63,754/162 | `HARMLESS_FLAT` | Upper-bound weights for `spec_z` (±0.14%) |
| `MBR alpha_cand` | `src/cupella/engine.py:1890` | 0.15 | `[0.3.0]` 1/25 Gamma: 0.075 2,391/12 · 0.15 2,390/12 · 0.30 2,386/12 | `HARMLESS_FLAT` | T/D-symmetric MBR candidate cutoff |
| `MBR hw_floor` | `src/cupella/engine.py:1890` | 0.35 min | `[0.3.0]` 1/25 Gamma: 0.175 2,382/12 · 0.35 2,390/12 · 0.70 2,389/12 | `HARMLESS_FLAT` | Minimum RT transfer half-window |
| `MBR HGB l2` | `src/cupella/engine.py:1890` | 20.0 | `[0.3.0]` 1/25 Gamma: 10 2,389/12 · 20 2,390/12 · 40 2,389/12 | `HARMLESS_FLAT` | MBR HGB L2 leaf regularization |
| `MBR HGB iter` | `src/cupella/engine.py:1890` | 250 | `[0.3.0]` 1/25 Gamma: 125 2,382/12 · 250 2,390/12 · 500 2,390/12 | `HARMLESS_FLAT` | MBR HGB tree count |
| `MBR anchors` | `src/cupella/engine.py:1890` | 40 / 20 | `[0.3.0]` 1/25 Gamma: 0.5x 2,390/12 · 1x 2,390/12 · 2x 2,390/12 | `INFRA/TILE` | Minimum alignment anchors (0.00%) |
| `MBR cand_gates` | `src/cupella/engine.py:1890` | 100 / 30 / 50 | `[0.3.0]` 1/25 Gamma: 0.5x 2,390/12 · 1x 2,390/12 · 2x 2,390/12 | `INFRA/TILE` | Minimum MBR training counts (0.00%) |
| `MBR max_depth` | `src/cupella/engine.py:1890` | 5 | `[0.3.0]` 1/25 Gamma: 3 2,385/12 · 5 2,390/12 · 10 2,390/12 | `HARMLESS_FLAT` | MBR HGB tree depth (±0.21%) |
| `quant delta` | `src/cupella/quant.py:149` | 0.01 | `[0.3.0]` HYE4 & Gamma: 0.005 / 0.01 / 0.02 all medians/IQRs ±0.003 | `HARMLESS_FLAT` | Relative SNR noise-sliver scale |
| `quant c_neg` | `src/cupella/quant.py:149` | 0.50 | `[0.3.0]` HYE4 E IQR: 0.25 0.624 · 0.50 0.601 · 1.00 0.602 | `HARMLESS_FLAT` | Asymmetric Cauchy lower-tail weight |
| `quant cap_mult` | `src/cupella/quant.py:149` | 4.0 | `[0.3.0]` HYE4 E IQR: 2.0 0.612 · 4.0 0.601 · 8.0 0.608 | `HARMLESS_FLAT` | Hyperbolic run-sum saturation cap |
| `quant gamma_miss` | `src/cupella/quant.py:149` | 0.25 | `[0.3.0]` HYE4 H IQR 0.236/0.245/0.254 · E med -1.916/-1.981/-2.044 | `HARMLESS_FLAT` | Smooth missing-fragment EB prior weight |
| `PTM PRIOR_NU` | `src/cupella/_core/ptm_core.hpp:408` | `{0, 20, 20, 20, 20, 20, 20, 10}` | `[0.2.0]` 0.5x 227@0.0088 · 2.0x 223@0.0090 (1x 226@0.0088) | `HARMLESS_FLAT` | Per-channel Beta pseudo-counts |
| `PTM PRIOR_K0` | `src/cupella/_core/ptm_core.hpp:409` | 10.0 | `[0.2.0]` Weak background channel prior | `HARMLESS_FLAT` | Background channel pseudo-count |
| `DDA comb_xcorr_w` | `src/cupella/engine.py` | 1.0 | `[0.2.0]` 0.5x 8,612/45 · 2.0x 8,660/45 (1x 8,648/44) | `HARMLESS_FLAT` | Composite initial ranking weight |
| `output_max_q` | `src/cupella/engine.py:73` | max(fdr, 0.05) | Default TSV export filter (`--all-rows` exports unfiltered) | `INFRA/TILE` | Output-only; in-memory untouched |
