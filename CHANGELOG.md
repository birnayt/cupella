# Changelog

All notable changes to CUPELLA are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-21

### Added
- **Dual-seed Pass-2 rescoring (no full-run switch) & strict inner-OOF HGB:** Removed the Pass-2 full-run binary seed choice (`rank` vs. `coel`). Both `delta_rank_peak` and `delta_rank_peak_coel` are passed directly into `X_dyn` (`d_dyn = 6`), each outer training fold seeds `pos_idx` from the union of 1% `rank` and `coel` positives, and iterative HGB peak re-picking + RT refitting run strictly via inner 2-fold I/L-family-grouped OOF inside `tr_idx` (early-stopping at `< 0.5%` relative gain under a binding 4-round budget (69/72 outer folds reach 4 rounds), final full outer-fold fit at `lr = 0.05`).
- **All-negative outer-fold HGB training:** Removed the `400,000` negative subsampling cap (`max_fit_neg = 0`).
- **Derived anchor-tail RT window:** `_DiaRTModel` widens the Pass-2 extraction half-window to `max(0.75, n_sigma * sigma_rt, tail_half_min)` where `tail_half_min` is the 99.5th percentile of absolute anchor OOF RT residuals (`n >= 200`).
- **Optional compiled decoy RNG seed & `hgb_cap_hit`:** Added `decoy_seed: int = 0` to `library.load_tsv_library` / `load_tsv_library_mmap` / `expand_library_with_decoys` (keeping the 8-argument `cupella.search` signature unchanged) and explicit `hgb_cap_hit` and `hgb_oof_rounds` diagnostics.
- **Community PRs included (all by `@birnayt`):** PR #8 (`int32_t` bounds checking in `mmap` TSV integer parser), PR #9 (retain `run_precursor_q <= eff_max_q` rows in compact DIA `psms.tsv` via OR-filter), and PR #10 (overflow-safe unclamped `log2`-sum-exp accumulation and explicit NaN propagation in pairwise-Laplacian DIA quantification).

### Changed
- **Open-tier DIA (4/4 ahead of AlphaDIA 2.8.0 on unique pf precs and PG eFDP):** SWATH Kidney 9,949 -> 14,259 pf precs (PG 1,803 [2.21%] -> 2,343 [0.99%, `PYRFU` 0.00%]); HeLa 2h 62,284 -> 66,272 (PG 2.85%); Mouse Cortex 65,056 -> 69,785 (PG 2.40%); Exploris 4-run 47,705 -> 56,156 unique (union-of-per-run 59,827; PG 7,409 [3.02%] -> 7,906 [2.73%, `PYRFU` 1.22%]; 9-fold HYE quantified counts 4,697/386/261 -> 5,143/479/302).
- **Internal & blind DIA:** HYE 4-run 68,828 -> 73,426 precs (PG 8,567 -> 8,887), HYE Gamma 68,961 -> 73,161, HeLa 0.5h 27,645 -> 33,725 (+22.0%), HeLa 1h 47,056 -> 50,809, Yeast 39,805 -> 42,083 (PG eFDP 2.32% -> 1.76%), blind Human 55,136 -> 57,560, *E. coli* 6-frag 9,713 -> 9,923 (PG eFDP 4.52% -> 3.98%), *E. coli* top-12 9,813 -> 9,954, *E. coli* lib-free 6,814 -> 7,251.
- **Nulls & stability:** Mouse Cortex wrong-species DIA drops from 0/15 to 0/0 (1%/5% FDR). DIA MBR null absent Yeast 4.74% -> 4.29% (donor-conditioned 3.80%) and *E. coli* 2.17% -> 1.91% (donor-conditioned 1.44%). HGB-only 5-seed DIA pairwise flip drops 0.76% -> 0.60%. `HeLa 0.5h` `n_anch_thr` / `n_pos_thr` sensitivity flattens to -0.81% / -0.79%.
- **Tradeoffs:** Multi-round inner-OOF HGB with all negatives increases DIA wall time vs. 0.3.0 (e.g., HYE 4-run 563.34 -> 2,010.57 s; Exploris 4-run 594.79 -> 2,673.28 s) and adds ~0.1–5.8 GiB peak RAM across DIA datasets (measured via `VmHWM`). Compact Exploris 4-run `psms.tsv` grows 374.20 -> 463.44 MB under PR #9's OR-filter plus higher identification depth. Fold+HGB 5-seed DIA SD is 55.40 (vs. 16.57; pairwise flip 2.33% vs. 2.13%). 10 open constants remain in `C3_CONSTANT_AUDIT.md`.

## [0.3.0] - 2026-12-20

### Added
- **Per-run DIA `run_precursor_q` and matrix gating (`src/cupella/engine.py`):** Computes strictly T/D-symmetric Multi-Knockoff+ per-run `q`-values (`run_precursor_q == precursor_q` for `R = 1`) and gates `protein_matrix` and `mbr_fa_override` on `run_precursor_q <= fdr` (zero ungated transfers).
- **T/D-symmetric narrow-window cross-run MBR (`src/cupella/engine.py`):** Leave-one-run-out RT alignment and 432-feature rescoring for `R >= 2` runs under canonical I/L sequence-hash CV folds.
- **High-throughput DIA & DDA core (`src/cupella/_core/`):** C++20 `mmap` parallel TSV loader (14.75 s vs. 38.41 s on 3.1 GB library), cached SoA 0.02-Da `DiaRunIndex`, compact 16-byte OpenMP tree evaluator, dense Multi-Knockoff+, flat peptide arenas, and rank-0-exact 1/128-Da `uint16_t` DDA pre-filter.
- **Stationary Sinkhorn DIA decoys (`src/cupella/_core/lib_core.hpp`):** Conditional `p`-stationary 20x20 Sinkhorn-Knopp transport with derived `m`-NN affinity scale, probit-space 124-parameter Ridge `iRT` model, `±1e-4` Da `m/z` bounds, and `b1`/`y1` shifting.
- **DIA PTM localization & Godambe empirical-Bayes prior (`src/cupella/ptm.py`):** Extends 7-class Bayes-factor phosphosite localization to DIA and replaces `_BETA_PRIOR_CENTER`/`_BETA_PRIOR_LOG_SD` with a derived Godambe composite-likelihood sandwich prior (0.5/0.6 retained only when fewer than 10 anchor PSMs qualify).
- **Default compact TSV output (`src/cupella/engine.py`, `src/cupella/cli.py`):** `CupellaResult.write()` filters exported `psms.tsv` and `peptides.tsv` to `q <= max(fdr, 0.05)` by default (preserving targets, decoys, and zero-hit headers), cutting 4-run Exploris HYE `psms.tsv` from 24.12 GB to 374.20 MB; pass `--all-rows` for unfiltered export.
- **Per-run seed-selection diagnostics (`src/cupella/engine.py`):** Emits both seeds' `(q <= 0.01, q <= 0.05)` anchor counts and winner in `diagnostics["calibration"][run_id]`.

### Changed
- **Evidence-weighted cross-fit protein-group FDR (`src/cupella/fdr.py`):** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony (`w >= 0.5`) with unbiased hash tie-breaking, cutting deep Orbitrap DIA all-foreign PG eFDP from 7.00%–8.91% to 2.27%–3.02% (archaeal `PYRFU` 0.70%–1.30%).
- **Unified dual-seed DIA Pass-1/Pass-2 seeding (`src/cupella/engine.py`):** Always evaluates both `rank_score` and `lib_cos_coel * coel_p_wmean` (no count-gated estimator swap) and selects the seed with more `(q <= 0.01, q <= 0.05)` anchors; lifts SCIEX TripleTOF 5600 SWATH-MS from 0 to 9,949 pf precs (1,803 proteins).
- **Deterministic HGB early stopping & IRLS convergence (`src/cupella/engine.py`):** I/L-grouped paired-SE inner early stopping + full outer-fold refit up to a binding 600-tree runtime ceiling (200 small-sample fallback); raises IRLS `max_iter` 18 -> 50 so all 4 open-tier DIA runs exit IRLS-converged.
- **Empirical-Bayes pairwise-Laplacian DIA quantification (`src/cupella/quant.py`, `src/cupella/_core/dia_core.hpp`):** Non-iterative two-stage estimator (credit `@birnayt` for diagnosing median-polish non-convergence and singleton-fragment inflation in PR `#2`), cutting HYE 4-run *E. coli* IQR 0.980 -> 0.305 and 9-fold Exploris Yeast bias 1.019 -> 0.015.
- **Same-hardware 16-CPU speed & peak RAM:** HYE 4-run 821.48 -> 563.34 s (1.46x), RSS 49,221 -> 37,386 MB (-24.0%); Gamma 517.21 -> 334.67 s (1.55x), RSS 32,995 -> 25,568 MB (-22.5%); Cond. B DDA isolated 82.48 -> 25.67 s (3.21x), RSS 8,204 -> 5,772 MB (-29.6%).
- **Constant-cliff audit (`C3_CONSTANT_AUDIT.md`):** **10 open constants remain** (4 `CLIFF/HEURISTIC`: `ms2_rho_ref`, `ms2_rho_mult` ceiling, `pre_tol` multiplier, `rt_w_coel`; plus 6 flat/infra seed-path constants).

### Fixed
- **Non-UTF-8 TSV safety (`src/cupella/_core/bindings.cpp`, `src/cupella/library.py`):** `mmap` parser falls back on non-ASCII bytes and NULL-checks all `PyUnicode`/`PyList` allocations; `pyarrow` fallback enforces `check_utf8=True` and rejects binary columns fail-closed with `UnicodeDecodeError` (CLI exit 2).
- **Community PRs `#1, #3, #4, #5, #6` (credit `@birnayt`):** Carried forward exact `ceil(tol*100)+1` fragment-competition probing, overflow-safe `_log2sumexp`, RT-sorted MS1 indexing, `clamp_bin`/`in_range_bin`, and zero-spectra mzML / float32 / MGF hex checks.
- **DIA NNLS `cf_bin` & MS1 index sorting (`src/cupella/_core/dia_core.hpp`):** Fixed `int32_t` overflow in `cf_bin` at extreme `m/z >= 2.15e8` and routed `build_dia_run_index` through `build_ms1_inverted_index`.

### Known tradeoffs vs. 0.2.0
- Per-run `protein_matrix` gating raises HYE 4-run missingness from 0.15%–0.50% (ungated broadcast in 0.2.0) to 7.96%–29.39% (like-for-like with AlphaDIA) and reduces quantified counts.
- Evidence-weighted Occam parsimony collapses zero-unique-peptide paralogue splits (HeLa 0.5h 4,360 -> 4,017; HYE 4-run 8,606 -> 8,567) and removes length bias (*E. coli* 6-frag all-entrap PG eFDP 3.19% -> 4.52%, PY 1.89%).
- Unified Pass-2 dual-seed selection chose `coel` narrowly over `rank` on HeLa 0.5h (5,684 vs. 5,406), dropping HeLa 0.5h 29,540 -> 27,645 precs (while lifting blind Human 1-run 53,153 -> 55,136, HeLa 1h 45,755 (46,179 isolated rerun) -> 47,056, and Yeast 38,570 -> 39,805).
- HYE 4-run Yeast median is 1.031 (vs. 1.001 in 0.2.0) and Gamma Yeast is 0.977 (vs. 1.007), while all three species IQRs tighten.
- Wrong-species DIA at 5% FDR: *E. coli* vs. Yeast + *P. furiosus* returns 8 precs / 8 prots (0 at 1%); Mouse Cortex vs. *E. coli* + *P. furiosus* returns 15 precs / 0 prots (0 at 1%, 9 exact I/L mouse matches). **10 open constants remain** (4 cliffs + 6 flat seed-path).

## [0.2.0] - 2026-12-19

### Added
- **Mass-consistent, iRT-propagated DIA decoys (`lib_core.hpp`, `engine.py`):** Stationary-preserving mass-ordered cyclic-CDF mutations at positions `1` and `L-2` (keeping `0` and `L-1` intact, replacing ~25 stratified `b2+`/`y2+` CDF tables) paired with a blind 41-parameter length-aware AA-count Ridge differential `iRT` model (matching NumPy to `2.56e-12`). Cuts *E. coli* 6-frag non-carryover precursor eFDP from `2.00%` to `1.21%` (`1.00%` archaeal-only, `1.69%` raw) and protein non-carryover eFDP to `1.36%`.
- **Progressive Pass-1 DIA calibration & guard-overlap splitting (`engine.py`):** 2–3-round progressive warmup (`30k -> 70k -> 110k` pairs) with fast 2-fold OOF IRLS anchor bootstrap, plus dimensionless guard-overlap splitting (`width < 0.25 * min_enclosing_width`) so narrow 1-Da overlaps are not treated as staggered. Lifts HeLa 0.5h Pass-1 anchors from `0` to `1,803` (`21,007 -> 29,540` precursors, `3,511 -> 4,360` proteins, protein eFDP `3.00% -> 2.11%`, `295.95 s -> 247.64 s`).
- **Dual-scale top-12 DIA scoring (`dia_core.hpp`, `bindings.cpp`, `library.py`):** Default `max_frags_per_prec` raised to `12` with core top-6 and secondary `#7–#12` features scored separately (avoiding weak-transition dilution), density-aware Student-t(`df=4`) MS2 tolerance multiplier, `sqrt(2)` FWHM/Gaussian correction, and optional `pyarrow` TSV loading (`[fast-io]`, bit-identical to `pandas`).
- **Parallel C++20 fragment-level peak competition (`dia_core.hpp`, `bindings.cpp`):** Strictly T/D-blind greedy competition per `(run, strip)` bucket (`compete_dia_fragments_cpp`, OpenMP-parallel, `1t == Nt` bit-identical, demoting peaks retaining `< 2` unclaimed fragments from distinct `pair_id`s).
- **Deterministic nonlinear DIA rescoring & 3-fold cross-fit cross-run tail alignment (`engine.py`):** Peptide-grouped CV `HistGradientBoostingClassifier` + L2-logistic IRLS blend (`0.8 / 0.2`, `1t == Nt` bit-identical via `threadpoolctl`, with zero-dependency C++20 residual-MLP fallback), plus `_tail_align_multirun_scores` mapping each run to 3-fold `pair_id`-cross-fit empirical decoy survival `-log((1 + #{D_r >= s}) / (1 + N_{D,r}))` (`+4,150` HYE 4-run precursors, `+462` proteins vs. raw `max_r`).
- **5-fold cross-fit protein-group FDR (`fdr.py`):** Cross-fits monotone isotonic (PAVA) single-peptide PEPs across 5 protein-group-disjoint folds assigned by `BLAKE2b` + `SplitMix64` finalizer of the canonical leading protein name, reducing 160-replicate `100T/6000N` exchangeable simulation FDP from `1.44% / 5.52%` to `0.52% / 4.64%` at nominal `1% / 5%`.
- **Spectrum-content-fingerprint run ordering (`engine.py`):** Canonicalizes multi-run ordering by spectrum-content fingerprint (`_run_content_fingerprint`) and replaces strided subsampling with `SplitMix64`-hashed `_hash_subsample`, achieving bit-identical invariance (`max |diff| = 0.0`) across both CLI reordering and filename renaming on DDA and DIA.
- **Contract hardening & constant audit (`dda_core.hpp`, `mzml_reader.hpp`, `engine.py`, `tests/test_cupella.py`, `C3_CONSTANT_AUDIT.md`):** Label-free exact-float DDA tie-breaking, strict MGF `PEPMASS`/peak validation (exit `2` on malformed input), design-TSV `run_id` validation, direct fast-kernel-vs-twin numeric parity assertion (`< 1e-12`), multi-run DIA quant/competition/tail-alignment tests (`23` tests total), and `C3_CONSTANT_AUDIT.md` (`0.5x / 2x` sweep + 46 DDA ablations).

### Changed
- Aligned package wording from `entrapment-calibrated` to `entrapment-audited` across `pyproject.toml`, `CITATION.cff`, `__init__.py`, `cli.py`, `fdr.py`, and `engine.py`.
- Added `scikit-learn>=1.3` to core dependencies in `pyproject.toml` and optional `fast-io = ["pyarrow>=12.0"]`.
- DIA MaxLFQ protein quantification uses the top 6 library transitions (`fa_0..fa_5`) while all 12 contribute to identification scoring and fragment competition, keeping HYE 4-run medians accurate (`Yeast +1.001`, shared `*E. coli* -1.979`) at `0.15–0.50%` missingness.
- Verified on 4 newly acquired sealed PRIDE holdout runs (`Fig2HeLa_1h_DIA`, `AIF_Yeast_01`, `yeast_ups1_50fmol_r2`, `DDA_HYE_CondA_Alpha_01` FTMS DDA).

## [0.1.0] - 2026-12-19

### Added
- Fast OpenMP-optional C++20 core (`_cupella_ext`) with parallel streaming `.mzML` (zlib and uncompressed, 32/64-bit) and `.mgf` readers, parallel deterministic tryptic/pre-digested `DigestDB`, and zero-copy CSR NumPy interfaces.
- Automatic acquisition-mode detection (DIA vs DDA from repeated isolation-window tiling) and automatic MS2 resolution detection (FTMS/TOF vs ion-trap from empirical peak spacing), with self-calibrating MS1/MS2 mass shift and scale, monotone/ridge retention-time alignment, and chromatographic peak-width estimation.
- DDA search featuring 100-Da square-root intensity normalization, prefix-sum background-subtracted XCorr with Bennett-Chernoff tail log-surprise, occupancy-bounded denoising, continuous Student-t mass-accuracy scoring, empirical isotope-error log-priors, and strictly out-of-fold ridge + PAVA retention-time re-ranking.
- DIA search featuring 0.1-Da bucketed inverted peak indexing, staggered-window cycle-consistency demultiplexing, empirical out-of-apex occupancy surprise, complementary theoretical `b`/`y` scoring, joint chimeric Lawson-Hanson NNLS deconvolution, and deterministic 64-block iterative Newton-IRLS rescoring with peptide-level cross-validation grouping.
- Stationary-preserving antithetic cyclic-CDF terminal-mutation DIA decoys (with precursor m/z conservation and `CH2` mass-defect-preserving collision fallback) and independent Fisher-Yates interior-shuffled DDA decoys (`m = 3` paired decoys per target).
- Paired Multi-Knockoff+ FDR control at PSM, precursor, and peptide levels, plus empirical-Bayes (approximate) picked parsimonious protein-group FDR, using zero-constant Laplace-Bayes `Beta(1, 1)` marginal log-Bayes-factor aggregation (8-point Gauss-Legendre quadrature over monotone isotonic single-peptide PEPs).
- Shared-channel active-slot generative Bayes-factor PTM site localization for DDA (including `pY` immonium `216.0420 Da`, distinct `-H3PO4` vs `-H2O` neutral-loss channels, and `-HPO3`), post-FDR regularized `pAla` inverse-temperature calibration, and non-diluted union-bound global FLR.
- Interference-robust MaxLFQ protein quantification (MS1 XIC apex-area integration for DDA, cross-run Cauchy-weighted fragment roll-up for DIA, pairwise median-ratio delayed normalization) with TSV and `AnnData` (`.h5ad`) export.
- Plain executable float64 twin reference (`cupella.twin`), command-line interface (`cupella search`) with atomic output writes and symlink-clobber refusal, and Apache-2.0 PEP 639 packaging.
