# Changelog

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

All notable changes to CUPELLA are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
