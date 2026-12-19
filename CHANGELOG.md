# Changelog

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
