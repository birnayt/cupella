# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, DDA PTM site localization, and protein quantification.

It runs strictly on open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries) using a C++20/OpenMP core with no proprietary binaries and no instrument-specific tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Automatically detects high-resolution vs. ion-trap MS2, splits narrow non-staggered guard overlaps, and runs progressive Pass-1 calibration for MS1/MS2 mass shift, tolerance, peak width, and retention time.
- **Mass-consistent, iRT-propagated paired decoys:** Uses 3 collision-free paired decoys per target (`m = 3`) with Fisher-Yates shuffles for DDA and stationary cyclic-CDF terminal mutations plus a blind 41-parameter Ridge differential `iRT` model for DIA.
- **Dual-scale top-12 DIA scoring and competition:** Scores core top-6 and secondary `#7–#12` predicted transitions separately with staggered-window demultiplexing, chimeric Lawson-Hanson NNLS deconvolution, and parallel C++20 fragment-level peak competition.
- **Deterministic nonlinear rescoring and cross-run alignment:** Fits peptide-grouped cross-validated `HistGradientBoostingClassifier` + L2-logistic IRLS (with a pure C++20 residual-MLP fallback), followed by 3-fold cross-fit decoy-survival tail alignment across runs.
- **Cross-fit picked protein-group FDR:** Combines 5-fold protein-group-disjoint cross-fitted isotonic PEPs via 8-point Gauss-Legendre integration over a uniform Beta prior, avoiding both length-amplification and in-sample PAVA optimism.
- **Calibrated DDA PTM site localization:** Evaluates positional isomers on a shared active-slot 7-class Bayes-factor channel universe (intact ions, H3PO4 vs. H2O losses, HPO3 loss, and pY immonium at 216.0420 Da), calibrated post-FDR with regularized pAla scaling.
- **Interference-robust MaxLFQ quantification:** Quantifies DIA proteins from the top 6 library transitions and DDA proteins from peak-followed MS1 XICs with pairwise median-ratio delayed normalization, exporting cleanly to TSV and optional `AnnData` (`.h5ad`).
- **Content-determined reproducibility:** Produces bit-identical results across thread counts (`1t == Nt`) and across input filename renames or CLI argument permutations via spectrum-content fingerprinting.

## Installation

CUPELLA requires Python 3.10+, a C++20 compiler (GCC, Clang, or Apple Clang; OpenMP is detected automatically and optional on macOS), and `zlib` headers.

```bash
pip install .
# Optional extras: AnnData export and faster TSV library loading
pip install ".[anndata,fast-io]"
```

## Quick start

```bash
# DDA search (auto-detects ITMS vs. FTMS; zero tolerance flags)
cupella search run.mzML --fasta proteome.fasta --out results_dda/

# Library-based DIA search with AnnData export
cupella search run1.mzML run2.mzML --library lib.tsv --out results_dia/ --h5ad

# DDA phosphorylation site localization with pAla calibration
cupella search phospho.mzML --fasta proteome.fasta --mod Phospho@STY --mod pAla --out results_ptm/
```

```python
import cupella

res = cupella.search(["run1.mzML", "run2.mzML"], library="lib.tsv")
adata = res.to_anndata()
```

The single public entry point accepts only `(spectra, fasta=None, *, library=None, modifications=None, design=None, fdr=0.01, flr=0.01, threads=None)` with zero user-facing tuning knobs.

## Benchmarks

![Identification, speed, entrapment FDP, and PTM FLR](figures/fig1_identification_calibration.png)

All CUPELLA 0.2.0 timings are measured on 16 CPU threads (zero GPU) directly from centroided `.mzML`. Entrapment false-discovery proportions use the combined Wen et al. estimator `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value (`r` computed with zero unannotated `UNKNOWN` library entries).

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual fragment tolerances matching each analyzer (`±0.5 Da` ITMS or `±20 ppm` FTMS); CUPELLA auto-detected both regimes with no flags.

| Dataset (split) | Method | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PXD002099 2 fmol (dev, ITMS) | CUPELLA 0.2.0 | auto | 5.56 | 8,648 | 0.99% | 7,153 | 1,572 | 1.31% |
| PXD002099 2 fmol (dev, ITMS) | Sage 0.14.6 | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| PXD002099 2 fmol (dev, ITMS) | Sage 0.14.6 | ±20 ppm (default) | — | 452 | 2.14% | — | — | — |
| PXD002099 2 fmol (dev, ITMS) | Comet + Percolator | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| PXD002099 3-run (dev, ITMS) | CUPELLA 0.2.0 | auto | 12.93 | 23,199 | 1.19% | 9,186 | 1,636 | 1.60% |
| PXD002099 3-run (dev, ITMS) | Sage 0.14.6 | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| PXD002099 25 fmol (v0.1 holdout) | CUPELLA 0.2.0 | auto | 4.77 | 6,940 | 1.09% | 5,279 | 1,061 | 1.41% |
| PXD002099 25 fmol (v0.1 holdout) | Sage 0.14.6 | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| PXD002099 50 fmol r2 (blind, ITMS) | CUPELLA 0.2.0 | auto | 5.11 | 6,353 | 1.13% | 4,809 | 956 | 1.18% |
| PXD002099 50 fmol r2 (blind, ITMS) | Sage 0.14.6 | ±0.5 Da | 14.00 | 4,945 | 1.22% | 4,032 | 947 | 1.19% |
| PXD028735 HYE (blind, FTMS) | CUPELLA 0.2.0 | auto (high-res) | 78.02 | 63,537 | 0.93% | 41,926 | 6,064 | 1.06% |
| PXD028735 HYE (blind, FTMS) | Sage 0.14.6 | ±20 ppm | 44.34 | 58,211 | 0.94% | 39,048 | 6,677 | 1.01% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s reading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA's `precursors.parquet` enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also show CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset (split) | Method | Hardware / Input | Wall (s) | Anchors | Prec (1% q) | Prec eFDP (raw / nCO / PY) | Prot-filt eFDP | Prot (1% q) | Prot eFDP (raw / nCO / PY) |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| *E. coli* 1-run (dev) | CUPELLA 0.2.0 (6-frag) | CPU 16t / mzML | 42.59 | 1,054 | 9,707 | 1.69% / 1.21% / 1.00% | 0.53% | 1,516 | 3.19% / 1.36% / 1.68% |
| *E. coli* 1-run (dev) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 65.81 | 1,074 | 9,775 | 2.30% / 1.81% / 1.22% | 0.56% | 1,532 | 3.40% / 1.47% / 1.25% |
| *E. coli* 1-run (dev) | CUPELLA 0.2.0 (lib-free) | CPU 16t / mzML | 51.93 | — | 6,721 | 1.28% | — | 1,290 | 2.89% |
| *E. coli* 1-run (dev) | AlphaDIA 2.8.0 (top-12) | CPU+GPU host / HDF | 196.37 | — | 10,016 | 0.94% / 0.54% / 0.23% | 0.94% | 1,502 (1,492 master) | 4.91% / 2.85% / 1.06% |
| HYE 4-run (dev) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 769.07 | 1,753–2,868 | 67,199 | 1.49% | 0.32% | 8,606 | 2.26% |
| HYE 4-run (dev) | AlphaDIA 2.8.0 (top-12) | CPU+GPU host / HDF | 870.20 | — | 73,038 | 1.04% | 1.04% | 9,356 (8,491 master) | 2.57% (2.86% master) |
| HYE Gamma 2-run (v0.1 holdout) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 440.40 | — | 67,518 | 1.45% | 0.24% | 8,605 | 1.98% |
| HeLa 0.5h (v0.1 holdout) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 247.64 | 1,803 | 29,540 | 1.63% | 0.28% | 4,360 | 2.11% |
| HeLa 1h (blind, PXD005573) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 221.40 | 1,605 | 45,755 | 1.53% | 0.27% | 5,463 | 2.02% |
| Yeast 1-run (blind, PXD028735) | CUPELLA 0.2.0 (top-12) | CPU 16t / mzML | 167.41 | 1,721 | 38,570 | 1.38% / 1.37% / 0.78% | 0.18% | 3,825 | 1.91% / 1.81% / 1.40% |

On HYE 4-run, AlphaDIA assigns 673 master proteins across multiple `pg.name` subset strings (9,356 target `pg.name`, 8,778 in `pg.matrix.parquet` at 1.84% eFDP, 8,491 unique `pg.master_protein`). Under AlphaDIA's union-of-per-run 1% plus `protein_q <= 0.01` filter, CUPELLA reports 70,029 precursors at 0.34% eFDP.

On HeLa 0.5h (18 wide 32-Da windows), Pass-1 calibration rose from 0 anchors in 0.1.0 to 1,803 anchors in 0.2.0, lifting precursors from 21,007 to 29,540 and cutting protein eFDP from 3.00% to 2.11%.

### Wrong-species and synthetic null controls

Every CUPELLA 0.2.0 negative control returns 0 identifications at both 1% and 5% nominal FDR (and 0 proteins at 1%).

| Null control | 1% FDR | 5% FDR | Protein 1% |
|---|---:|---:|---:|
| Yeast DDA vs. *A. thaliana* + *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *E. coli* | 0 | 0 | 0 |
| *E. coli* DIA vs. Yeast + *P. furiosus* (top-12) | 0 | 0 | 0 |
| Blind 50 fmol r2 DDA vs. *P. furiosus* | 0 | 0 | — |
| Synthetic random 500-spectrum MGF | 0 | 0 | — |

In a 160-replicate exchangeable simulation (100 true + 6,000 null proteins, `m = 3`), 5-fold cross-fit protein-group FDR achieves 0.52% mean FDP at nominal 1% and 4.64% at nominal 5% (down from 1.44% and 5.52% in-sample in 0.1.0).

### DDA phosphorylation site localization FLR (PXD007058)

On synthetic phosphopeptides with exact 1-based ground truth, `k_match` restricts to stoichiometry-matched PSMs (`k = k_gt`), while `raw` includes incomplete-synthesis mono-phospho byproducts and `-9.516 mDa` sulfation adducts.

| Split | Mode | Ambiguous | Top-1 acc. | Sites (1% FLR) | Emp. FLR (1%) | Sites (5% FLR) | Emp. FLR (5%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Pools 1–3 (dev) | Single-pool (`k_match`) | 322 | 90.37% | 226 | 0.88% | 277 | 3.61% |
| Pools 1–3 (dev) | Single-pool (raw incl. mismatch) | 340 | 85.59% | 230 | 2.61% | 287 | 6.97% |
| Pools 1–3 (dev) | Pooled 3-run (`k_match`) | 321 | 90.34% | 165 | 0.00% | 235 | 0.43% |
| Pools 4–5 (v0.1 holdout) | Single-pool (`k_match`) | 283 | 85.87% | 134 | 2.24% | 180 | 3.89% |
| Pools 4–5 (v0.1 holdout) | Pooled 2-run (`k_match`) | 289 | 86.16% | 129 | 1.55% | 174 | 2.30% |
| Pools 4–5 (v0.1 holdout) | Single-pool (raw incl. mismatch) | 328 | 74.09% | 147 | 10.88% | 205 | 15.61% |
| Pools 4–5 (v0.1 holdout) | Pooled 2-run (raw incl. mismatch) | 334 | 74.55% | 140 | 9.29% | 194 | 12.37% |

### Quantification and blind generalization

![Quantitative accuracy and blind generalization](figures/fig2_quantification_blind.png)

Across exact shared HYE 4-run proteins, CUPELLA reaches median +1.019 on Yeast (n = 1,914, IQR 0.292; AlphaDIA +1.210, IQR 0.309) and -1.979 on *E. coli* (n = 345, IQR 0.433; AlphaDIA -2.308, IQR 0.415).

| Dataset | Species | Expected log2 A/B | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run (dev) | Human | 0.00 | 5,390 | 0.000 | 0.252 | 0.19% | 0.000 | 0.201 | 6.23% |
| HYE 4-run (dev) | Yeast | 1.00 | 2,511 | 1.001 | 0.379 | 0.50% | 1.206 | 0.310 | 13.45% |
| HYE 4-run (dev) | *E. coli* (all) | -2.00 | 648 | -1.766 | 0.980 | 0.15% | -2.328 | 0.407 | 22.58% |
| HYE 4-run (dev) | *E. coli* (shared) | -2.00 | 345 | -1.979 | 0.433 | — | -2.308 | 0.415 | — |
| HYE Gamma (v0.1 holdout) | Human | 0.00 | 5,422 | 0.000 | 0.153 | 0.02% | — | — | — |
| HYE Gamma (v0.1 holdout) | Yeast | 1.00 | 2,462 | 1.007 | 0.259 | 0.08% | — | — | — |
| HYE Gamma (v0.1 holdout) | *E. coli* (all) | -2.00 | 656 | -1.880 | 0.946 | 0.23% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins), CUPELLA measures median log2 fold changes of +2.285 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.921 (50/2, expected +4.644), with yeast background at -0.015, -0.017, and -0.042.

## Honest limitations

- **Not strictly constant-free:** CUPELLA exposes zero user-facing tuning knobs while keeping fixed dimensionless constants (3 paired decoys, 3-fold/5-fold CV, weak conjugate priors). Key non-infrastructure constants are audited with `0.5x / 2x` perturbation sweeps in `C3_CONSTANT_AUDIT.md`.
- **Unfiltered DIA entrapment FDP:** Unfiltered global precursor eFDP sits at 1.38%–1.69% across 6-frag *E. coli*, HYE, HeLa, and Yeast (2.30% on top-12 *E. coli*), because 7–8-mer near-isobaric anagrams and LC carryover still produce 1.3–1.6x extreme-tail excess; archaeal-only *E. coli* is 1.00% (6-frag) and 0.78% (Yeast).
- **HYE 4-run global depth vs. AlphaDIA:** CUPELLA recovers 67,199 global 1% precursors (70,029 under union-of-per-run 1% + `protein_q <= 0.01` at 0.34% eFDP) vs. AlphaDIA's 73,038 (1.04%), and 8,606 parsimonious protein groups vs. AlphaDIA's 8,491 unique master proteins (9,356 `pg.name` strings).
- **Large FTMS DDA speed and protein count:** On the 135,859-spectrum blind HYE FTMS DDA run, CUPELLA identifies more PSMs (63,537 vs. 58,211) and peptides (41,926 vs. 39,048) at lower eFDP, while Sage 0.14.6 is faster (44.34 s vs. 78.02 s) and reports more proteins (6,677 vs. 6,064).
- **DDA-only PTM localization:** PTM site localization runs on DDA spectra only. The `k_match` column uses known synthetic phospho counts unavailable in discovery runs; raw unfiltered FLR (including 10.88% on held-out pools 4–5) is reported alongside it.
- **Weight-free library-free DIA:** Without `--library`, the analytical model yields 6,721 precursors (1.28% eFDP) and 1,290 proteins (2.89% eFDP) in 51.93 s on *E. coli*; supply a predicted `.tsv` library for full DIA depth.
- **Open formats only:** Proprietary `.raw`, `.wiff`, and `.d` files must be converted externally to centroided `.mzML` or `.mgf` (for example via ThermoRawFileParser or msconvert).

## Documentation and citation

- `METHOD.md`: Mathematical specification and algorithm audit.
- `C3_CONSTANT_AUDIT.md`: AST/C++ literal inventory and `0.5x / 2x` perturbation sensitivity audit.
- `CLAIM.md`: Verified contracts (`OnCourse`/`Exits`), trusted base, and explicit non-claims.
- `CHANGELOG.md`: Release history (0.1.0 and 0.2.0).
- `CITATION.cff`: Machine-readable citation metadata (Apache-2.0, Copyright 2026 Alexander Tarashansky, OpenEvidence).
