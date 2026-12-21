# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries and no instrument-specific tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, splits narrow non-staggered guard overlaps, and runs progressive Pass-1 calibration with a derived 99.5th-percentile anchor-tail RT window for Orbitrap DIA and wide-window TOF SWATH-MS.
- **Fast rank-0-exact DDA indexing:** Flat contiguous peptide arenas and a 1/128-Da packed `uint16_t` branch-and-bound pre-filter search 137k Orbitrap spectra in 18.06 s in-process (25.67 s isolated end-to-end) on 16 CPU threads.
- **Dual-seed inner-OOF DIA & per-run gating:** Parallel bounds-checked C++20 `mmap` TSV loader (PR #8), dual `delta_rank_peak` with in-fold seed union (no Pass-2 binary switch), strictly inner 2-fold OOF iterative HGB using all negatives, and per-run `run_precursor_q` gating of `protein_matrix`.
- **Stationary Sinkhorn DIA decoys:** 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary 20x20 Sinkhorn-Knopp transport, a probit-space 124-parameter terminal-aware Ridge `iRT` model, and an optional `decoy_seed` for multi-seed robustness tests.
- **Evidence-weighted cross-fit protein FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony with unbiased hash tie-breaking, preventing foreign orthologues from stealing shared peptides via noise-peptide counts or alphabetical order.
- **Calibrated DDA and DIA PTM localization:** Evaluates positional isomers on a shared active-slot 7-class Bayes-factor channel universe, calibrated post-FDR with a derived Godambe composite-likelihood empirical-Bayes `pAla` prior.
- **Empirical-Bayes pairwise-Laplacian quantification:** Non-iterative two-stage batch C++20 estimator with overflow-safe unclamped `log2`-sum-exp accumulation and explicit NaN propagation (PR #10; 0 non-converged precursors), downstream MaxLFQ rollup, and optional `AnnData` (`.h5ad`) export.
- **Compact default output & reproducibility:** Filters exported DIA `psms.tsv` to `precursor_q <= max(fdr, 0.05) OR run_precursor_q <= max(fdr, 0.05)` (PR #9; DDA uses `spectrum_q`, `peptides.tsv` uses `peptide_q`; `--all-rows` exports unfiltered) with deterministic shuffle and thread invariance.

## Installation

CUPELLA requires Python 3.10+, a C++20 compiler (GCC, Clang, or Apple Clang; OpenMP is detected automatically and optional on macOS), and `zlib` headers.

```bash
pip install .
# Optional extras: AnnData export and faster TSV/arrow string materialization
pip install ".[anndata,fast-io]"
```

## Quick start

```bash
# DDA search (auto-detects ITMS vs. FTMS; zero tolerance flags)
cupella search run.mzML --fasta proteome.fasta --out results_dda/

# Library-based DIA search (with per-run gating and symmetric MBR for >= 2 runs)
cupella search run1.mzML run2.mzML --library lib.tsv --out results_dia/ --h5ad

# Phosphorylation site localization with pAla calibration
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

All 0.3.1 DIA runs executed in fresh isolated 16-CPU cloud containers (0 GPU, 64–80 GiB RAM, `scikit-learn 1.10.0`, `VmHWM` peak RSS). DDA and PTM math is unchanged from 0.3.0 (verified live on DDA 2 fmol: 8,644/38 PSMs, 1,574/7 proteins; wrong-species nulls 0/0); Sage 2/25 fmol, Comet, and AlphaDIA (HDF) are from the prior 32-vCPU host.

Isolated 16-CPU `VmHWM` peak RAM in 0.3.1 is 43,193 MB on HYE 4-run (vs. 37,386 MB in 0.3.0), 27,991 MB on HYE Gamma (vs. 25,568 MB), 21,633 MB on Human 1-run (vs. 18,884 MB), and 41,705 MB on Exploris 4-run (vs. 36,692 MB).

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 carries forward unchanged 0.3.0 DDA runs (in-process time; Cond. B 18.06 s, 2.6x vs. Sage 47.28 s; isolated end-to-end Cond. B is 25.67 s).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.3.1 (dev, ITMS) | auto | 4.30 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.3.1 (dev, ITMS) | auto | 7.58 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.3.1 (0.1 holdout) | auto | 3.21 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.3.1 (0.2 holdout) | auto | 3.64 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.3.1 (0.2 holdout, FTMS) | auto (high-res) | 17.37 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.3.1 (blind, FTMS) | auto (high-res) | 18.06 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag — CUPELLA 0.3.1 (dev) | CPU 16t / mzML | 109.04 | 9,923 | 1.73% | 0.69% | 1,537 | 3.98% |
| *E. coli* top-12 — CUPELLA 0.3.1 (dev) | CPU 16t / mzML | 168.46 | 9,954 | 1.58% | 0.66% | 1,510 | 4.05% |
| *E. coli* lib-free — CUPELLA 0.3.1 (dev) | CPU 16t / mzML | 106.69 | 7,251 | 1.64% | — | 1,311 | 3.54% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | 10,016 | 0.94% | 0.94% | 1,502 | 4.91% |
| HYE 4-run — CUPELLA 0.3.1 (dev) | CPU 16t / mzML | 2010.57 | 73,426 | 1.31% | 0.30% | 8,887 | 2.16% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | 73,038 | 1.04% | 1.04% | 9,356 | 2.57% |
| HYE Gamma 2-run — CUPELLA 0.3.1 (0.1 holdout) | CPU 16t / mzML | 1134.78 | 73,161 | 1.39% | 0.24% | 8,795 | 1.91% |
| HeLa 0.5h — CUPELLA 0.3.1 (0.1 holdout) | CPU 16t / mzML | 824.74 | 33,725 | 1.29% | 0.22% | 4,410 | 1.62% |
| HeLa 1h — CUPELLA 0.3.1 (0.2 holdout) | CPU 16t / mzML | 799.78 | 50,809 | 1.32% | 0.22% | 5,480 | 1.80% |
| Yeast 1-run — CUPELLA 0.3.1 (0.2 holdout) | CPU 16t / mzML | 494.14 | 42,083 | 1.29% | 0.20% | 3,933 | 1.76% |
| Human 1-run — CUPELLA 0.3.1 (0.3 holdout) | CPU 16t / mzML | 439.08 | 57,560 | 1.38% | 0.27% | 5,959 | 2.08% |

On HYE 4-run, 0.3.1 rises from 68,828 to 73,426 unfiltered precursors (1.31% eFDP) and 72,647 protein-filtered precursors (0.30% eFDP, matched filter vs. AlphaDIA 73,038 at 1.04% eFDP), and 8,567 to 8,887 proteins (AlphaDIA master: 8,491). Wall times in Table 2 are single isolated cloud-container runs.

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with `precursor_q` and `run_precursor_q`; filter on `run_precursor_q` for per-run counts. At 1% with `protein_q <= 0.01`, HYE 4-run has 287,512 raw rows, 72,647 unique global, and 76,591 union-of-per-run (mean 55,448.5/run).

HYE Gamma has 144,495 raw rows, 72,316 unique global, and 74,280 union-of-per-run (mean 65,873.0/run). Exploris 4-run has 223,356 raw rows, 56,156 unique global, and 59,827 union-of-per-run (mean 45,659.8/run; AlphaDIA: 162,569 rows, 55,181 unique, mean 40,642/run).

### Null controls, seed spread, and shuffle invariance

Mouse Cortex DIA vs. *E. coli* + *P. furiosus* now returns 0 at both 1% and 5% FDR (down from 15 at 5% in 0.3.0). All clean negative controls and all 4 constant-density structureless DDA sizes (500 to 30,000 spectra) return 0 at 1% and 5% FDR.

| Null control | 1% FDR | 5% FDR | Protein 1% |
|---|---:|---:|---:|
| Yeast DDA vs. *A. thaliana* + *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *E. coli* | 0 | 0 | 0 |
| *E. coli* DIA vs. *P. furiosus* only (34,905 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. *A. thaliana* only (257,470 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. Yeast + *P. furiosus* (see Known issues) | 0 | 8 | 0 |
| Mouse Cortex DIA vs. *E. coli* + *P. furiosus* | 0 | 0 | 0 |
| Held-out 50 fmol r2 DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Synthetic random 500-spectrum MGF | 0 | 0 | — |
| Real yeast MS2, +7.31 Th shift | 0 | 0 | 0 |
| Real yeast MS2, -9.77 Th shift | 0 | 0 | 0 |
| Real yeast MS2, +7.31 Th + 1,000x TIC ramp | 0 | 0 | 0 |
| Structureless DDA (500 / 2,000 / 10,000 / 30,000) | 0 | 0 | 0 |

Two-run DIA rename + order reversal with MBR active (1,820,805 rows) gives `max|diff| = 0.0` for score, `precursor_q`, and `run_precursor_q`. *E. coli* 6-frag (`1t == 4t == 16t`) gives 0.0 across all rows; full Mouse Cortex (4,508,364 rows, `8t` vs. `16t`) gives `max|score diff| = 3.19e-10` and `max|q diff| = 0.0`.

### DDA phosphorylation site localization FLR (PXD007058)

DDA PTM localization math is unchanged from 0.3.0. On synthetic phosphopeptides with exact 1-based ground truth, `k_match` restricts to stoichiometry-matched PSMs (`k = k_gt`), while `raw` includes mono-phospho byproducts and -9.516 mDa sulfation adducts.

| Split & mode | Ambiguous | Top-1 acc. | Sites (1% FLR) | Emp. FLR (1%) | Sites (5% FLR) | Emp. FLR (5%) |
|---|---:|---:|---:|---:|---:|---:|
| Pools 1–3 single-pool kmatch (dev) | 321 | 90.65% | 222 | 0.90% | 275 | 3.64% |
| Pools 1–3 single-pool raw (dev) | 339 | 85.84% | 228 | 3.51% | 285 | 7.02% |
| Pools 1–3 pooled 3-run kmatch (dev) | 321 | 90.34% | 160 | 0.00% | 231 | 0.00% |
| Pools 4–5 single-pool kmatch (0.1 holdout) | 284 | 85.92% | 133 | 2.26% | 180 | 4.44% |
| Pools 4–5 pooled 2-run kmatch (0.1 holdout) | 284 | 86.62% | 141 | 1.42% | 194 | 3.09% |
| Pools 4–5 single-pool raw (0.1 holdout) | 329 | 74.16% | 148 | 12.16% | 206 | 16.50% |
| Pools 4–5 pooled 2-run raw (0.1 holdout) | 323 | 76.16% | 152 | 8.55% | 217 | 13.36% |

### Quantification and blind generalization

![Quantitative accuracy and blind generalization](figures/fig2_quantification_blind.png)

Multi-run DIA `protein_matrix` is strictly gated per run on `run_precursor_q <= fdr` (0% ungated transfer fill). Higher identification depth in 0.3.1 raises quantified counts and lowers missingness across all species on HYE 4-run, HYE Gamma, and Exploris 9-fold HYE.

| Dataset & species | Expected log2 A/B | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run Human (dev) | 0.00 | 5,252 | 0.000 | 0.191 | 7.37% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 2,059 | 1.031 | 0.257 | 18.60% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 359 | -2.042 | 0.312 | 28.88% | -2.328 | 0.407 | 22.58% |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,248 | 0.000 | 0.134 | 1.98% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 2,102 | 0.976 | 0.179 | 9.78% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 334 | -2.081 | 0.245 | 25.30% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins, unchanged from 0.3.0), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Independent open-tier benchmark (0.3.0 vs. 0.3.1)

On the open-tier DIA suite (4 datasets, 16 CPU threads, rev 2 unique precursors; these 4 sets and HeLa 0.5h guided 0.3.1 variant selection, while the sealed tier awaits post-release scoring), 0.3.1 beats AlphaDIA 2.8.0 on **4/4 datasets** for both unique protein-filtered precursors and all-foreign PG eFDP.

| Open-tier benchmark | CUPELLA 0.3.0 | AlphaDIA 2.8.0 | CUPELLA 0.3.1 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 9,949 | 7,750 | 14,259 |
| SWATH Kidney proteins (1% q) | 1,803 | 1,665 | 2,343 |
| SWATH Kidney all-foreign PG eFDP | 2.21% | 2.14% | 0.99% |
| HeLa 2h DIA all-foreign PG eFDP | 2.79% | 4.71% | 2.85% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 0.86% | — | 1.18% |
| HeLa 2h DIA pf precs | 62,284 | 63,506 | 66,272 |
| Mouse Cortex DIA all-foreign PG eFDP | 2.27% | 2.81% | 2.40% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 0.70% | — | 1.22% |
| Mouse Cortex DIA pf precs | 65,056 | 68,510 | 69,785 |
| Exploris HYE 4-run all-foreign PG eFDP | 3.02% | 2.94% | 2.73% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 1.30% | 1.82% | 1.22% |
| Exploris HYE 4-run unique pf precs | 47,705 | 55,181 | 56,156 |
| Exploris HYE 4-run `psms.tsv` (MB) | 374.20 | — | 463.44 |
| Exploris HYE 4-run wall (s) | 594.79 | 2,040.15 | 2673.28 |
| Exploris 9-fold HYE Yeast abs bias | 0.015 | 0.385 | 0.054 |
| Exploris 9-fold HYE *E. coli* abs bias | 0.175 | 0.188 | 0.182 |
| DIA MBR null absent Yeast (%) | 4.74% | — | 4.29% |
| DIA MBR null absent *E. coli* (%) | 2.17% | — | 1.91% |
| DIA MBR null absent Entrapment (k) | 68 | — | 66 |

On Exploris 9-fold HYE, quantified counts rise from 4,697 Human / 386 Yeast / 261 *E. coli* (0.3.0, missingness 7.78% / 39.13% / 36.99%) to 5,143 / 479 / 302 (missingness 5.82% / 36.96% / 36.19%), ahead of AlphaDIA on Yeast and *E. coli* (5,364 / 472 / 288).

## Known issues (0.3.1)

Compared with 0.3.0, 0.3.1 improves 77 metrics and trades 72 regressions across 334 tracked metrics (185 tied, mostly unchanged DDA/PTM/null rows; the 2 bookkeeping cap/switch flags are moved out of metrics; deterministic metrics carry spread 0):

- **DIA wall time & memory (18 runtime, 13 memory regressions):** Running a binding 4-round inner 2-fold OOF HGB budget (69/72 outer folds hit 4 rounds before `< 0.5%` stop) with all negatives (`max_fit_neg = 0`) increases DIA wall time (HYE 4-run 563.34 to 2,010.57 s; Exploris 4-run 594.79 to 2,673.28 s) and adds ~0.1–5.8 GiB RAM.
- **Compact `psms.tsv` size (2 regressions):** Under PR #9's OR-filter (`precursor_q <= eff_max_q OR run_precursor_q <= eff_max_q`) plus higher depth, Exploris 4-run `psms.tsv` grows from 374.20 to 463.44 MB (`peptides.tsv` 86.30 to 95.78 MB), still 52x smaller than 0.2.0's 24.12 GB.
- **Protein-group & precursor eFDP (20 regressions):** Open-tier all-foreign PG eFDP is 0.99% (SWATH), 2.85% (HeLa 2h), 2.40% (Mouse), and 2.73% (Exploris) — all 4 below AlphaDIA — with `PYRFU` 0.00%, 1.18%, 1.22%, and 1.22% (HeLa 2h and Mouse rose slightly vs. 0.3.0). Internal DIA PG eFDP spans 1.62%–4.05%.
- **Native decoy fairness:** Properly separated unfiltered matched-denominator `E / (D_E / 3)` spans 1.35–1.71 across rebased 0.3.1 DIA runs (`D_nf / (3T)` spans 0.33%–0.71%; SWATH 1.58, Mouse 1.42, HeLa 2h 1.61, Exploris 4-run 1.71, Gamma 1.35, *E. coli* 6f 1.67). Same-apex alias competition is tracked next.
- **Quantification tail (14 regressions) & Occam count (1):** Adding lower-abundance proteins slightly widens HYE 4-run IQRs (Human 0.187 to 0.191, Yeast 0.238 to 0.257, *E. coli* 0.305 to 0.312) and Exploris Yeast bias (0.015 to 0.054). *E. coli* top-12 protein count shifts 1,518 to 1,510.
- **Absent-species DIA MBR control:** Joint search yields 59/1,374 (4.29%) Yeast (donor-conditioned 52/1,367 = 3.80%, 7 HeLa-only), 16/838 (1.91%) *E. coli* (donor-conditioned 12/834 = 1.44%, 4 HeLa-only), and 66/102 (64.71%) Entrapment (38/66 HeLa-only with no HYE donor; pigeonhole floor >= 33.3%).
- **Seed spread (4 regressions, 5 seeds on *E. coli* 6-frag):** HGB-only pairwise flip improves 0.76% to 0.60% (any-flip 1.22%, SD 13.75 vs. 6.43). CV-fold + HGB pairwise flip is 2.33% vs. 2.13% (any-flip 4.77%, SD 55.40 vs. 16.57). Compiled Sinkhorn `decoy_seed` (5 independent seeds) gives 3.51% pairwise (7.30% any-flip, SD 28.02).
- **Wrong-species *E. coli* DIA (5% FDR):** 0 at 1%, 8 precs / 8 prots at 5% vs. Yeast + *P. furiosus* (unchanged from 0.3.0). Mouse Cortex DIA vs. *E. coli* + *P. furiosus* now returns 0/0/0 (down from 15 at 5%).
- **Binding ceilings (`HGB cap` & `oof_max`):** `converged` / `cap_hit` tracks IRLS only; `hgb_cap_hit` is `True` on 12 of 13 reported DIA sets (`False` on *E. coli* 6-frag and DDA 2 fmol). The 4-round inner-OOF ceiling (`oof_max = 4`) also binds (69/72 outer folds reach 4 rounds; uncapped `range(1,8)` runs 4–6 rounds).
- **PTM calibration & open constants (10):** DDA PTM math is unchanged from 0.3.0 (Godambe `beta_0` upper-bound clamping is tracked for 0.3.2). 10 open constants remain in `C3_CONSTANT_AUDIT.md` (4 `CLIFF/HEURISTIC`, 6 flat/infra seed-path; `max_fit_neg = 400k` and Pass-2 full-run switch eliminated; all 10 new literals `HARMLESS_FLAT`/`INFRA/TILE`).

## Documentation and citation

- `METHOD.md`: Mathematical specification and verified file:line map.
- `C3_CONSTANT_AUDIT.md`: AST/C++ literal inventory, `0.5x / 2x` sweeps, and 10 open constants.
- `CLAIM.md`: Verified contracts, trusted base, and explicit non-claims.
- `CHANGELOG.md`: Release history (0.1.0, 0.2.0, 0.3.0, and 0.3.1).
- `CITATION.cff`: Machine-readable citation metadata (Apache-2.0, Copyright 2026 Alexander Tarashansky, OpenEvidence).
