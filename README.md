# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries and no instrument-specific tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, splits narrow non-staggered guard overlaps, and runs progressive Pass-1 calibration with unified dual-seed selection (no count-gated estimator swap) for both Orbitrap DIA and wide-window TOF SWATH-MS.
- **Fast rank-0-exact DDA indexing:** Flat contiguous peptide arenas and a 1/128-Da packed `uint16_t` branch-and-bound pre-filter search 137k Orbitrap spectra in 18.06 s in-process (25.67 s isolated end-to-end) on 16 CPU threads.
- **High-throughput DIA & per-run gating:** Parallel C++20 `mmap` TSV loader, cached SoA 0.02-Da run indices, deterministic early-stopping HGB rescoring, symmetric cross-run MBR, and strict per-run `run_precursor_q` gating of `protein_matrix`.
- **Stationary Sinkhorn DIA decoys:** 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary 20x20 Sinkhorn-Knopp transport and a probit-space 124-parameter terminal-aware Ridge `iRT` model (Fisher-Yates shuffles for DDA).
- **Evidence-weighted cross-fit protein FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony with unbiased hash tie-breaking, preventing foreign orthologues from stealing shared peptides via noise-peptide counts or alphabetical order.
- **Calibrated DDA and DIA PTM localization:** Evaluates positional isomers on a shared active-slot 7-class Bayes-factor channel universe, calibrated post-FDR with a derived Godambe composite-likelihood empirical-Bayes `pAla` prior.
- **Empirical-Bayes pairwise-Laplacian quantification:** Non-iterative two-stage batch C++20 estimator (0 non-converged precursors; `<= 6.3e-15` max rel. diff on 3,000 real precursors) with downstream MaxLFQ rollup and optional `AnnData` (`.h5ad`) export.
- **Compact default output & reproducibility:** Filters exported `psms.tsv` and `peptides.tsv` to `q <= max(fdr, 0.05)` by default (use `--all-rows` for unfiltered output; in-memory DataFrames stay unfiltered) with bit-identical shuffle and thread-count invariance.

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

All 9 paired 0.2.0 vs. 0.3.0 DIA wall-clock and peak-RSS runs executed in fresh isolated 16-CPU cloud containers (0 GPU, matching `st_dev`). DDA runs executed on a dedicated 32-vCPU x86_64 host (16 CPU threads); Sage 2/25 fmol, Comet, and AlphaDIA (HDF) are from the prior 32-vCPU host.

Same-hardware 16-CPU isolated peak RAM is 37,386 MB on HYE 4-run (down from 49,221 MB, -24.0%), 25,568 MB on HYE Gamma (down from 32,995 MB, -22.5%), 18,884 MB on Human 1-run DIA (down from 24,126 MB, -21.7%), and 5,772 MB on HYE Cond. B DDA (down from 8,204 MB, -29.6%).

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 shows in-process search time (Cond. B 18.06 s, 2.6x vs. Sage 47.28 s); isolated end-to-end Cond. B is 25.67 s (1.84x vs. Sage, down from 82.48 s in 0.2.0).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.3.0 (dev, ITMS) | auto | 4.30 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.3.0 (dev, ITMS) | auto | 7.58 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.3.0 (0.1 holdout) | auto | 3.21 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.3.0 (0.2 holdout) | auto | 3.64 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.3.0 (0.2 holdout, FTMS) | auto (high-res) | 17.37 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.3.0 (blind, FTMS) | auto (high-res) | 18.06 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Anchors | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---|---:|---:|---|
| *E. coli* 6-frag — CUPELLA 0.3.0 (dev) | CPU 16t / mzML | 46.48 | 1,019 | 9,713 | 1.77% (1.26% nCO, 1.00% PY) | 0.80% | 1,512 | 4.52% (2.59% nCO, 1.89% PY) |
| *E. coli* top-12 — CUPELLA 0.3.0 (dev) | CPU 16t / mzML | 73.20 | 1,074 | 9,813 | 1.83% (1.31% nCO, 0.99% PY) | 0.59% | 1,518 | 3.55% (1.61% nCO, 1.47% PY) |
| *E. coli* lib-free — CUPELLA 0.3.0 (dev) | CPU 16t / mzML | 73.21 | — | 6,814 | 1.24% | — | 1,260 | 2.96% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | — | 10,016 | 0.94% | 0.94% | 1,502 (1,492 master) | 4.91% (2.85% nCO, 1.06% PY) |
| HYE 4-run — CUPELLA 0.3.0 (dev) | CPU 16t / mzML | 563.34 | 1,781–2,775 | 68,828 | 1.35% | 0.26% | 8,567 | 1.92% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | — | 73,038 | 1.04% | 1.04% | 9,356 (8,491 master) | 2.57% (2.86% master) |
| HYE Gamma 2-run — CUPELLA 0.3.0 (0.1 holdout) | CPU 16t / mzML | 334.67 | — | 68,961 | 1.50% | 0.26% | 8,544 | 1.96% |
| HeLa 0.5h — CUPELLA 0.3.0 (0.1 holdout) | CPU 16t / mzML | 251.68 | 1,847 | 27,645 | 1.26% | 0.19% | 4,017 | 1.32% |
| HeLa 1h — CUPELLA 0.3.0 (0.2 holdout) | CPU 16t / mzML | 168.88 | 1,673 | 47,056 | 1.42% | 0.19% | 5,251 | 1.32% |
| Yeast 1-run — CUPELLA 0.3.0 (0.2 holdout) | CPU 16t / mzML | 183.13 | 1,796 | 39,805 | 1.26% (1.24% nCO, 0.71% PY) | 0.26% | 3,864 | 2.32% (2.17% nCO, 0.53% PY) |
| Human 1-run — CUPELLA 0.3.0 (blind) | CPU 16t / mzML | 218.00 | 2,496 | 55,136 | 1.21% | 0.20% | 5,780 | 1.59% |

On HYE 4-run (same-hardware 16-CPU), the 3.1 GB library loads in 14.75 s (down from 38.41 s) and search takes 563.34 s (down from 821.48 s, 1.46x faster). Of the +1,629 precursor gain over 0.2.0 (67,199 to 68,828), +1,054 came from the Sinkhorn/MBR core (68,253 in 330 s on the 32-vCPU host) and +575 from early-stopping HGB + dual-seed selection.

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with experiment-wide `precursor_q` and per-run `run_precursor_q`; filter on `run_precursor_q` for per-run counts. At 1% with `protein_q <= 0.01`, HYE 4-run has 270,011 raw rows, 68,169 unique global precursors, and 71,778 unique union-of-per-run precursors (mean 51,897/run).

HYE Gamma has 136,422 raw rows, 68,282 unique global, and 70,012 unique union-of-per-run (mean 61,992/run). Exploris 4-run has 189,774 raw rows, 47,705 unique global, and 50,193 unique union-of-per-run (mean 37,951/run; AlphaDIA: 162,569 rows, 55,181 unique, mean 40,642/run).

### Null controls, seed spread, and shuffle invariance

All 10 clean negative controls return 0 at both 1% and 5% nominal FDR (including never-run *P. furiosus* and *A. thaliana* DIA libraries, plus three 12,513-spectrum real-yeast precursor-shifted nulls). All 4 constant-density structureless DDA sizes (500 to 30,000 spectra) return 0 at 1% and 5%.

| Null control | 1% FDR | 5% FDR | Protein 1% |
|---|---:|---:|---:|
| Yeast DDA vs. *A. thaliana* + *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *E. coli* | 0 | 0 | 0 |
| *E. coli* DIA vs. *P. furiosus* only (34,756 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. *A. thaliana* only (257,540 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. Yeast + *P. furiosus* (see Known issues) | 0 | 8 | 0 |
| Mouse Cortex DIA vs. *E. coli* + *P. furiosus* (see Known issues) | 0 | 15 | 0 |
| Held-out 50 fmol r2 DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Synthetic random 500-spectrum MGF | 0 | 0 | — |
| Real yeast MS2, +7.31 Th shift | 0 | 0 | 0 |
| Real yeast MS2, -9.77 Th shift | 0 | 0 | 0 |
| Real yeast MS2, +7.31 Th + 1,000x TIC ramp | 0 | 0 | 0 |
| Structureless DDA (500 / 2,000 / 10,000 / 30,000) | 0 | 0 | 0 |

Two-run DIA rename + order reversal with MBR active (1,769,904 rows) gives maximum score and `q`-value difference 0.0, as do FASTA, TSV row/column, and MGF spectrum/peak shuffles. In the 160-replicate exchangeable simulation (100 true + 6,000 null proteins), mean FDP is 0.43% at nominal 1% and 4.06% at nominal 5%.

### DDA phosphorylation site localization FLR (PXD007058)

On synthetic phosphopeptides with exact 1-based ground truth, `k_match` restricts to stoichiometry-matched PSMs (`k = k_gt`), while `raw` includes incomplete-synthesis mono-phospho byproducts and -9.516 mDa sulfation adducts.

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

In 0.3.0, multi-run DIA `protein_matrix` is strictly gated per run on `run_precursor_q <= fdr` (0% ungated transfer fill), making missingness directly comparable to AlphaDIA's per-run filtering.

Across shared HYE 4-run proteins, CUPELLA tracks both yeast (+1.034 vs. AlphaDIA +1.213; IQR 0.227 vs. 0.293, n = 1,760) and *E. coli* (-2.032 vs. -2.320; IQR 0.279 vs. 0.383, n = 302).

| Dataset & species | Expected log2 A/B | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run Human (dev) | 0.00 | 5,059 | 0.000 | 0.187 | 7.96% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 1,896 | 1.031 | 0.238 | 20.53% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 331 | -2.029 | 0.305 | 29.39% | -2.328 | 0.407 | 22.58% |
| HYE 4-run *E. coli* shared (dev) | -2.00 | 302 | -2.032 | 0.279 | — | -2.320 | 0.383 | — |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,065 | 0.000 | 0.132 | 2.45% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 1,944 | 0.977 | 0.167 | 10.95% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 318 | -2.093 | 0.235 | 26.05% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Independent open-tier benchmark (0.2.0 vs. 0.3.0)

On the frozen independent open-tier suite (16 unique datasets + 8 nulls, 16 CPU threads), 0.3.0 records 7W/1T/1L unique on DDA (±2% band), 3W/0T/0L on DDA PTM vs. pyAscore (196 sites at 2.04% FLR vs. 155 at 3.23%), and 1W/1T/2L on DIA unique protein-filtered precursors vs. AlphaDIA 2.8.0 (SWATH win, HeLa 2h tie, Mouse and Exploris behind).

| Open-tier benchmark | CUPELLA 0.2.0 | AlphaDIA 2.8.0 | CUPELLA 0.3.0 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 0 | 7,750 | 9,949 |
| SWATH Kidney proteins (1% q) | 123 | 1,665 | 1,803 |
| HeLa 2h DIA all-foreign PG eFDP | 8.91% | 4.71% | 2.79% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 3.62% | — | 0.86% |
| HeLa 2h DIA pf precs | 61,024 | 63,506 | 62,284 |
| Mouse Cortex DIA all-foreign PG eFDP | 7.00% | 2.81% | 2.27% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 1.41% | — | 0.70% |
| Mouse Cortex DIA pf precs | 61,193 | 68,510 | 65,056 |
| Exploris HYE 4-run all-foreign PG eFDP | 7.73% | 2.94% | 3.02% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 2.92% | 1.82% | 1.30% |
| Exploris HYE 4-run unique pf precs | 43,653 | 55,181 | 47,705 |
| Exploris HYE 4-run `psms.tsv` (MB) | 24,699 | — | 374.20 |
| Exploris HYE 4-run wall (s) | 2,545.85 | 2,040.15 | 594.79 |
| Exploris 9-fold HYE Yeast abs bias | 1.019 | 0.385 | 0.015 |
| Exploris 9-fold HYE *E. coli* abs bias | 1.582 | 0.188 | 0.175 |
| DIA MBR null absent Yeast (%) | 99.91% | — | 4.74% |
| DIA MBR null absent *E. coli* (%) | 99.74% | — | 2.17% |
| DIA MBR null absent Entrapment (k) | 282 | — | 68 |

On Exploris 9-fold HYE, per-run gating trims quantified counts from 5,038 Human / 1,243 Yeast / 797 *E. coli* (0.2.0, ungated missingness 0.05% / 1.06% / 0.59%) to 4,697 / 386 / 261 (missingness 7.78% / 39.13% / 36.99%), comparable to AlphaDIA (5,364 / 472 / 288; missingness 5.29% / 34.88% / 33.67%).

## Known issues (0.3.0)

Compared with 0.2.0, 0.3.0 improves 175 metrics and trades 113 regressions across 351 tracked metrics (63 tied; deterministic metrics carry spread 0):

- **DIA depth vs. AlphaDIA (1W/1T/2L):** Ahead on SWATH Kidney (9,949 vs. 7,750 unique pf precs), tied on HeLa 2h (62,284 vs. 63,506, -1.9%), and behind on Mouse Cortex (65,056 vs. 68,510, -5.0%) and Exploris 4-run (47,705 vs. 55,181, -13.5%; union-of-per-run 50,193 vs. 55,181). 72%–88% of lost single-run targets share the same apex with `q > 0.01`.
- **Protein-group eFDP above nominal 1%:** Open-tier all-foreign PG eFDP is 2.21% (SWATH), 2.79% (HeLa 2h, below AlphaDIA 4.71%), 2.27% (Mouse, below 2.81%), and 3.02% (Exploris, slightly above 2.94%); strictly archaeal `PYRFU` is 0.00%, 0.86%, 0.70%, and 1.30%. Internal DDA spans 0.81%–1.60% (0.2.0: 1.06%–1.60%); internal DIA all-entrapment spans 1.32%–4.52% (0.2.0: 1.90%–3.40%).
- **Absent-species DIA MBR control:** Joint search of 2 Exploris HYE runs + pure HeLa 2h yields 57/1,203 (4.74%) Yeast, 16/737 (2.17%) *E. coli*, and 68/98 (69.39%) Entrapment in HeLa. HeLa alone yields 33 Yeast, 9 *E. coli*, and 69 Entrapment (net +24 Yeast, +7 *E. coli*, 0 Entrapment; by pigeonhole, `ENTRAP` mean across 3 runs is >= 33.3%).
- **Per-run gating vs. missingness:** HYE 4-run missingness rises from 0.15%–0.50% (ungated broadcast fault in 0.2.0) to 7.96%–29.39% (like-for-like with AlphaDIA 6.23%–22.58%), and quantified counts drop accordingly (0% ungated transfer fill).
- **Seed spread (DDA & DIA, 5 seeds):** DDA 2 fmol mean pairwise flip share is 1.25% (any-flip 2.56%; T+E SD 14.57 vs. 8.47 in 0.2.0). DIA *E. coli* 6-frag apples-to-apples HGB-only is 0.76% pairwise (SD 6.43) vs. 0.2.0 0.82% (SD 13.90; 0.2.0 hardcoded inline DIA folds). Perturbing both CV folds and HGB in 0.3.0 gives 2.13% pairwise (4.27% any-flip, SD 16.57; 2.04% with HGB pinned to 200 trees).
- **Wrong-species *E. coli* DIA (5% FDR):** 0 at 1%, 8 precs / 8 prots at 5% vs. Yeast + *P. furiosus* (83.3%/16.7% DB share; 8/8 yeast, 6/8 match `AIF_Yeast_01` within 1.6 min RT; `0.833^8 = 0.23`).
- **Wrong-species Mouse DIA (5% FDR):** 0 at 1%, 15 precs / 0 prots at 5% vs. *E. coli* + *P. furiosus* (70.0%/30.0% DB share; 10 *E. coli*, 5 *P. furiosus*; 9 exact I/L mouse matches, 6 unconfirmed: 3 each).
- **HeLa 0.5h & Pass-2 dual-seed choice:** Unified Pass-2 selection chose `coel` narrowly on HeLa 0.5h (5,684 vs. 5,406), dropping it 29,540 to 27,645 precs; it also fired on all 4 Exploris runs. Passing both delta-rank features into the rescorer (eliminating the binary switch) is targeted for 0.3.1.
- **Binding 600-tree HGB ceiling:** `converged` / `cap_hit` tracks L2 logistic IRLS only. The 600-tree HGB ceiling binds on deep DIA (8/9 folds hit 600 on Mouse [600,600,600], HeLa 2h [600,600,600], SWATH [600,500,600]; flat 0.4% outcome across 300/600/1,200). `hgb_selected_iters` is logged per run.
- **Quantification & PTM tradeoffs:** Yeast median is 1.031 (vs. 1.001; Gamma 0.977 vs. 1.007) while all three IQRs tighten. Open PTM top-1 drops on 3/3 runs (0.9103->0.8931, 0.9440->0.9118, 0.9000->0.8780) while 1% sites rise 155 to 196; dev `k_match` shifts 226 to 222.
- **DDA & Occam tradeoffs:** Open DDA PSMs slip on 3/9 unique runs (-1, -8, -86) and entrapment rises on 4/9. Evidence-weighted Occam trims zero-unique-peptide splits (`prot_T`) and raises *E. coli* 6-frag PG eFDP 3.19% to 4.52% (PY 1.89%).
- **Open constants (10) & scope:** 10 open constants remain (4 `CLIFF/HEURISTIC`: `ms2_rho_ref`, `ms2_rho_mult` ceiling, `pre_tol` multiplier, `rt_w_coel`; plus 6 flat/infra seed-path constants). Proprietary `.raw`/`.wiff`/`.d` files require conversion; no EThcD `c/z` ions or TMT/SILAC; compiled decoy seed is not yet varied.

## Documentation and citation

- `METHOD.md`: Mathematical specification and verified file:line map.
- `C3_CONSTANT_AUDIT.md`: AST/C++ literal inventory, `0.5x / 2x` sweeps, and 10 open constants.
- `CLAIM.md`: Verified contracts, trusted base, and explicit non-claims.
- `CHANGELOG.md`: Release history (0.1.0, 0.2.0, and 0.3.0).
- `CITATION.cff`: Machine-readable citation metadata (Apache-2.0, Copyright 2026 Alexander Tarashansky, OpenEvidence).
