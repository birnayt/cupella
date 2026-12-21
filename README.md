# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries and no instrument-specific tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, splits narrow non-staggered guard overlaps, and runs progressive Pass-1 calibration with a derived 99.5th-percentile anchor-tail RT window for Orbitrap DIA and wide-window TOF SWATH-MS.
- **Fast rank-0-exact DDA indexing:** Flat contiguous peptide arenas and a 1/128-Da packed `uint16_t` branch-and-bound pre-filter search 137k Orbitrap spectra in 18.06 s in-process (25.67 s isolated end-to-end) on 16 CPU threads.
- **Paged DIA storage & lower peak memory:** Explicit outer-page-loop extraction (64 precursors/page), immediate chunk release during packing, streaming winner joins, and omitting the unused full `X_nl_tr` allocation (PR #13) cut `cupella.search()` peak `VmHWM` by 9.2%–31.5% across 5 paired DIA sets (up to 31.5% on Exploris 4-run) with unchanged arithmetic.
- **Dual-seed inner-OOF DIA & per-run gating:** No full-run Pass-2 binary switch; passes both `delta_rank_peak` and `delta_rank_peak_coel`, fits a binding 4-round inner 2-fold OOF HGB with iso-budget `lr = 0.20` and `_best_it // 4` trees using all negatives, and gates `protein_matrix` on `run_precursor_q`.
- **Stationary Sinkhorn DIA decoys:** 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary 20x20 Sinkhorn-Knopp transport, a probit-space 124-parameter terminal-aware Ridge `iRT` model, and an optional `decoy_seed` for multi-seed robustness tests.
- **Evidence-weighted cross-fit protein FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony with unbiased hash tie-breaking, preventing foreign orthologues from stealing shared peptides via noise-peptide counts or alphabetical order.
- **Unbiased Godambe PTM localization:** Evaluates positional isomers on a shared active-slot 7-class Bayes-factor channel universe, calibrated post-FDR with an unconditional Godambe empirical-Bayes `pAla` prior (including all-zero in-range cuts to remove truncated-Bernoulli bias).
- **Compact default output & reproducibility:** Filters exported DIA `psms.tsv` to `precursor_q <= max(fdr, 0.05) OR run_precursor_q <= max(fdr, 0.05)` (DDA uses `spectrum_q`, `peptides.tsv` uses `peptide_q`; `--all-rows` exports unfiltered) with overflow-safe `log2`-sum-exp quantification and deterministic shuffle invariance.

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
# res.psms includes decoys (is_target == False, DECOY_1..3|); there is no is_decoy or q_value column.
hits_dda = res.psms[res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.01)]  # DDA
hits_dia = res.psms[res.psms["is_target"] & (res.psms["precursor_q"] <= 0.01) & (res.psms["protein_q"] <= 0.01)]  # DIA
adata = res.to_anndata()
```

The single public entry point accepts only `(spectra, fasta=None, *, library=None, modifications=None, design=None, fdr=0.01, flr=0.01, threads=None)` with zero user-facing tuning knobs.

## Benchmarks

![Identification, speed, entrapment FDP, and PTM FLR](figures/fig1_identification_calibration.png)

All 0.3.2 DIA runs executed in fresh isolated 16-CPU cloud containers (0 GPU, 64–80 GiB RAM, `scikit-learn 1.10.0`). DDA identification math is unchanged from 0.3.1 (verified live: DDA 2 fmol 8,644/38 PSMs, 1,574/7 proteins; `null_mbr_dda` 0.0 diff across 50,690 rows).

Paired `cupella.search()` peak `VmHWM` (measured right after `search()`, before harness DataFrame sorting; `VmPeak` is omitted on this container kernel) drops vs. 0.3.1: Exploris 4-run 35.31 to 24.19 GiB (-31.5%), SWATH 31.35 to 21.57 GiB (-31.2%), HeLa 2h 28.03 to 19.95 GiB (-28.8%), and Mouse 21.30 to 19.25 GiB (-9.6%).

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 carries forward unchanged 0.3.0 DDA runs (in-process time; Cond. B 18.06 s, 2.6x vs. Sage 47.28 s; isolated end-to-end Cond. B is 25.67 s).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.3.2 (dev, ITMS) | auto | 4.30 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.3.2 (dev, ITMS) | auto | 7.58 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.3.2 (0.1 holdout) | auto | 3.21 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.3.2 (0.2 holdout) | auto | 3.64 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.3.2 (0.2 holdout, FTMS) | auto (high-res) | 17.37 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.3.2 (blind, FTMS) | auto (high-res) | 18.06 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag — CUPELLA 0.3.2 (dev) | CPU 16t / mzML | 91.50 | 9,881 | 1.62% | 0.71% | 1,542 | 4.32% |
| *E. coli* top-12 — CUPELLA 0.3.2 (dev) | CPU 16t / mzML | 158.52 | 9,997 | 1.75% | 0.66% | 1,528 | 3.76% |
| *E. coli* lib-free — CUPELLA 0.3.2 (dev) | CPU 16t / mzML | 122.38 | 7,226 | 1.43% | — | 1,296 | 3.16% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | 10,016 | 0.94% | 0.94% | 1,502 | 4.91% |
| HYE 4-run — CUPELLA 0.3.2 (dev) | CPU 16t / mzML | 1916.65 | 73,427 | 1.29% | 0.23% | 8,888 | 1.75% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | 73,038 | 1.04% | 1.04% | 9,356 | 2.57% |
| HYE Gamma 2-run — CUPELLA 0.3.2 (0.1 holdout) | CPU 16t / mzML | 935.27 | 73,222 | 1.42% | 0.27% | 8,727 | 2.16% |
| HeLa 0.5h — CUPELLA 0.3.2 (0.1 holdout) | CPU 16t / mzML | 601.60 | 33,557 | 1.24% | 0.14% | 4,372 | 1.06% |
| HeLa 1h — CUPELLA 0.3.2 (0.2 holdout) | CPU 16t / mzML | 606.82 | 50,872 | 1.30% | 0.21% | 5,488 | 1.51% |
| Yeast 1-run — CUPELLA 0.3.2 (0.2 holdout) | CPU 16t / mzML | 372.25 | 42,133 | 1.29% | 0.22% | 3,933 | 1.81% |
| Human 1-run — CUPELLA 0.3.2 (0.3 holdout) | CPU 16t / mzML | 413.92 | 57,604 | 1.31% | 0.27% | 5,953 | 2.05% |

On HYE 4-run, 0.3.2 reports 73,427 unfiltered precursors (1.29% eFDP) and 72,619 protein-filtered precursors (0.23% eFDP, matched filter vs. AlphaDIA 73,038 at 1.04% eFDP), and 8,888 proteins (1.75% PG eFDP, down from 2.16% in 0.3.1; AlphaDIA master: 8,491). Wall times in Table 2 are single isolated container runs.

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with `precursor_q` and `run_precursor_q`; filter on `run_precursor_q` for per-run counts. At 1% with `protein_q <= 0.01`, HYE 4-run has 287,321 raw rows, 72,619 unique global, and 76,670 union-of-per-run (mean 55,462.8/run).

HYE Gamma has 144,506 raw rows, 72,311 unique global, and 74,285 union-of-per-run (mean 65,871.0/run). Exploris 4-run has 224,211 raw rows, 56,385 unique global, and 60,033 union-of-per-run (mean 45,823.5/run; AlphaDIA: 162,569 rows, 55,181 unique, mean 40,642/run).

### Null controls, seed spread, and shuffle invariance

Strict never-run *P. furiosus* (`PYRFU`, 34,756 precs) and *A. thaliana* (`ARATH` excluding `PYRFU`, 257,470 precs) return 0/0/0 on 0.3.2 (`used_rescoring=False`). Mouse Cortex DIA vs. *E. coli* + *P. furiosus* returns 0/0/0, and all 4 constant-density structureless DDA sizes return 0 at 1% and 5% FDR.

| Null control | 1% FDR | 5% FDR | Protein 1% |
|---|---:|---:|---:|
| Yeast DDA vs. *A. thaliana* + *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *E. coli* | 0 | 0 | 0 |
| *E. coli* DIA vs. *P. furiosus* only (34,756 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. *A. thaliana* only (257,470 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. Yeast + *P. furiosus* (see Known issues) | 0 | 8 | 0 |
| Mouse Cortex DIA vs. *E. coli* + *P. furiosus* | 0 | 0 | 0 |
| Held-out 50 fmol r2 DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Synthetic random 500-spectrum MGF | 0 | 0 | — |
| Real yeast MS2, +7.31 Th shift | 0 | 0 | 0 |
| Real yeast MS2, -9.77 Th shift | 0 | 0 | 0 |
| Real yeast MS2, +7.31 Th + 1,000x TIC ramp | 0 | 0 | 0 |
| Structureless DDA (500 / 2,000 / 10,000 / 30,000) | 0 | 0 | 0 |

Two-run DIA rename + order reversal with MBR active (1,820,805 rows) gives `max|diff| = 0.0` for score, `precursor_q`, and `run_precursor_q`. *E. coli* 6-frag (`1t == 4t == 16t`) gives 0.0 across all rows; full Mouse Cortex (4,508,364 rows, `8t` vs. `16t`) gives `max|score diff| = 5.19e-10` and `max|q diff| = 0.0`.

### DDA phosphorylation site localization FLR (PXD007058)

Removing the `any_hit` filter from the Godambe sandwich eliminates `beta_0 = 1.0` upper-bound clamping across all 12 tested runs (unmodified *E. coli* 1.000 to 0.754; all phospho pools 0.43–0.57) and trims false calls on 5 of 7 internal slices at unchanged top-1 accuracy.

| Split & mode | Ambiguous | Top-1 acc. | Sites (1% FLR) | Emp. FLR (1%) | Sites (5% FLR) | Emp. FLR (5%) |
|---|---:|---:|---:|---:|---:|---:|
| Pools 1–3 single-pool kmatch (dev) | 321 | 90.65% | 220 | 0.91% | 273 | 3.66% |
| Pools 1–3 single-pool raw (dev) | 339 | 85.84% | 225 | 3.11% | 283 | 7.07% |
| Pools 1–3 pooled 3-run kmatch (dev) | 321 | 90.34% | 156 | 0.00% | 230 | 0.00% |
| Pools 4–5 single-pool kmatch (0.1 holdout) | 284 | 85.92% | 132 | 2.27% | 179 | 3.91% |
| Pools 4–5 pooled 2-run kmatch (0.1 holdout) | 284 | 86.62% | 139 | 1.44% | 192 | 2.60% |
| Pools 4–5 single-pool raw (0.1 holdout) | 329 | 74.16% | 145 | 11.03% | 204 | 15.69% |
| Pools 4–5 pooled 2-run raw (0.1 holdout) | 323 | 76.16% | 150 | 8.67% | 215 | 13.02% |

### Quantification and blind generalization

![Quantitative accuracy and blind generalization](figures/fig2_quantification_blind.png)

Multi-run DIA `protein_matrix` is strictly gated per run on `run_precursor_q <= fdr` (0% ungated transfer fill).

| Dataset & species | Expected log2 A/B | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run Human (dev) | 0.00 | 5,246 | 0.000 | 0.189 | 7.19% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 2,060 | 1.032 | 0.255 | 18.99% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 367 | -2.036 | 0.317 | 28.71% | -2.328 | 0.407 | 22.58% |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,215 | 0.000 | 0.133 | 2.05% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 2,087 | 0.976 | 0.179 | 9.49% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 346 | -2.087 | 0.241 | 24.56% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins, unchanged from 0.3.0), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Open-tier benchmark (0.3.1 vs. 0.3.2)

On the open-tier DIA suite (4 datasets, 16 CPU threads, rev 2 unique precursors; guided 0.3.1/0.3.2 design; 0.3.1 scored 8W/2T/2L on the unseen sealed tier, see release notes for 0.3.2), 0.3.2 leads AlphaDIA 2.8.0 on **4/4 datasets** for unique protein-filtered precursors and all-foreign PG eFDP, with Exploris 4-run at 1,621 s (faster than AlphaDIA GPU 2,040 s).

| Open-tier benchmark | CUPELLA 0.3.1 | AlphaDIA 2.8.0 | CUPELLA 0.3.2 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 14,259 | 7,750 | 14,052 |
| SWATH Kidney proteins (1% q) | 2,343 | 1,665 | 2,314 |
| SWATH Kidney all-foreign PG eFDP | 0.99% | 2.14% | 1.27% |
| HeLa 2h DIA pf precs | 66,272 | 63,506 | 66,308 |
| HeLa 2h DIA proteins (1% q) | 6,535 | 7,218 | 6,540 |
| HeLa 2h DIA all-foreign PG eFDP | 2.85% | 4.71% | 2.91% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 1.18% | — | 1.34% |
| Mouse Cortex DIA pf precs | 69,785 | 68,510 | 69,880 |
| Mouse Cortex DIA proteins (1% q) | 6,971 | 7,925 | 7,005 |
| Mouse Cortex DIA all-foreign PG eFDP | 2.40% | 2.81% | 2.69% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 1.22% | — | 1.35% |
| Exploris HYE 4-run unique pf precs | 56,156 | 55,181 | 56,385 |
| Exploris HYE 4-run proteins (1% q) | 7,906 | 7,970 | 7,904 |
| Exploris HYE 4-run all-foreign PG eFDP | 2.73% | 2.94% | 2.83% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 1.22% | 1.82% | 0.41% |
| Exploris HYE 4-run `psms.tsv` (MiB) | 463.44 | — | 463.34 |
| Exploris HYE 4-run wall (s) | 2,673.28 | 2,040.15 | 1,620.96 |
| Exploris 9-fold HYE Yeast abs bias | 0.054 | 0.385 | 0.057 |
| Exploris 9-fold HYE *E. coli* abs bias | 0.182 | 0.188 | 0.172 |
| DIA MBR null absent Yeast (%) | 4.29% | — | 4.62% |
| DIA MBR null absent *E. coli* (%) | 1.91% | — | 2.15% |
| DIA MBR null absent Entrapment (k) | 66 | — | 70 |

Exploris 4-run `psms.tsv` is 463.34 MiB (485.85 decimal MB; `peptides.tsv` 95.78 MiB / 100.43 MB). On Exploris 9-fold HYE, quantified counts are 5,144 Human / 480 Yeast / 309 *E. coli* (missingness 5.88% / 37.11% / 35.73%; AlphaDIA: 5,364 / 472 / 288). Protein-group eFDP counts strictly foreign groups; 3-group ambiguous target+entrapment ties follow the standard conservative rev-2 exclusion.

## Known issues (0.3.2)
This release includes community PRs #12 (design-table `run_id` validation by `@kvnloo`) and #13 (bit-identical `X_nl_tr` allocation removal by `@birnayt`).

Compared with 0.3.1, 0.3.2 improves 105 metrics and trades 82 regressions across 346 tracked metrics (159 tied; 0 keys dropped from 0.3.1; 0 memory regressions; deterministic metrics carry spread 0):

- **PTM yield without `pAla` (25 PTM regressions):** Unconditional Godambe drops `beta_0` 0.51–0.83 to 0.43–0.57 (unmodified *E. coli* 1.000 to 0.754). Under `--mod Phospho@STY` alone, open sites move 196/4 to 170/4 (pool1 72 to 62, pool3 94 to 81, EThcD 30 to 27; above 0.2.0's 155); pools 4–5 raw 148/18 to 145/16, matched 5% 180/8 to 179/7; unmodified *E. coli* 6 to 5 (1%).
- **Open-tier DIA protein counts & eFDP (17 eFDP, 10 depth regressions):** CUPELLA trails AlphaDIA on Orbitrap protein-group counts (HeLa 2h 6,540 vs. 7,218; Mouse 7,005 vs. 7,925; Exploris 7,904 vs. 7,970) while holding strictly lower PG eFDP on all 4 sets. SWATH shifts 14,259 to 14,052 (0.00% PYRFU); Exploris PYRFU drops 1.22% to 0.41%.
- **Absent-species DIA MBR control (3 regressions):** Joint search yields 64/1,385 (4.62%) Yeast (donor-conditioned 53/1,374 = 3.86%, 11 HeLa-only), 18/838 (2.15%) *E. coli* (donor-conditioned 14/834 = 1.68%, 4 HeLa-only), and 70/102 (68.63%) Entrapment (44/70 HeLa-only).
- **Seed spread (5 regressions, 5 seeds on *E. coli* 6-frag):** HGB-only SD improves 13.75 to 8.62 (pairwise 0.60% to 0.61%); fold+HGB SD improves 55.40 to 22.84 (pairwise 2.33% to 2.27%). Compiled Sinkhorn `decoy_seed` (5 seeds) gives 3.53% pairwise (SD 29.25 vs. 28.02).
- **Quantification variance (15) & single-container timing noise (7):** Small shifts in HYE4/Gamma/Exploris tail IQRs and missingness (HYE4 *E. coli* count rises 359 to 367, Gamma 334 to 346). Library-load timings reflect single-container I/O variance.
- **Native decoy fairness & binding ceilings:** Unfiltered `E / (D_E / 3)` is 1.23 (HYE4), 1.40 (Gamma), 1.54 (SWATH), 1.68 (Exploris 4-run). Both `HGB cap = 600` (12/13 DIA sets) and `oof_max = 4` (binding 4-round budget) remain binding ceilings.
- **Wrong-species *E. coli* DIA (5% FDR):** 0 at 1%, 8 precs / 8 prots at 5% vs. Yeast + *P. furiosus* (unchanged). Mouse Cortex vs. *E. coli* + *P. furiosus* stays 0/0/0.
- **Paged DIA storage claim scope & open constants (10):** Paged storage is claimed strictly for lower peak memory (an earlier 4-slot geometric-growth TOF crash pattern lacks a native `gdb` backtrace, so crash elimination is not claimed). 10 open constants remain in `C3_CONSTANT_AUDIT.md`.

## Documentation and citation

- `METHOD.md`: Mathematical specification and verified file:line map.
- `C3_CONSTANT_AUDIT.md`: AST/C++ literal inventory, `0.5x / 2x` sweeps, and 10 open constants.
- `CLAIM.md`: Verified contracts, trusted base, and explicit non-claims.
- `CHANGELOG.md`: Release history (0.1.0, 0.2.0, 0.3.0, 0.3.1, and 0.3.2).
- `CITATION.cff`: Machine-readable citation metadata (Apache-2.0, Copyright 2026 Alexander Tarashansky, OpenEvidence).
