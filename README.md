# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, DDA PTM site localization, and protein quantification.

A single unified pipeline reads open `.mzML` and `.mgf` spectra, self-calibrates instrument resolution, mass drift, retention time, and chromatographic peak width directly from each run, and exports TSV tables plus `AnnData` (`.h5ad`) matrices.

## Why CUPELLA

Closed-source or academic-only engines dominate routine proteomics, and standard target-decoy scoring routinely understates true false-discovery rates in DIA, protein-group, and PTM-site benchmarks.

CUPELLA requires zero manual tolerance, retention-time, peak-width, or regularization knobs. Its public entry point accepts only biological inputs, target error rates, and a thread count:

```python
import cupella

result = cupella.search(
    spectra=["run_a.mzML", "run_b.mzML"],
    fasta="proteome.fasta",
    library="predicted_library.tsv",  # omit for DDA or weight-free library-free DIA
    modifications=["Oxidation@M"],    # add "Phospho@STY", "pAla" for phosphorylation
    fdr=0.01,
    flr=0.01,
)
result.write("out/", write_h5ad=True)
```

## Key capabilities

- **Automatic run self-calibration:** Detects DIA vs. DDA from isolation-window tiling and high-resolution (FTMS/TOF) vs. ion-trap MS2 from empirical peak spacing, then estimates mass shift, individual-fragment scale, isotope priors, and peak width directly from each run.
- **Fast C++20 core (CPU, optional OpenMP):** Reads 1.4 GB `.mzML` files in seconds with zero external vendor runtime, using disjoint-slice parallelism that is bit-identical across thread counts (1 vs. 8 and 8 vs. 16 threads verified).
- **Exact paired Multi-Knockoff+ FDR:** Competes each target against 3 collision-free paired decoys (Fisher-Yates interior shuffles for DDA; stationary-preserving antithetic cyclic-CDF terminal mutations with precursor m/z conservation for DIA).
- **Laplace-Bayes picked protein groups:** Combines monotone isotonic single-peptide PEPs via 8-point Gauss-Legendre integration over a uniform Beta prior, yielding empirical-Bayes (approximate) protein-group FDR that eliminates length-amplification bias.
- **Calibrated DDA PTM site localization:** Evaluates candidate positional isomers on a shared active-slot 7-class Bayes-factor channel universe (intact ions, H3PO4 vs. H2O losses, HPO3 loss, and pY immonium at 216.0420 Da), calibrated post-FDR with regularized pAla temperature scaling.
- **Interference-robust MaxLFQ quantification:** Integrates peak-followed MS1 XIC areas for DDA and cross-run Cauchy-weighted fragment areas for DIA, followed by pairwise median-ratio delayed normalization and `AnnData` export.

## Installation

```bash
pip install cupella
# Optional AnnData (.h5ad) export
pip install "cupella[anndata]"
```

Building from source requires a C++20 compiler, `zlib`, and `pybind11`. OpenMP is probed automatically at build time and degrades cleanly to single-threaded execution when absent (such as default Apple Clang on macOS).

## Command-line usage

```bash
cupella search run1.mzML run2.mzML \
  --fasta proteome.fasta \
  --library library.tsv \
  --out results/ \
  --h5ad
```

All outputs are written atomically via temporary files and `os.replace`, and CUPELLA exits with code 2 without modifying the target if asked to overwrite an existing symlink or parse a truncated spectrum file.

## Benchmark results

All benchmark metrics below are read from `benchmarks/numbers.json` and evaluated on public PRIDE datasets using orthogonal foreign-species entrapment databases (*Arabidopsis thaliana* and *Pyrococcus furiosus*, I/L-normalized overlap removed) with the Wen et al. combined entrapment FDP estimator (`eFDP_comb`).

All CUPELLA runs use CPU only (16 threads on an AMD x86_64 host, zero GPU) with zero tuning knobs. Incumbent runs use their published Linux binaries on the exact same files and search spaces, with hardware and input format listed explicitly.

![CUPELLA identification sensitivity, speed, entrapment FDP calibration, null controls, and PTM FLR calibration](figures/fig1_identification_calibration.png)

### DDA identification and speed (PXD002099, yeast + UPS1)

Note that PXD002099 uses ion-trap MS2 spectra; Sage and Comet+Percolator were manually configured with ion-trap fragment tolerances, whereas CUPELLA auto-detected ion-trap resolution automatically.

| Dataset (split) | Method | Config | Hardware | Input | Wall (s) | PSM (1% q) | PSM eFDP | Peptide (1% q) | Protein (1% q) | Prot eFDP |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2 fmol (dev) | CUPELLA 0.1.0 | Zero tuning knobs | CPU 16t | mzML | 5.09 | 8,666 | 1.19% | 7,154 | 1,583 | 1.42% |
| 2 fmol (dev) | Sage 0.14.6 | Manual ITMS ±0.5 Da | CPU 16t | mzML | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| 2 fmol (dev) | Sage 0.14.6 | Default FTMS ±20 ppm | CPU 16t | mzML | — | 452 | 2.14% | — | — | — |
| 2 fmol (dev) | Comet + Percolator | Manual bin 1.0005 | CPU 16t | mzML | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| 3-run 2/10/50 (dev) | CUPELLA 0.1.0 | Zero tuning knobs | CPU 16t | mzML | 11.89 | 23,215 | 1.20% | 9,187 | 1,646 | 1.14% |
| 3-run 2/10/50 (dev) | Sage 0.14.6 | Manual ITMS ±0.5 Da | CPU 16t | mzML | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| 25 fmol (blind) | CUPELLA 0.1.0 | Zero tuning knobs | CPU 16t | mzML | 4.23 | 6,944 | 1.01% | 5,298 | 1,070 | 1.40% |
| 25 fmol (blind) | Sage 0.14.6 | Manual ITMS ±0.5 Da | CPU 16t | mzML | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |

### DIA identification and entrapment calibration (PXD028735, PXD005573)

Both CUPELLA and AlphaDIA 2.8.0 searched identical PeptDeep-predicted spectral libraries with zero unmapped entries. On *E. coli*, raw and non-carryover (`nHY`, excluding conserved human/yeast LC-column carryover such as histone H3, EF1A, and ubiquitin) FDPs are shown together.

AlphaDIA timed out after 1,200 s loading the 1.4 GB `.mzML` directly and was therefore timed from pre-converted HDF on the same host (NVIDIA H100 available for AlphaDIA's PyTorch stack).

| Dataset (split) | Method | Hardware | Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot (1% q) | Prot eFDP (raw) | Prot eFDP (nHY / PY) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 1-run (dev) | CUPELLA 0.1.0 | CPU 16t | mzML | 49.66 | 9,621 | 2.53% (2.00% nHY) | 1,506 | 3.45% | 1.62% / 0.85% |
| *E. coli* 1-run (dev) | AlphaDIA 2.8.0 | CPU + H100 host | HDF | 196.37 | 10,016 | 0.94% (0.54% nHY) | 1,502 | 4.91% | 2.85% / 1.06% |
| HYE 4-run (dev) | CUPELLA 0.1.0 | CPU 16t | mzML | 738.08 | 64,486 | 1.90% | 8,489 | 2.54% | — |
| HYE 4-run (dev) | AlphaDIA 2.8.0 | CPU + H100 host | HDF | 870.20 | 73,038 | 1.04% | 9,356 | 2.57% | — |
| HeLa 30-min (blind) | CUPELLA 0.1.0 | CPU 16t | mzML | 295.95 | 21,007 | 1.52% | 3,511 | 3.00% | — |
| HYE Gamma 2-run (blind) | CUPELLA 0.1.0 | CPU 16t | mzML | 426.91 | 65,476 | 1.80% | 8,394 | 2.39% | — |

On the blind 30-min HeLa DIA run, Pass-1 calibration yielded 0 anchors, so Pass 2 ran automatically on fixed wide defaults (20 ppm MS2, 15 ppm MS1, full RT span).

### Wrong-species null controls (1% nominal q-value)

| Control | Acquisition | Decoy/null database | CUPELLA 1% IDs | Notes |
|---|---|---|---|---|
| Yeast+UPS1 spectra | DDA | *A. thaliana* + *P. furiosus* | 0 | 0 PSM, 0 protein; Sage also 0 |
| Yeast+UPS1 spectra | DDA | *P. furiosus* only | 0 | 0 PSM, 0 protein (0 at 5%) |
| Yeast+UPS1 spectra | DDA | *E. coli* only | 0 | 0 PSM, 0 protein (0 at 5%) |
| *E. coli* spectra | DIA | Yeast + *P. furiosus* | 0 | 0 precursor, 0 protein (7 at 5% from carryover) |
| Synthetic 500-spec MGF | DDA | 48 UPS1 proteins | 0 | Pure random-peak control (0 at 5%) |

### DDA phosphorylation site localization FLR (PXD007058)

Evaluated against exact 1-based synthetic phosphopeptide ground truth (168/179 ambiguous S/T/Y entries). Following the Ferries et al. stoichiometry protocol, `k_match` restricts to identifications matching the nominal phospho count.

All 9 mono-phospho mismatches in dev pools 1–3 (and 14/18 in blind pools 4–5) are exact subsets of their di-phospho targets; raw unfiltered counts are listed alongside for completeness.

| Split | Mode | Ambiguous | Top-1 acc | n at 1% FLR | Emp FLR (1%) | n at 5% FLR | Emp FLR (5%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Pools 1–3 (dev) | Single-pool (`k_match`) | 322 | 90.37% | 227 | 0.88% | 273 | 3.66% |
| Pools 1–3 (dev) | Pooled 3-run (`k_match`) | 320 | 90.31% | 155 | 0.00% | 227 | 0.00% |
| Pools 1–3 (dev) | Single-pool (raw incl. mismatch) | 341 | 85.34% | 231 | 2.60% | 284 | 7.39% |
| Pools 4–5 (blind) | Single-pool (`k_match`) | 283 | 85.87% | 133 | 2.26% | 180 | 3.89% |
| Pools 4–5 (blind) | Pooled 2-run (`k_match`) | 288 | 86.11% | 133 | 1.50% | 174 | 2.30% |
| Pools 4–5 (blind) | Single-pool (raw incl. mismatch) | 328 | 74.09% | 146 | 10.96% | 204 | 15.20% |
| Pools 4–5 (blind) | Pooled 2-run (raw incl. mismatch) | 332 | 74.70% | 144 | 9.03% | 194 | 12.37% |

### Quantitative accuracy (HYE 3-species DIA & UPS1 DDA dilution)

![CUPELLA vs AlphaDIA HYE 4-run MA plots, PXD002099 UPS1 dilution curve, and held-out blind DIA validation](figures/fig2_quantification_blind.png)

On the HYE 4-run DIA benchmark (expected log2 A/B ratios: Human 0.00, Yeast +1.00, *E. coli* -2.00), CUPELLA achieves substantially lower fold-change bias and missingness than AlphaDIA 2.8.0. Across exact shared proteins, CUPELLA reaches median +1.014 on Yeast (n = 1,899; AlphaDIA +1.210) and -2.007 on *E. coli* (n = 346; AlphaDIA -2.308).

| Benchmark | Species / comparison | Expected log2 | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run (dev) | Human | 0.00 | 5,335 | 0.000 | 0.265 | 0.2% | 0.000 | 0.201 | 6.2% |
| HYE 4-run (dev) | Yeast | 1.00 | 2,432 | 0.990 | 0.434 | 0.5% | 1.206 | 0.310 | 13.5% |
| HYE 4-run (dev) | *E. coli* (all) | -2.00 | 639 | -1.669 | 1.365 | 0.5% | -2.328 | 0.407 | 22.6% |
| HYE 4-run (dev) | *E. coli* (shared) | -2.00 | 346 | -2.007 | 0.558 | — | -2.308 | 0.415 | — |
| HYE Gamma (blind) | Human | 0.00 | 5,297 | 0.000 | 0.168 | — | — | — | — |
| HYE Gamma (blind) | Yeast | 1.00 | 2,383 | 1.020 | 0.283 | — | — | — | — |
| HYE Gamma (blind) | *E. coli* (all) | -2.00 | 633 | -1.743 | 1.340 | — | — | — | — |
| UPS1 DDA (dev) | 10 vs 2 fmol | 2.32 | 46 | 2.291 | 0.549 | — | — | — | — |
| UPS1 DDA (blind) | 25 vs 2 fmol | 3.64 | 46 | 3.968 | 0.668 | — | — | — | — |
| UPS1 DDA (dev) | 50 vs 2 fmol | 4.64 | 46 | 4.921 | 0.687 | — | — | — | — |

## Honest limitations

- **Not strictly constant-free:** CUPELLA exposes zero user-facing tuning knobs, while retaining fixed dimensionless constants (3 paired decoys, 3-fold CV, weak conjugate priors). Key constants are audited in `METHOD.md`.
- **DIA extreme-tail symmetry:** Near-isobaric short peptide anagrams (`IADELEK` vs. `IAEDLEK`) and column carryover push raw DIA entrapment FDP to 1.52–2.53% (precursor) and 2.39–3.00% (protein, 3.45% raw / 1.62% nHY on *E. coli*); the extreme 1% *E. coli* tail is roughly 2x above paired-decoy expectation.
- **Approximate protein-group FDR:** `picked_protein_group_fdr` fits its isotonic PEP map in-sample across all peptides, making protein-group FDR empirical-Bayes (approximate) rather than strictly exact finite-sample.
- **Low-abundance DIA IQR:** Global-precursor quantification recovers 639 *E. coli* proteins (vs. 347 for AlphaDIA) at 0.5% missingness, widening overall IQR (1.365 vs. 0.407) from those fainter proteins.
- **Weight-free library-free DIA:** Without `--library`, the analytical model yields 6,531 precursors (58 entrapment, 1.41% eFDP) and 1,255 proteins (20 entrapment, 2.97% eFDP) in 44.5 s on *E. coli*; supply a predicted `.tsv` library for deeper DIA coverage.
- **DDA-only PTM localization & stoichiometry:** PTM localization runs on DDA spectra only. The `k_match` column filters by known synthetic phospho counts unavailable in discovery runs; raw unfiltered FLR is shown alongside it.
- **Open formats only:** Proprietary `.raw`, `.wiff`, and `.d` files must be converted externally to centroided `.mzML` or `.mgf` (e.g., via ThermoRawFileParser or msconvert).

## Documentation & citation

- `METHOD.md` — Mathematical specification and audit of surviving fixed constants.
- `CLAIM.md` — Program-level `OnCourse`/`Exits` contracts, trusted computing base, and explicit non-claims.
- `CHANGELOG.md` — Release history.
- `CITATION.cff` — Machine-readable citation metadata (Apache-2.0, OpenEvidence).
