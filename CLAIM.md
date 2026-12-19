# CUPELLA Verification Claim and Contract (`CLAIM.md`)

This document states precisely what CUPELLA guarantees, what is trusted without formal proof, and what is explicitly **not** claimed.

## 1. Program-Level Contracts (`OnCourse` vs. `Exits`)

### `OnCourse` (holds at every step, even on abort, kill, or I/O failure)
- **No symlink clobbers:** Output writers (`CupellaResult.write` and `cupella.cli`) inspect `Path.is_symlink()` on every target path and raise `ValueError` (CLI exit `2`) without modifying the symlink target.
- **Atomic writes:** Every TSV, JSON, and optional `.h5ad` output is written to a unique hidden temporary file (`tempfile.mkstemp`) in the destination directory and moved into place via `os.replace`, preventing half-written artifacts and fixed-temp-name symlink attacks.
- **Read-only inputs:** Input `.mzML`, `.mgf`, `.fasta`, `.tsv`, and design files are opened read-only and never mutated.
- **No external network calls:** `cupella` performs zero network I/O during search, calibration, localization, or quantification.

### `Exits` (holds upon normal process return)
- **`exit 0`:** All requested outputs (`psms.tsv`, `peptides.tsv`, `proteins.tsv`, `ptm_sites.tsv`, `protein_matrix.tsv`, `run_metadata.tsv`, `diagnostics.json`, and optional `protein_matrix.h5ad`) were atomically written and contain finite scores and q-values (`nan_count == 0`, `inf_count == 0` in `diagnostics.json`, written with `allow_nan=False`).
- **`exit 2`:** Missing input file, missing FASTA when no spectral library is supplied, unsupported file format, empty or malformed/truncated `.mzML` / `.mgf` (zero spectra or missing closing tag), empty `.fasta`, out-of-range `fdr`/`flr`, unknown modification specification, or symlink overwrite refusal. (Non-standard amino-acid characters inside a FASTA sequence are skipped during digestion rather than rejected.) A diagnostic message is written to `stderr`.

## 2. Mathematical & Systems Invariants Verified
- **Zero-tuning public API:** `cupella.search` accepts only `(spectra, fasta, library, modifications, design, fdr, flr, threads)` — biological inputs, target error-rate contracts, and a runtime thread count. No mass-tolerance, retention-time, peak-width, score-threshold, or regularization knobs are exposed.
- **Disjoint-slice determinism (`1t == Nt`):** Parallel `mzML` decoding, `DigestDB` construction, DDA scoring, DIA indexed window extraction, NNLS deconvolution, and 64-block Newton-IRLS rescoring produce bit-identical results across thread counts (`1` vs `8` threads verified on real PRIDE `.mzML` files).
- **Input-order invariance:** Multi-run `spectra` paths are sorted canonically by `(name, path)` inside `search()`, and permuting FASTA protein entries produces identical sorted identification tables within `1e-10` (tested in `tests/test_cupella.py`).
- **Twin reference parity:** Core scalar and statistical kernels (Senko averagine isotope envelope, Lawson-Hanson NNLS, paired Multi-Knockoff+ q-values with exact ties, PTM softmax posteriors, and Laplace-Bayes `Beta(1, 1)` marginal log-Bayes-factor) are differentially checked against plain loop-oriented `float64` reference implementations in `cupella.twin`.
- **Paired Multi-Knockoff+ FDR:** At the PSM, precursor, and peptide levels, `(1 + D) / (m * max(1, T))` controls finite-sample FDR at or below nominal `q` under exact exchangeability of null targets and their `m = 3` paired decoys. At the protein-group level, `picked_protein_group_fdr` fits its monotone isotonic PEP/Bayes-factor map in-sample across all peptides, so protein-group FDR is **empirical-Bayes / approximate** rather than strictly exact finite-sample (for example, `~1.44%` mean FDP at nominal `1%` in a 160-replicate exchangeable simulation with 100 true and 6,000 null proteins; `0` discoveries under a pure global null).
- **Apple-Clang / macOS portability:** Every `<omp.h>` include and `#pragma omp` directive is guarded by `#ifdef _OPENMP`, and `setup.py` probes compiler OpenMP support dynamically at build time with zero unguarded `-fopenmp` or `-march=native` flags. The C++20 core compiles cleanly under both GCC 13 (with OpenMP) and Clang 18 (without OpenMP) using `-Wall -Wextra -Werror`.

## 3. What Is Trusted (Trusted Computing Base)
- The C++20 compiler, standard library, `zlib`, `pybind11`, `Python` runtime, `NumPy`, `SciPy`, `pandas`, and optional `anndata` library.
- The operating system, POSIX filesystem atomicity of `rename(2)`/`os.replace`, and IEEE-754 floating-point arithmetic.
- Input file integrity above basic structural checks (valid XML `<mzML>`/`</mzML>` tags, aligned base64/zlib binary arrays, non-empty FASTA).

## 4. What Is Explicitly Not Claimed
- **Strict exchangeability when real biological homologs or carryover exist:** Multi-Knockoff+ guarantees `FDR <= q` under exchangeability of null targets and paired decoys. Real LC-MS/MS runs can contain unannotated column carryover (e.g., human/yeast histone H3, EF1A, ubiquitin, actin in a nominally single-species *E. coli* run), near-isobaric eukaryotic homologs, or short 7-8-mer peptide anagrams/substrings (`IADELEK` vs `IAEDLEK`) that physically co-elute and share MS1/MS2 signal. Such physical analytes are not random nulls and can elevate raw entrapment FDP above nominal `q` even when the bulk decoy symmetry ratio is close to `1.0` (e.g., `1.03` on *E. coli* DIA and `1.01` on HYE DIA). In the extreme `q <= 0.01` DIA tail on *E. coli*, both bulk entrapment (`159` vs `~66` expected from paired decoys) and archaeal-only entrapment (`47` vs `~22`) exceed exact `1.0x` symmetry, which is why CUPELLA reports empirical entrapment FDPs openly rather than claiming exact DIA tail calibration.
- **Proprietary vendor binary decoding:** CUPELLA reads open `.mzML` and `.mgf` directly; vendor `.raw`/`.wiff`/`.d` files must be converted externally (for example with ThermoRawFileParser or msconvert).
- **Pretrained deep-learning spectral libraries:** CUPELLA bundles zero pretrained neural weights. For library-based DIA, users supply any standard DIA-NN/OpenSWATH/AlphaDIA-compatible `.tsv` library; the built-in library-free path uses an analytical, weight-free fragment and hydrophobicity model that achieves lower sensitivity than deep-learning libraries.
- **Zero-constant ("strictly parameter-free") formulation:** CUPELLA exposes zero user-facing tuning knobs, but fixed dimensionless mathematical/architectural constants remain (such as decoy multiplicity `m = 3`, cross-validation folds `K = 3`, Newton-IRLS iterations `3`, and weak conjugate priors). Every surviving constant is documented openly in `METHOD.md`.
- **OOM / hardware fault survival:** Exhausting physical RAM triggers standard OS/process abort without checkpoint recovery.
- **Strictly formal mechanized proof:** Correctness of the compiled C++20 kernels is verified by differential testing against `cupella.twin` and `scipy.integrate.quad`, invariant tests, and hostile-contract tests in `tests/test_cupella.py` — not by a mechanized Lean/Coq proof over generated machine code.
