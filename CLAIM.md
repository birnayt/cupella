# Claims, Contracts, and Trusted Base (CUPELLA 0.2.0)

## 1. `OnCourse` / `Exits` Runtime Contract

- **`exit 0`:** Search completed cleanly; every output TSV, optional `protein_matrix.h5ad`, and `diagnostics.json` was written atomically via `tempfile.mkstemp` + `os.replace` (zero half-written files).
- **`exit 2`:** Missing input file, missing FASTA when no spectral library is supplied, unsupported file format, empty or truncated/malformed `.mzML` or `.mgf` (zero spectra, missing/non-numeric/non-positive `PEPMASS=`, or malformed peak lines), empty `.fasta`, design TSV/DataFrame missing required `run_id` column, out-of-range `fdr`/`flr`, unknown modification specification, or symlink overwrite refusal (`Path.is_symlink()` checked on every TSV, JSON, and `.h5ad` output path). Non-standard amino-acid characters inside a FASTA sequence are skipped during digestion rather than rejected.
- **Zero-hit runs:** Empty identification sets complete with `exit 0` and write valid header-bearing empty TSV tables readable by `pandas.read_csv(..., sep='\t')` (including `protein_group` index on `protein_matrix.tsv` and an `(n_runs, 0)` `AnnData` when `--h5ad` is requested). The `flr` argument sets the boolean `passes_flr` column (`global_flr <= flr`) on `ptm_sites.tsv`.

## 2. Mathematical & Invariance Claims

- **Thread determinism (`1t == Nt`):** DDA (`pool1`, 1 vs. 4 threads), DIA (`AIF_Ecoli_01` 1/25 slice, 1 vs. 8 threads, `n = 16,972`), library expansion, and C++20 `compete_dia_fragments` are bit-identical (`max |diff| = 0.0`) across thread counts.
- **Input-order and filename-rename invariance:** Multi-run searches canonicalize run order by a deterministic spectrum-content fingerprint (`_run_content_fingerprint`) rather than filename string, and use `SplitMix64`-hashed subsampling. Renaming and reversing both DDA (`pool1`/`pool2`) and DIA (`CondA_Alpha`/`CondB_Alpha`, `n = 116,214`) inputs yields bit-identical score arrays (`max |diff| = 0.0`). Permuting FASTA protein entries preserves sorted identification tables within `1e-10`.
- **Label-free tie-breaking:** Exact float64 score ties in DDA ranking are broken by a deterministic `FNV-1a` + `SplitMix64` hash of `(sequence, pair_id, charge, isotope_err, mods)` without consulting `decoy_rank` or `is_target`.
- **Paired Multi-Knockoff+ FDR:** Under exact exchangeability of null targets and their `m = 3` paired decoys, `(1 + D) / (m * max(1, T))` controls finite-sample FDR at or below nominal `q` at PSM, precursor, and peptide levels. Multi-run DIA maps per-run scores to 3-fold `pair_id`-cross-fit empirical decoy survival before global `max_r` aggregation, preserving null-pair exchangeability while preventing a single heavy-tailed run from dominating.
- **Cross-fit picked protein-group FDR:** `picked_protein_group_fdr` fits its monotone isotonic PEP/Bayes-factor map strictly out-of-fold across `K = 5` protein-group-disjoint folds assigned by `SplitMix64` of the canonical leading protein name. Verified on a 160-replicate exchangeable simulation (`100` true + `6,000` null proteins, `m = 3`): `0.52% ± 0.08%` mean FDP at nominal `1%` and `4.64% ± 0.20%` at nominal `5%` (`0` discoveries on pure global null).
- **Differential twin parity:** C++20/Python implementations match the plain-Python reference `cupella.twin` and `scipy.integrate.quad` (`averagine3 < 1e-12`, `nnls < 1e-7`, `multi_knockoff_q < 1e-12`, and `picked_protein_group_fdr` 5-fold cross-fit Laplace-Bayes score `< 1e-12`), tested in `tests/test_cupella.py` (`23` tests).

## 3. Explicit Non-Claims

- **Not strictly constant-free:** CUPELLA exposes zero user-facing tuning knobs, while retaining fixed dimensionless constants (audited with `0.5x / 2x` sweeps in `C3_CONSTANT_AUDIT.md`).
- **Not strictly `<= 1.0%` raw DIA entrapment FDP in every proteome:** Real LC-column carryover and near-isobaric 7–8-mer peptide anagrams remain above exact `1.0x` decoy expectation in the extreme `1%` DIA tail (`1.3–1.6x` on *E. coli* 6-frag, HeLa, and Yeast; `2.17x` on top-12 *E. coli*). Unfiltered global precursor eFDP is `1.38–1.69%` on Yeast/HYE/HeLa/*E. coli* 6-frag (`1.00%` archaeal-only *E. coli*, `0.78%` archaeal-only Yeast, `2.30%` top-12 *E. coli*), so CUPELLA is described as **entrapment-audited** rather than claiming exact `<= 1.0%` DIA tail calibration.
- **Not a replacement for raw vendor converters or external neural spectral predictors:** Proprietary `.raw`/`.wiff`/`.d` files must be converted to centroided `.mzML`/`.mgf` externally. Library-free DIA uses a weight-free analytical model; supply a predicted `.tsv` library for deeper coverage.
- **PTM localization is DDA-only:** DIA PTM site localization is not implemented in `0.2.0`. The `k_match` benchmark column uses known synthetic stoichiometry unavailable in discovery runs; raw unfiltered FLR (`10.96%` on held-out pools 4–5 at 1% FLR) is reported openly alongside it.
- **No trapped ion-mobility (4D/timsTOF) support:** `0.2.0` supports 3D (`m/z`, `RT`, intensity) DDA and DIA; trapped ion mobility (`1/K0`) is not modeled.
- **Portable binary & packaging hygiene:** On Linux, `_cupella_ext` is compiled as a position-independent shared object (`-fPIC`, ELF `ET_DYN`, `e_type == 3`) with zero non-PIE executables; every `<omp.h>` include and `#pragma omp` directive is guarded by `#ifdef _OPENMP`.

## 4. Trusted Computing Base

- C++20 standard library, `zlib`, `pybind11`, optional OpenMP (`libgomp`), and Python packages `numpy`, `scipy`, `pandas`, `scikit-learn` (optional: `anndata`, `pyarrow`).
- External benchmark datasets, FASTAs, and predicted libraries (all verified `UNKNOWN = 0` via permissive tryptic annotation; see `benchmarks/numbers.json` for exact `r` ratios and `src_sha256`).
