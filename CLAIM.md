# CUPELLA 0.3.0 — Verified Claim Contract (`CLAIM.md`)

- **Version:** `0.3.0` (`Apache-2.0`)
- **Verified `src_sha256`:** `9aebfd73fabbac778d1138ea9aabf2b206706c1bbceaa500e0d51c7cb138093d`
- **Timestamp (UTC):** `2026-12-20T17:20:06Z`
- **Public API:** `cupella.search(spectra, fasta=None, *, library=None, modifications=None, design=None, fdr=0.01, flr=0.01, threads=None)` (zero user-facing tuning knobs).
- **CLI contract (`OnCourse` / `Exits`):** Atomic temp-file writes (refuses symlinks, exit 2). Exit 0 on success (including valid zero-hit runs); exit 2 on invalid input, missing files, corrupted mzML/MGF, non-UTF-8 TSV, or NaN/Inf/overflow records.

## Verified Guarantees (86 `pytest` Tests, GCC 13 + Clang 18 `-Werror`, UBSan + `float-cast-overflow`)

1. **Zero-GPU CPU-only core:** Zero GPU/CUDA/PyTorch references in `src/`, `tests/`, or `pyproject.toml`. All OpenMP directives and calls are guarded by `#ifdef _OPENMP`.
2. **Thread-count and order invariance:** `1t == Nt` bit-identical (`max|score diff| = 0.0`, `max|q diff| = 0.0`) on DDA and DIA (under matching `scikit-learn` version; `1.10.0` used here). Two-run DIA rename + reversal with MBR active (1,769,904 rows) gives `max|diff| = 0.0`, as do FASTA, TSV row/column, and MGF spectrum/peak shuffles.
3. **Fail-closed I/O & bounds safety:** Non-ASCII/non-UTF-8 library TSVs fall back from `mmap` and are rejected fail-closed with `UnicodeDecodeError` (CLI exit 2). Float-to-int `m/z` bin casts use overflow-safe `clamp_bin` / `in_range_bin` across DDA, DIA (incl. `cf_bin`), and PTM.
4. **Per-run DIA gating (`R >= 1`):** Every DIA PSM row exports `run_precursor_q` (equal to `precursor_q` for `R = 1`; strictly T/D-symmetric Multi-Knockoff+ on each run's Pass-2 scores for `R >= 2`). `protein_matrix` and `mbr_fa_override` require `(precursor_q <= fdr) & (protein_q <= fdr) & (run_precursor_q <= fdr)` (zero ungated transfer fill). Multi-run `psms.tsv` retains experiment-wide `precursor_q`; filter on `run_precursor_q` for per-run counts.
5. **Compact default TSV export:** `CupellaResult.write()` filters exported `psms.tsv` and `peptides.tsv` to `q <= max(fdr, 0.05)` (both targets and decoys, preserving zero-hit headers; `--all-rows` / `write_all=True` writes unfiltered tables). In-memory DataFrames remain unfiltered.
6. **Unified dual-seed selection (zero count-gated swap):** In Pass 1 and Pass 2, both `rank_score` and `lib_cos_coel * coel_p_wmean` are always evaluated and whichever yields more `(q <= 0.01, q <= 0.05)` anchors wins; per-run counts and winners are emitted in `diagnostics["calibration"][run_id]`.
7. **Evidence-weighted cross-fit protein-group FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony (`w >= 0.5`) with unbiased SplitMix64 tie-breaking. 160-replicate exchangeable simulation gives 0.43% mean FDP at nominal 1% and 4.06% at nominal 5%.
8. **Empirical-Bayes pairwise-Laplacian DIA quantification:** Non-iterative two-stage estimator with `<= 6.26e-15` max relative difference vs. Python across 3,000 real precursors (`<= 1.2e-13` across 6,000 randomized matrices spanning `1e-100..1e+100`) and 0 non-converged precursors.
9. **Null-class coverage (all 5 classes):**
   - `depth`: 3 real-yeast 12,513-spectrum precursor-shifted nulls (`+7.31 Th`, `-9.77 Th`, `+7.31 Th + 1,000x` TIC ramp) all return 0 at 1% and 5% (0 proteins).
   - `shuffle`: 2-run DIA MBR rename + reverse (1,769,904 rows) `max|diff| = 0.0`; TSV row/col shuffle bit-identical.
   - `seed`: 5 CV-fold seeds on real DDA 2 fmol give mean pairwise flip share 1.25% (any-seed 2.56%, SD 14.57 T+E PSMs). On DIA *E. coli* 6-frag (5 seeds): HGB-only `0.76%` pairwise (SD `6.43`, vs. `0.2.0` `0.82%`, SD `13.90`); CV-fold + HGB `2.13%` pairwise (`4.27%` any-flip, SD `16.57`; `2.04%` with HGB pinned to 200 trees).
   - `role_swap`: `PXD028735` Human DDA vs. *E. coli* FASTA returns 0 at 1% and 16 PSMs at 5% (0 proteins at 1%); *E. coli* DDA vs. Human FASTA returns 34 PSMs at 1% (12 exact homologs), 59 at 5%, 0 proteins at 1%, and 24 at 5%.
   - `structureless`: 4 constant-density DDA sizes (500, 2,000, 10,000, 30,000 spectra) all return 0 at 1% and 5% (0 proteins); 3-size `R = 2` structureless DIA unit tests return 0 at 1% and 5%.
10. **Timing & `converged` note:** All 9 paired 0.2.0 vs. 0.3.0 DIA wall-clock and peak-RSS runs executed in fresh isolated 16-CPU cloud containers (`st_dev` recorded per run). `rescoring.converged` and `cap_hit` track L2 logistic IRLS only; the HGB early-stopping ceiling of 600 trees is a binding runtime cap on deep DIA (see `hgb_selected_iters` in `diagnostics`).

## Explicit Non-Claims

- **Not strictly constant-free:** 10 constants remain on the open list in `C3_CONSTANT_AUDIT.md` (4 `CLIFF/HEURISTIC`: `ms2_rho_ref`, `ms2_rho_mult` ceiling, `pre_tol` multiplier, `rt_w_coel`; plus 6 flat/infra seed-path constants).
- **Rank-0-exact DDA pre-filter:** Pruned candidates contribute approximate upper bounds (weights 0.45 / 0.70 / 0.85) to per-spectrum `z`-normalization (rank-0 matches and per-candidate features are identical across 109,830 tested spectra; final 1% sets differ slightly vs. exhaustive).
- **Protein-level eFDP:** Internal DIA all-entrapment protein eFDP spans 1.32%–4.52% at nominal 1% (open-tier archaeal `PYRFU` 0.00%–1.30%, all-foreign 2.21%–3.02%).
- **Wrong-species DIA controls at 5%:** Two wrong-species DIA searches return 0 at 1% and nonzero calls at 5% (*E. coli* vs. Yeast + *P. furiosus*: 8 precs, 8 prots; Mouse Cortex vs. *E. coli* + *P. furiosus*: 15 precs, 0 prots, 9 exact I/L mouse matches). Never-run *P. furiosus* and *A. thaliana* return 0 at 1%, 5%, and protein 1%.
- **Compiled decoy seed & `scikit-learn` version:** The compiled Sinkhorn decoy seed is deterministic and not yet varied in the seed test; results are reproducible under matching `scikit-learn` (`1.10.0`).
- **Open formats & PTM scope:** Proprietary `.raw`, `.wiff`, and `.d` files must be converted externally. No `c/z` ion EThcD support or TMT/SILAC. DIA phosphosite localization awaits a predicted human phospho library (note `PXD014525` is in AlphaPeptDeep's published training list, Zeng et al. 2022).
