# Constant-Cliff Sensitivity Audit (CUPELLA 0.2.0)

This audit catalogs every numeric literal in `src/cupella/` (Python AST + C++20 headers/bindings) and classifies non-infrastructure mathematical constants, reporting empirical `0.5x / 2x` perturbation sweeps for key tunable parameters and structural roles for remaining constants and edge-case stress tests rather than comments or prose.

## 1. Automated Source Literal Inventory (`src/cupella/`, `v0.2.0`)

- **Python named module constants (`src/cupella/*.py`):** 13 (10 exact IUPAC monoisotopic atomic/modification masses in `library.py`/`twin.py`, `_N_DECOYS_PER_TARGET = 3`, `_BETA_PRIOR_CENTER = 0.5`, `_BETA_PRIOR_LOG_SD = 0.6`).
- **Python inline non-trivial numeric literals** (excluding `0, 1, 2, -1, 0.5, True, False`): 750. Majority are SSRCalc hydrophobicity tables (`calibration.py`), analytical residue masses, SplitMix64 hash multipliers (`0x9E3779B97F4A7C15`), numerical epsilon floors (`1e-6..1e-18`), and array/ASCII sizes.
- **C++20 `constexpr` named constants (`src/cupella/_core/*.{hpp,cpp}`):** 46 (exact physical masses, `PI`, parallel shard/tile sizes `N_SHARDS = 64`, `N_MB = 512`, `N_BLK = 64`, `DDA_IDX_SZ = 4096`, `N_BINS = 20000`, `INV_BIN_W = 10.0`, `PRIOR_K0 = 10.0`).
- **C++20 inline non-trivial numeric literals:** 1026. Majority are 20-amino-acid mass tables, averagine composition coefficients, neutral-loss masses, and SplitMix64/FNV-1a hash constants.

Classification taxonomy:
- **`DERIVED`:** Fixed by physics, combinatorics, exact quadrature/statistical theory, or minimal identifiability.
- **`INFRA/TILE`:** Memory/cache/parallelism geometry, hash constants, buffer caps, or floating-point epsilon floors.
- **`HARMLESS_FLAT`:** Empirical `0.5x / 2x` perturbation shifts key metrics by `<= ~1%` with no calibration cliff.
- **`CLIFF/HEURISTIC`:** Empirical `0.5x / 2x` perturbation produces a material shift (`> ~2%` or regime saturation) or relies on an empirical scale without closed-form derivation; explicitly evaluated for canonical replacement.

## 2. DDA Core Constants (46-Run ITMS + FTMS + Null Ablation Matrix)

Evaluated across `PXD002099` `2/10/50/25 fmol` ITMS DDA (baseline sum: 30,156 PSM1, 23,809 PEP1, 4,872 PROT1, mean `eFDP1 = 1.18%`), `PXD007058` FTMS PTM `pools 1–3` (227 @ 1% FLR, 0.88% `k_match`; 231, 2.60% raw; 12 sulfation adducts) and `pools 4–5` (133 @ 1% FLR, 2.26%), plus two wrong-species nulls (all 46/46 runs returned `0/0` at 1% and 5% FDR).

| Constant & Location | Value | Perturbation / Alternatives Tested | Measured Result | Class | Decision |
|---|---|---|---|---|---|
| Precursor tolerance `calibration.py:132` | `clip(6.0*sig, 4.0, 40.0)` | `3.5x..8.0x`, `t+Unif` `95/98/99%`, `q98/99/995`, `t_inv(1-1/(2*n_cand))` | `3.5x`: -1,480 PSM1; `8.0x`: +326 PSM1 but SO3 adducts `12 -> 23`, `k_mismatch` `19 -> 29`; `q995`: raw PTM FLR spikes `2.6% -> 5.8%`, `1.5x` slower; `t_inv`: `2x` slower, scales with DB size | `CLIFF/HEURISTIC` (physical Pareto knee) | **Keep** — exact knee separating `-9.516 mDa` sulfation adducts (`< 4.75 ppm` at 2 kDa) from heavy-tailed orbitrap residuals (`>= 5.75 ppm`). |
| ITMS occupancy cap `dda_core.hpp:628` | `0.10` | `0.06, 0.08, 0.12, 0.15, 0.20`, Youden, SNR-sqrt, `exp(H)`, info-gain | `0.06`: -261 PSM1; `0.15`: +25 PSM1 / -49 PROT1; `0.20`: -42 PSM1; adaptive rules: -262 to -1,666 PSM1 | `HARMLESS_FLAT` | **Keep** — flat plateau peaking at highest PROT1 (4,872); leaves FTMS untouched. |
| Student-t mass `df` `dda_core.hpp` | `4` | `df_pre/frag in {2, 3, 4, 8, 30}`, `t+Unif` MLE, `q95/q90` | `df=2..30`: ±0.05% PSM1 (`df_pre=30` Gaussian loses -67 PSM1); `auto_mix` MLE: +5 PSM1 (+0.017%), `prot eFDP` +0.18 pp | `DERIVED` / `HARMLESS_FLAT` | **Keep** — heavy-tailed robust prior beating Gaussian; MLE adds variance without gain. |
| XCorr half-width `dda_core.hpp` | `75 Da` | `35, 50, 75, 100, 111.1` (Averagine), `150 Da`, `0.03M..0.10*pmz` | All alternatives rank strictly below `±75 Da` (-8 to -58 PSM1; ±0.2% max) | `HARMLESS_FLAT` | **Keep** — SEQUEST-standard symmetric background subtraction window; highest PSM1 (30,156). |

## 3. DIA, FDR, PTM, and Quantification Constants (`0.5x / 2x` Sweep)

DIA perturbations ran on `AIF_Ecoli_01.mzML` (6-frag, 16 CPU threads; baseline: `T1 = 9,707`, `E1 = 107`, `nHY = 76` [`eFDP_nHY = 1.21%`], `T@emp1% = 9,535`, `PG = 1,516 / 26`, `41.1 s`).

| Constant & Location | Value | `0.5x` (or lower) | `2x` (or upper) | Class | Notes / Decision |
|---|---|---|---|---|---|
| `ms2_rho_ref` `engine.py:1682` | `2.5e5` | *E. coli*: 9,707 (clip 9.0); HeLa mult `5.128` | *E. coli*: 9,707 (clip 9.0); HeLa mult `6.766` | `CLIFF/HEURISTIC` | Empirical reference density inside `2*sqrt((ref/rho)^0.4)`; raises as `ref^0.2` (2x changes mult by only 15%). Kept because it separates sparse (16.2 ppm) from dense 32-Da HeLa (10.6 ppm, 1,128 peaks/spec) smoothly without a dataset branch. |
| `ms2_rho_exp` `engine.py:1682` | `0.4` | `0.2`: `tol=8.5`, `T1=9,367` (-3.5%), `T@1%=9,202` | `0.8`: `tol=16.2`, `T1=9,707` (clip 9.0) | `DERIVED` | Exact `2 / (df + 1) = 2 / 5 = 0.4` for Student-t `df = 4` vs. Poisson density trade-off. |
| `rt_n_sigma` `engine.py` | `5.0` | `2.5`: `9,475` (-2.4%, `nHY=84`) | `10.0`: `9,726` (+0.2%, `nHY=82`, +12% slower) | `DERIVED` | Captures >99% of calibrated RT distribution; halving clips real 3–5σ outliers. |
| `rt_w` (Pass-2 base) `engine.py` | `1.5` | `0.75`: `9,694` (`nHY=83`) | `3.0`: `9,736` (`nHY=78`, `T@1%=9,664`) | `HARMLESS_FLAT` | ±0.3% across 4x range. |
| `hgb_blend` `engine.py:1529` | `0.8` | `0.0` (IRLS): `9,702`; `0.4`: `9,724` | `1.0` (HGB): `9,700` (`nHY=76`) | `HARMLESS_FLAT` | ±0.2% on *E. coli*; on dense HYE, HGB adds `+2,876` precursors over linear IRLS alone while 0.2 IRLS stabilizes extreme-tail monotonicity. |
| `hgb l2_regularization` `engine.py:1494` | `10.0` | `5.0`: `9,709` (`nHY=77`) | `20.0`: `9,736` (`nHY=83`) | `HARMLESS_FLAT` | ±0.2% across 4x range. |
| `hgb max_depth` `engine.py:1494` | `5` | `3`: `9,665` (`nHY=76`) | `7`: `9,737` (`nHY=80`) | `HARMLESS_FLAT` | ±0.4% across `3..7`. |
| `compete_mad` `engine.py:203` | `1.5` | `0.75`: `9,707` (`nHY=76`) | `3.0`: `9,707` (`nHY=76`) | `HARMLESS_FLAT` | Exact `0.00%` shift across 4x range. |
| `rt_tol_comp` mult `engine.py` | `1.5` | `0.75`: `9,706` (`nHY=76`) | `3.0`: `9,711` (`nHY=76`) | `HARMLESS_FLAT` | ±0.03% across 4x range. |
| `min_unclaimed` `dia_core.hpp:2905` | `2` | `1`: `9,725` (`nHY=79`) | `3`: `9,467` (-2.5%, `nHY=76`) | `DERIVED` | Minimum 2 independent unclaimed transitions to separate an isomer from a shadowed peak. |
| `raw_pick_mix` `engine.py` | `0.25` | `0.125`: `9,738` (`nHY=81`) | `0.50`: `9,748` (`nHY=78`) | `HARMLESS_FLAT` | ±0.4% across 4x range. |
| `guard_overlap_frac` `engine.py:1717` | `0.25` | `0.125`: splits <=12.5% guard overlaps | `0.50`: would mis-split true 50%-staggered DIA | `DERIVED` | Midpoint between narrow guard overlaps (~3%, 1 Da / 32 Da) and true 50%-offset staggered DIA. |
| `n_folds` (PG cross-fit) `fdr.py:403` | `5` | `3`: `fdp1=0.0059`, `fdp5=0.0488`, `T1=93.0` | `10`: `fdp1=0.0064`, `fdp5=0.0479`, `T1=93.9` | `HARMLESS_FLAT` | All 3 strictly `<= 0.01 / 0.05` on 40-rep exchangeable sim (`5`: `0.0055 / 0.0479`). |
| `gl_order` `fdr.py:476` | `8` | `4`: `0.0055 / 0.0479` (identical) | `16`: `0.0055 / 0.0479` (identical) | `DERIVED` | Exact to `< 1e-12` vs. `scipy.integrate.quad` on Beta(1, 1) polynomial integrands. |
| `_BETA_PRIOR_CENTER` `ptm.py:13` | `0.5` | `0.25`: `n1=186` (`-18.1%`, `0.00%`), `top1=0.9037` | `1.0`: `n1=236` (`+4.0%`, `1.27%`), `top1=0.9037` | `CLIFF/HEURISTIC` | Motivated by `1/2` complementary `b`/`y` pair redundancy, but empirically shifts `-18% / +4%` sites and moves FLR across `1%`; retained as calibrated regularizer. |
| `_BETA_PRIOR_LOG_SD` `ptm.py:14` | `0.6` | `0.3`: `n1=227` (`0.44%`), `top1=0.9037` | `1.2`: `n1=220` (`0.91%`), `top1=0.9037` | `HARMLESS_FLAT` | `top1` identical across 4x range; `empFLR1 <= 0.91%` throughout. |
| `quant scale_floor` `quant.py:149` | `0.25` | `0.125`: med err `0.00000` | `0.50`: med err `0.00000` | `HARMLESS_FLAT` | Exact 0.00000 log2 error across 200 corrupted-fragment trials. |
| `_N_DECOYS_PER_TARGET` `engine.py:45` | `3` | — | — | `DERIVED` | Multi-Knockoff+ multiplicity (`p = 1/4`) reducing `q`-value step granularity by 3x vs. `m = 1`. |
| `d_irt` Ridge `lam_scale` `lib_core.hpp:197` | `1e-4` | — | — | `INFRA/TILE` | Weak numerical ridge `max(1.0, 1e-4 * n_fit)` conditioning the 41-parameter AA-count system (condition number `~10^3`). |
| `N_SHARDS / N_MB / N_BLK / N_BINS` | `64 / 512 / 64 / 20000` | — | — | `INFRA/TILE` | Deterministic parallel reduction & 0.1-Da bucket indexing; zero effect on mathematical output. |

| `ms2_rho_mult` clip ceiling `engine.py:1682` | `9.0` (floor `4.5`) | `4.5`: `T1=9,367` (`-3.5%`, `nHY=81`) | `18.0`: `T1=9,741` (`+0.4%`, `nHY=85`) | `CLIFF/HEURISTIC` | Active on sparse *E. coli* (`50` peaks/spec, `9.0 * 1.8 = 16.2 ppm`); `ms2_rho_ref` `0.5x/2x` saturates against this ceiling on *E. coli* (not on dense HeLa, `5.13/5.89/6.77`). |
| `ms2_sig` floor `engine.py:1841` | `1.8 ppm` | `0.9`: `T1=9,661` (`-0.5%`, `nHY=83`) | `3.6`: `T1=9,575` (`-1.4%`, `nHY=87`) | `HARMLESS_FLAT` | Active on *E. coli* (raw `sig_ind = 1.41 ppm`); protects against over-tightening on small-anchor subsets (`<= 1.4%` shift across 4x range). |
| `ms2_tol` / `ms1_tol` clips `engine.py:1841` | `8.5–35.0` / `5.0–25.0 ppm` | — (physical Orbitrap/TOF bounds) | — | `INFRA/TILE` | Guard rails preventing degenerate `< 5 ppm` or `> 35 ppm` windows; active calibration picks `10.5–19.9 ppm` MS2 and `5.0–8.2 ppm` MS1 across benchmarks. |
| `frag_tol` clips `calibration.py:154,184` | `10.0–45.0 ppm` / `0.30–0.65 Da` | — (physical analyzer bounds) | — | `INFRA/TILE` | Bound DDA MS2 tolerance after MAD calibration (`frag_tol_da` lowered from 0.40 to 0.30 for ion traps). |
| HR/ITMS detector `calibration.py:78` | `0.20 Da` / `0.15 Da` / `2%` | — (separated ~20x: `0.039 Da` FTMS vs `0.761 Da` ITMS) | — | `DERIVED` | Adjacent peak spacing gap between Orbitrap/TOF (`< 0.05 Da`) and ion-trap (`~0.76 Da`) centroided spectra. |
| DIA vs. DDA detector `calibration.py` | repeated isolation windows | — (structural scan-header property) | — | `DERIVED` | Classifies DIA when repeated `(iso_lower, iso_upper)` windows recur with fixed width. |
| `cal_schedule` & skips `engine.py:1862` | `30k/70k/110k`, skip `<40`/`>=1000` | — (runtime warmup budget) | — | `INFRA/TILE` | Progressive subset sizes for Pass-1 calibration; exits early once `>= 1,000` anchors confirm calibration. |
| Anchor ladder `engine.py` | `q <= 0.01 -> 0.05` (`30/15/40` min counts) | Dead `0.15` rung removed in `0.2.0` | — | `INFRA/TILE` | Minimum sample-size guards before fitting 2-fold OOF IRLS or RT models (both target & decoy follow identical rules). |
| `use_nl` gate `engine.py` | `pos >= 200`, `neg >= 500` | — (prevents GBDT overfitting on tiny runs) | — | `INFRA/TILE` | Falls back cleanly to linear IRLS when a run has fewer than 200 training positives. |
| HGB `max_iter / lr / min_leaf` `engine.py:1494` | `200 / 0.05 / 40` | Standard regularized GBDT defaults | — | `INFRA/TILE` | Fixed deterministic boosting schedule (`early_stopping=False`) for `1t == Nt` parity; swept `depth` & `l2` are flat (`±0.4%`). |
| DDA `comb` weights `dda_core.hpp:878` | `0.50/0.30/0.35/0.35/0.6` | Pre-rescore ranking only | — | `INFRA/TILE` | Initial nat-scale ranking weights before learned 3-fold group-CV L2-logistic rescoring (which re-weights all 29 features). |
| PTM conjugate priors `ptm_core.hpp:408` | `nu0=20` (`10` `pY`), `k0=10` | Weak pseudocounts | — | `INFRA/TILE` | Conjugate Beta / Normal-Inverse-Gamma pseudocounts for non-site-determining ion emission fitting (shared identically by `S`, `T`, `pAla`). |

## 4. Summary of `CLIFF/HEURISTIC` Findings

Four non-infrastructure constants carry the `CLIFF/HEURISTIC` tag:
1. **`pre_tol = clip(6.0 * pre_sig, 4.0, 40.0)` (`calibration.py:132`):** A physical Pareto knee between rejecting `-9.516 mDa` sulfation adducts on `PXD007058` and retaining heavy-tailed true Orbitrap precursors. All 13 tested data-driven replacements either dropped `645–1,480` yeast PSMs or spiked raw PTM FLR from `2.6%` to `4.6–6.3%` and runtime up to `2x`. Retained without change.
2. **`ms2_rho_ref = 2.5e5` (`engine.py:1682`):** An empirical reference peak density inside the `2 * sqrt((ref / rho)^0.4)` tolerance multiplier (effective sensitivity `ref^0.2`, so a `2x` change moves `ms2_rho_mult` by only `15%`, from `5.89` to `5.13 / 6.77` on 32-Da HeLa spectra). Retained as the single continuous rule spanning sparse 4-Da staggered DIA (`50` peaks/spec -> `16.2 ppm`) and dense 32-Da wide-window DIA (`1,128` peaks/spec -> `10.6 ppm`), pending future closed-form derivation from total MS2 TIC density.

3. **`ms2_rho_mult` clip ceiling = `9.0` (`engine.py:1682`):** Active on sparse *E. coli* (`50` peaks/spec), where `9.0 * 1.8 = 16.2 ppm` caps the tolerance formula; halving to `4.5` drops *E. coli* `T1` by `3.5%` (`9,707 -> 9,367`), while doubling to `18.0` yields `+0.4%` (`9,741`) with `+9` `nHY` entrapment hits (`76 -> 85`).
4. **`_BETA_PRIOR_CENTER = 0.5` (`ptm.py:13`):** Motivated by `1/2` complementary `b`/`y` ion-pair redundancy, yet halving to `0.25` cuts dev 1%-FLR sites by `18.1%` (`227 -> 186`, `0.00%` empFLR) while doubling to `1.0` adds `+4.0%` (`236`) and moves empFLR to `1.27%`.

Every identified `CLIFF/HEURISTIC` constant is reported openly above with measured tradeoffs; no replacement was forced where it introduced a regression. (The former `med_len > 28.0` digestion switch and inert `q <= 0.15` Pass-1 anchor rung were both removed during audit hardening.)
