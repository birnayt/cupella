#pragma once
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct PsmHit {
    int32_t spec_idx = -1;
    int32_t scan_num = 0;
    int32_t pf_idx = -1;
    int32_t pair_id = -1;
    int32_t decoy_rank = 0;
    int32_t orig_pep_id = -1;
    int32_t seq_idx = -1;
    int8_t  mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0};
    uint8_t n_mods = 0;
    uint8_t missed = 0;
    int8_t  charge = 2;
    int8_t  isotope_err = 0;
    uint8_t rank = 0;           // 0 = best overall, 1.. = runner-ups
    float   rt_min = 0.0f;
    double  exp_mz = 0.0;
    double  calc_mass = 0.0;
    double  pre_ppm = 0.0;
    double  pre_da = 0.0;
    // Physics-grounded dimensionless features
    double  hyperscore = 0.0;
    double  poisson_ll = 0.0;
    double  xcorr = 0.0;
    double  xcorr_z = 0.0;
    double  delta_xcorr = 0.0;
    double  nl_xcorr = 0.0;
    double  comb_score = 0.0;
    double  delta_next = 0.0;
    double  delta_poisson = 0.0;
    double  matched_int_frac = 0.0;
    double  sqrt_cosine = 0.0;
    double  series_cont = 0.0;
    double  max_run = 0.0;
    double  n_b = 0.0;
    double  n_y = 0.0;
    double  n_b2 = 0.0;
    double  n_y2 = 0.0;
    double  n_theo = 0.0;
    double  frag_rms_err = 0.0; // normalized by tolerance (dimensionless in [0, 1])
    double  frag_mass_ll = 0.0; // continuous fragment-mass log-Bayes-factor sum
    double  frag_med_ppm = 0.0; // raw signed median residual ppm (for calibration)
    double  frag_med_da = 0.0;  // raw signed median residual Da (for ITMS calibration)
    double  frag_mad_ppm = 0.0; // individual-fragment median |err - med| ppm
    double  frag_mad_da = 0.0;  // individual-fragment median |err - med| Da
    double  ms1_iso_cos = 0.0;
    double  ms1_ppm = 0.0;
    double  ms1_log_int = 0.0;  // log1p(MS1 XIC integrated area in intensity*seconds)
    double  ms1_apex_dt = 0.0;  // |rt_apex - rt_ms2| in minutes
    // Per-spectrum null distribution moments (all candidates scored on this spectrum)
    double  spec_cand_count = 0.0;
    double  spec_score_mean = 0.0;
    double  spec_score_std = 0.0;
    double  spec_score_max2 = 0.0;
};

namespace detail {

// Binary search for highest-intensity peak within [target_mz - tol_da, target_mz + tol_da]
inline int64_t find_best_peak(
    const double* mz,
    const float* inten,
    int64_t lo,
    int64_t hi,
    double target_mz,
    double tol_da
) {
    if (lo >= hi) return -1;
    double left_mz = target_mz - tol_da;
    double right_mz = target_mz + tol_da;
    const double* it = std::lower_bound(mz + lo, mz + hi, left_mz);
    int64_t idx = it - mz;
    int64_t best = -1;
    float best_i = -1.0f;
    while (idx < hi && mz[idx] <= right_mz) {
        if (inten[idx] > best_i) {
            best_i = inten[idx];
            best = idx;
        }
        ++idx;
    }
    return best;
}

// O(1) cell-indexed peak lookup (1.0 Da cells over [0, IDX_SZ))
constexpr int DDA_IDX_SZ = 4096;

inline int find_best_indexed(
    const double* mz,
    const float* val,
    const int32_t* cell_off,
    double target_mz,
    double tol_da
) {
    double left_mz = target_mz - tol_da;
    double right_mz = target_mz + tol_da;
    int c_lo = static_cast<int>(left_mz);
    int c_hi = static_cast<int>(right_mz);
    if (c_lo < 0) c_lo = 0;
    if (c_lo >= DDA_IDX_SZ) return -1;
    if (c_hi >= DDA_IDX_SZ) c_hi = DDA_IDX_SZ - 1;
    if (c_hi < 0) return -1;
    int i_lo = cell_off[c_lo];
    int i_hi = cell_off[c_hi + 1];
    int best = -1;
    float best_v = -1.0f;
    for (int i = i_lo; i < i_hi; ++i) {
        double m = mz[i];
        if (m < left_mz) continue;
        if (m > right_mz) break;
        if (val[i] > best_v) {
            best_v = val[i];
            best = i;
        }
    }
    return best;
}

inline void build_cell_index(const double* mz, int n, int32_t* cell_off) {
    int p = 0;
    for (int c = 0; c < DDA_IDX_SZ; ++c) {
        cell_off[c] = p;
        double edge = static_cast<double>(c + 1);
        if (c == DDA_IDX_SZ - 1) {
            p = n;
        } else {
            while (p < n && mz[p] < edge) ++p;
        }
    }
    cell_off[DDA_IDX_SZ] = n;
}

// Kept for direct/internal compatibility
inline void score_ms1_envelope(
    const SpectraRun& run,
    int32_t ms1_idx,
    double mono_mz,
    int32_t charge,
    double neutral_mass,
    double pre_tol_ppm,
    double& out_cos,
    double& out_ppm,
    double& out_log_int
) {
    out_cos = 0.0;
    out_ppm = 0.0;
    out_log_int = 0.0;
    if (ms1_idx < 0 || charge <= 0 || mono_mz <= 0.0) return;
    int64_t lo = run.offsets[static_cast<size_t>(ms1_idx)];
    int64_t hi = run.offsets[static_cast<size_t>(ms1_idx + 1)];
    if (lo >= hi) return;
    double step = MASS_C13_DIFF / static_cast<double>(charge);
    double obs[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        double tmz = mono_mz + k * step;
        double tol = std::max(0.002, tmz * pre_tol_ppm * 1e-6);
        int64_t p = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz, tol);
        if (p >= 0) {
            obs[k] = static_cast<double>(run.intensity[static_cast<size_t>(p)]);
            if (k == 0) out_ppm = 1e6 * (run.mz[static_cast<size_t>(p)] - tmz) / tmz;
        }
    }
    double sum_obs = obs[0] + obs[1] + obs[2];
    if (sum_obs <= 0.0) return;
    out_log_int = std::log1p(sum_obs);
    double nobs = std::sqrt(obs[0]*obs[0] + obs[1]*obs[1] + obs[2]*obs[2]);
    if (nobs <= 0.0) return;
    auto theo = averagine_envelope3(neutral_mass);
    out_cos = (obs[0]*theo[0] + obs[1]*theo[1] + obs[2]*theo[2]) / nobs;
}

// Integrate MS1 XIC peak area around MS2 retention time via local hill-climb + valley peak-following.
// Eliminates DDA trigger-shoulder intensity compression while avoiding jumping across valleys onto
// co-eluting isobaric interferences.
inline void integrate_ms1_xic(
    const SpectraRun& run,
    const std::vector<int32_t>& ms1_indices,
    const std::vector<float>& ms1_rts,
    int32_t nearest_pos,
    float rt_ms2,
    double mono_mz,
    int32_t charge,
    double neutral_mass,
    double pre_tol_ppm,
    double& out_cos,
    double& out_ppm,
    double& out_log_area,
    double& out_apex_dt
) {
    out_cos = 0.0;
    out_ppm = 0.0;
    out_log_area = 0.0;
    out_apex_dt = 0.0;
    const int n_ms1 = static_cast<int>(ms1_indices.size());
    if (n_ms1 == 0 || nearest_pos < 0 || nearest_pos >= n_ms1 || charge <= 0 || mono_mz <= 0.0) return;

    constexpr float WIN_HALF_MIN = 0.75f;
    constexpr int MAX_HALF_SCANS = 80;
    int j_lo = std::max(0, nearest_pos - MAX_HALF_SCANS);
    int j_hi = std::min(n_ms1 - 1, nearest_pos + MAX_HALF_SCANS);
    while (j_lo < nearest_pos && (rt_ms2 - ms1_rts[static_cast<size_t>(j_lo)]) > WIN_HALF_MIN) ++j_lo;
    while (j_hi > nearest_pos && (ms1_rts[static_cast<size_t>(j_hi)] - rt_ms2) > WIN_HALF_MIN) --j_hi;
    const int W = j_hi - j_lo + 1;
    if (W <= 0) return;
    const int c0 = nearest_pos - j_lo;

    constexpr int MAX_W = 2 * MAX_HALF_SCANS + 1;
    double m0[MAX_W], m1[MAX_W], m2[MAX_W], ppm0[MAX_W], sig[MAX_W], sm[MAX_W];
    float rts[MAX_W];

    auto theo = averagine_envelope3(neutral_mass);
    double theo1_ratio = theo[1] / std::max(1e-6, theo[0]);
    double step = MASS_C13_DIFF / static_cast<double>(charge);

    for (int i = 0; i < W; ++i) {
        int pos = j_lo + i;
        rts[i] = ms1_rts[static_cast<size_t>(pos)];
        int32_t sidx = ms1_indices[static_cast<size_t>(pos)];
        int64_t lo = run.offsets[static_cast<size_t>(sidx)];
        int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, ep = 0.0;
        if (lo < hi) {
            double tmz0 = mono_mz;
            double tol0 = std::max(0.002, tmz0 * pre_tol_ppm * 1e-6);
            int64_t p0 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz0, tol0);
            if (p0 >= 0) {
                v0 = static_cast<double>(run.intensity[static_cast<size_t>(p0)]);
                ep = 1e6 * (run.mz[static_cast<size_t>(p0)] - tmz0) / tmz0;
            }
            double tmz1 = mono_mz + step;
            double tol1 = std::max(0.002, tmz1 * pre_tol_ppm * 1e-6);
            int64_t p1 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz1, tol1);
            if (p1 >= 0) v1 = static_cast<double>(run.intensity[static_cast<size_t>(p1)]);
            double tmz2 = mono_mz + 2.0 * step;
            double tol2 = std::max(0.002, tmz2 * pre_tol_ppm * 1e-6);
            int64_t p2 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz2, tol2);
            if (p2 >= 0) v2 = static_cast<double>(run.intensity[static_cast<size_t>(p2)]);
        }
        m0[i] = v0; m1[i] = v1; m2[i] = v2; ppm0[i] = ep;
        // Averagine-bounded M0 + M1 suppresses co-eluting M+1 interference at low abundance
        double v1_eff = (v0 > 0.0) ? std::min(v1, v0 * theo1_ratio * 2.0) : 0.0;
        sig[i] = v0 + v1_eff;
    }

    // 3-point triangular smoothing [0.25, 0.5, 0.25] for stable apex/valley detection
    for (int i = 0; i < W; ++i) {
        double l = (i > 0) ? sig[i - 1] : sig[i];
        double r = (i + 1 < W) ? sig[i + 1] : sig[i];
        sm[i] = 0.25 * l + 0.5 * sig[i] + 0.25 * r;
    }

    // Seed apex search at c0 (or nearest nonzero scan within +-0.12 min if trigger fell in a 1-scan dropout)
    int seed = c0;
    if (sm[seed] <= 0.0) {
        double best_d = 1e9;
        for (int i = 0; i < W; ++i) {
            if (sm[i] > 0.0) {
                double d = std::abs(static_cast<double>(rts[i] - rt_ms2));
                if (d <= 0.12 && d < best_d) {
                    best_d = d;
                    seed = i;
                }
            }
        }
    }
    if (sm[seed] <= 0.0) {
        // Fallback: check if M+1 alone exists at nearest scan (for isotope cosine feature only)
        double sum_raw = m0[c0] + m1[c0] + m2[c0];
        if (sum_raw > 0.0) {
            double nobs = std::sqrt(m0[c0]*m0[c0] + m1[c0]*m1[c0] + m2[c0]*m2[c0]);
            if (nobs > 0.0) out_cos = (m0[c0]*theo[0] + m1[c0]*theo[1] + m2[c0]*theo[2]) / nobs;
        }
        return;
    }

    // Climb uphill both left and right from seed (up to +-0.30 min), allowing tiny <=10% jitter
    auto climb = [&](int dir) -> int {
        int cur = seed;
        int best = seed;
        double best_v = sm[seed];
        while (true) {
            int nxt = cur + dir;
            if (nxt < 0 || nxt >= W) break;
            if (std::abs(rts[nxt] - rt_ms2) > 0.30f) break;
            if (sm[nxt] <= 0.0) break;
            if (sm[nxt] >= best_v) {
                best_v = sm[nxt];
                best = nxt;
                cur = nxt;
            } else if (sm[nxt] >= 0.88 * best_v) {
                cur = nxt;
            } else {
                break;
            }
        }
        return best;
    };
    int a_l = climb(-1);
    int a_r = climb(+1);
    int apex = (sm[a_r] >= sm[a_l]) ? a_r : a_l;
    double apex_v = sm[apex];

    // Walk downhill left and right to chromatographic peak boundaries (valley or baseline)
    int pk_l = apex;
    double min_l = apex_v;
    int zeros_l = 0;
    for (int i = apex - 1; i >= 0; --i) {
        if (sig[i] <= 0.0) ++zeros_l; else zeros_l = 0;
        if (zeros_l >= 2) break;
        if (sm[i] < min_l) min_l = sm[i];
        if (sm[i] > 1.25 * min_l && min_l < 0.75 * apex_v) break;
        pk_l = i;
        if (sm[i] < 0.015 * apex_v) break;
    }
    int pk_r = apex;
    double min_r = apex_v;
    int zeros_r = 0;
    for (int i = apex + 1; i < W; ++i) {
        if (sig[i] <= 0.0) ++zeros_r; else zeros_r = 0;
        if (zeros_r >= 2) break;
        if (sm[i] < min_r) min_r = sm[i];
        if (sm[i] > 1.25 * min_r && min_r < 0.75 * apex_v) break;
        pk_r = i;
        if (sm[i] < 0.015 * apex_v) break;
    }

    // Trapezoidal area in intensity * seconds over [pk_l, pk_r]
    double area = 0.0;
    if (pk_l < pk_r) {
        for (int i = pk_l; i < pk_r; ++i) {
            double dt_s = std::max(0.0, static_cast<double>(rts[i + 1] - rts[i]) * 60.0);
            area += 0.5 * (sig[i] + sig[i + 1]) * dt_s;
        }
    }
    if (area <= 0.0) {
        double dt_s = 1.0;
        if (apex > 0 && apex + 1 < W) dt_s = 0.5 * static_cast<double>(rts[apex + 1] - rts[apex - 1]) * 60.0;
        else if (apex > 0) dt_s = static_cast<double>(rts[apex] - rts[apex - 1]) * 60.0;
        else if (apex + 1 < W) dt_s = static_cast<double>(rts[apex + 1] - rts[apex]) * 60.0;
        area = sig[apex] * std::max(0.05, dt_s);
    }
    out_log_area = std::log1p(std::max(0.0, area));
    out_apex_dt = std::abs(static_cast<double>(rts[apex] - rt_ms2));

    // Apex isotope cosine & M0 ppm averaged over [apex-1, apex+1] (restricted to [pk_l, pk_r])
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, wp = 0.0, sp = 0.0;
    int e_lo = std::max(pk_l, apex - 1);
    int e_hi = std::min(pk_r, apex + 1);
    for (int i = e_lo; i <= e_hi; ++i) {
        s0 += m0[i]; s1 += m1[i]; s2 += m2[i];
        if (m0[i] > 0.0) { sp += m0[i] * ppm0[i]; wp += m0[i]; }
    }
    if (wp > 0.0) out_ppm = sp / wp;
    double nobs = std::sqrt(s0*s0 + s1*s1 + s2*s2);
    if (nobs > 0.0) {
        out_cos = (s0*theo[0] + s1*theo[1] + s2*theo[2]) / nobs;
    }
}

// Strictly label-free deterministic tie-break hash (never touches decoy_rank, seq_idx, or pf_idx).
inline uint64_t label_free_cand_hash(
    const Peptidoform& pf,
    const std::string& seq,
    int8_t charge,
    int8_t iso_err
) {
    uint64_t h = fnv1a_64(seq);
    uint64_t p = static_cast<uint64_t>(static_cast<uint32_t>(pf.pair_id));
    uint64_t meta = static_cast<uint64_t>(static_cast<uint8_t>(charge))
                  | (static_cast<uint64_t>(static_cast<uint8_t>(iso_err)) << 8)
                  | (static_cast<uint64_t>(pf.n_mods) << 16)
                  | (static_cast<uint64_t>(pf.mod_type[0]) << 24)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[0])) << 32)
                  | (static_cast<uint64_t>(pf.mod_type[1]) << 40)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[1])) << 48);
    h ^= splitmix64(p);
    h ^= splitmix64(meta);
    return splitmix64(h);
}

} // namespace detail

// Score all MS2 spectra against DigestDB using exact precursor-mass binary search.
// Unified zero-tuning, resolution-agnostic pipeline:
//   1. Removes residual precursor (+M+1/+M+2) and primary H2O/NH3 neutral-loss peaks.
//   2. Computes continuous ±75 Da background-subtracted XCorr (xcorr, Bennett-Chernoff tail log-surprise xcorr_z)
//      on 100-Da-normalized sqrt-intensity peaks via O(1) prefix sums.
//   3. Applies occupancy-bounded per-100-Da denoising (2*tol*K/100 <= 0.10) for hyperscore & Poisson-LLR
//      (suppresses low-res ITMS baseline noise grass while retaining all peaks on high-res FTMS/TOF).
//   4. Combines fragment score with continuous Student-t precursor mass LL, fragment-mass Bayes factor,
//      and empirical isotope-error log-prior for top-K selection.
//   5. Integrates MS1 XIC peak area for retained hits.
// Disjoint-slice parallel over spectra: 1t == Nt byte-identical!
inline std::vector<PsmHit> search_dda(
    const SpectraRun& run,
    const DigestDB& db,
    double pre_tol_ppm,
    double pre_shift_ppm,
    double frag_tol_ppm,
    double frag_tol_da,
    double frag_shift_ppm,
    double frag_shift_da,
    int min_iso_err,
    int max_iso_err,
    int min_charge,
    int max_charge,
    int top_k_per_spec,
    bool static_carbam_c,
    bool include_phospho_nl,
    int n_threads = 0,
    double pre_sigma_ppm = 0.0,
    double frag_sigma_ppm = 0.0,
    double frag_sigma_da = 0.0,
    std::array<double, 4> iso_log_prior = {0.0, 0.0, 0.0, 0.0},
    int max_spectra = 0,
    bool compute_ms1 = true
) {
    const auto& aa = aa_mass_table(static_carbam_c);
    const int64_t n_spec = run.n_spectra;
    const int64_t n_pf = static_cast<int64_t>(db.peptidoforms.size());
    if (n_spec == 0 || n_pf == 0) return {};

    std::vector<int32_t> ms1_indices;
    std::vector<float> ms1_rts;
    std::vector<int32_t> all_ms2;
    for (int64_t i = 0; i < n_spec; ++i) {
        if (run.ms_level[static_cast<size_t>(i)] == 1) {
            ms1_indices.push_back(static_cast<int32_t>(i));
            ms1_rts.push_back(run.rt_min[static_cast<size_t>(i)]);
        } else if (run.ms_level[static_cast<size_t>(i)] == 2) {
            all_ms2.push_back(static_cast<int32_t>(i));
        }
    }
    if (all_ms2.empty()) return {};
    if (ms1_rts.size() > 1) {
        auto rt_less = [](float a, float b) noexcept {
            const bool na = std::isnan(a), nb = std::isnan(b);
            if (na != nb) return !na; // finite before NaN (strict weak ordering)
            return a < b;
        };
        if (!std::is_sorted(ms1_rts.begin(), ms1_rts.end(), rt_less)) {
            std::stable_sort(ms1_indices.begin(), ms1_indices.end(), [&](int32_t a, int32_t b) {
                return rt_less(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]);
            });
            for (size_t i = 0; i < ms1_indices.size(); ++i) {
                ms1_rts[i] = run.rt_min[static_cast<size_t>(ms1_indices[i])];
            }
        }
    }

    std::vector<int32_t> ms2_indices;
    if (max_spectra > 0 && static_cast<int64_t>(all_ms2.size()) > max_spectra) {
        size_t step = std::max<size_t>(1, all_ms2.size() / static_cast<size_t>(max_spectra));
        ms2_indices.reserve(all_ms2.size() / step + 1);
        for (size_t i = 0; i < all_ms2.size(); i += step) ms2_indices.push_back(all_ms2[i]);
    } else {
        ms2_indices.swap(all_ms2);
    }
    const int64_t n_ms2 = static_cast<int64_t>(ms2_indices.size());
    if (n_ms2 == 0) return {};

    const bool use_pre_ll = (pre_sigma_ppm > 0.0);
    const double pre_sig_eff = std::max(0.8, pre_sigma_ppm);
    const bool use_frag_ll = (frag_sigma_ppm > 0.0 || frag_sigma_da > 0.0);
    constexpr double SQRT_2_OVER_PI = 0.7978845608028654;

    std::vector<std::vector<PsmHit>> per_spec(static_cast<size_t>(n_ms2));

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#else
    (void)n_threads;
#endif
    {
        struct CandScore {
            int32_t pf_idx;
            int8_t charge;
            int8_t iso_err;
            double hyperscore;
            double poisson_ll;
            double xcorr;
            double xcorr_z;
            double nl_xcorr;
            double matched_int_frac;
            double sqrt_cosine;
            double series_cont;
            double max_run;
            double n_b, n_y, n_b2, n_y2, n_theo;
            double frag_rms_err;
            double frag_mass_ll;
            double frag_med_ppm;
            double frag_med_da;
            double frag_mad_ppm;
            double frag_mad_da;
            double pre_ppm;
            double pre_da;
            double comb;
        };
        std::vector<CandScore> cands;
        cands.reserve(256);
        std::vector<size_t> kept_idx;
        kept_idx.reserve(16);
        std::vector<double> b_mass;
        std::vector<double> err_ppm;
        std::vector<double> err_da;
        b_mass.reserve(64);
        err_ppm.reserve(128);
        err_da.reserve(128);

        // Thread-local per-spectrum cleaned/normalized & denoised peak buffers
        std::vector<double> cln_mz, den_mz;
        std::vector<float>  cln_int, cln_y, den_int, den_sq;
        std::vector<uint8_t> cln_is_den;
        cln_mz.reserve(1024); cln_int.reserve(1024); cln_y.reserve(1024); cln_is_den.reserve(1024);
        den_mz.reserve(512);  den_int.reserve(512);

        constexpr int N_BINS = 40;
        constexpr double BIN_W = 100.0;
        std::vector<int> bin_pks[N_BINS];
        for (int b = 0; b < N_BINS; ++b) bin_pks[b].reserve(64);
        double bin_max_sq[N_BINS];
        int32_t bin_cnt_den[N_BINS];
        double bin_mean_w[N_BINS];
        double bin_info[N_BINS];
        double bin_miss_pen[N_BINS];
        const bool const_frag_tol = (frag_tol_ppm <= 0.0);

        int32_t cln_off[detail::DDA_IDX_SZ + 1];
        int32_t den_off[detail::DDA_IDX_SZ + 1];
        double pref_y[detail::DDA_IDX_SZ + 1];
        double pref_y2[detail::DDA_IDX_SZ + 1];

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t mi = 0; mi < n_ms2; ++mi) {
            int32_t sidx = ms2_indices[static_cast<size_t>(mi)];
            int64_t lo = run.offsets[static_cast<size_t>(sidx)];
            int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
            if (hi - lo < 6) continue;
            double pmz = run.precursor_mz[static_cast<size_t>(sidx)];
            if (pmz <= 100.0) continue;

            int32_t obs_z = run.precursor_charge[static_cast<size_t>(sidx)];
            int z_lo = (obs_z >= min_charge && obs_z <= std::max(max_charge, 6)) ? obs_z : min_charge;
            int z_hi = (obs_z >= min_charge && obs_z <= std::max(max_charge, 6)) ? obs_z : max_charge;
            if (obs_z == 1 && min_charge == 1) { z_lo = 1; z_hi = 1; }

            // Step 1: Exclude residual precursor (+M+1/+M+2) and primary H2O/NH3 neutral-loss peaks
            double tol_pmz = std::max(frag_tol_da, pmz * frag_tol_ppm * 1e-6);
            double exc_iso = std::max(0.01, 1.2 * tol_pmz);
            double exc_nl  = std::max(0.01, tol_pmz);
            double exc_z = (obs_z >= 1 && obs_z <= 8) ? static_cast<double>(obs_z) : 0.0;

            cln_mz.clear(); cln_int.clear();
            double max_i_raw = 0.0;
            for (int64_t p = lo; p < hi; ++p) {
                float fi = run.intensity[static_cast<size_t>(p)];
                if (fi <= 0.0f) continue;
                double m = run.mz[static_cast<size_t>(p)];
                bool drop = (std::abs(m - pmz) <= exc_iso);
                if (!drop && exc_z > 0.0) {
                    if (std::abs(m - (pmz + MASS_C13_DIFF / exc_z)) <= exc_iso ||
                        std::abs(m - (pmz + 2.0 * MASS_C13_DIFF / exc_z)) <= exc_iso ||
                        std::abs(m - (pmz - MASS_H2O / exc_z)) <= exc_nl ||
                        std::abs(m - (pmz - MASS_NH3 / exc_z)) <= exc_nl) {
                        drop = true;
                    }
                    if (!drop && include_phospho_nl && std::abs(m - (pmz - MASS_H3PO4 / exc_z)) <= exc_nl) {
                        drop = true;
                    }
                }
                if (drop) continue;
                cln_mz.push_back(m);
                cln_int.push_back(fi);
                if (static_cast<double>(fi) > max_i_raw) max_i_raw = static_cast<double>(fi);
            }
            const int n_cln = static_cast<int>(cln_mz.size());
            if (n_cln < 5 || max_i_raw <= 0.0) continue;

            // Step 2: 100-Da window sqrt-intensity normalization (with soft floor against empty-bin noise inflation)
            for (int b = 0; b < N_BINS; ++b) {
                bin_pks[b].clear();
                bin_max_sq[b] = 0.0;
                bin_cnt_den[b] = 0;
                bin_mean_w[b] = 0.5;
            }
            cln_y.resize(static_cast<size_t>(n_cln));
            for (int i = 0; i < n_cln; ++i) {
                double sq = std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(i)]));
                int b = static_cast<int>(cln_mz[static_cast<size_t>(i)] / BIN_W);
                if (b < 0) b = 0;
                if (b >= N_BINS) b = N_BINS - 1;
                if (sq > bin_max_sq[b]) bin_max_sq[b] = sq;
                bin_pks[b].push_back(i);
            }
            double sq_floor = 0.15 * std::sqrt(max_i_raw);
            std::fill(std::begin(pref_y), std::end(pref_y), 0.0);
            std::fill(std::begin(pref_y2), std::end(pref_y2), 0.0);
            for (int i = 0; i < n_cln; ++i) {
                int b = static_cast<int>(cln_mz[static_cast<size_t>(i)] / BIN_W);
                if (b < 0) b = 0;
                if (b >= N_BINS) b = N_BINS - 1;
                double denom = std::max(bin_max_sq[b], sq_floor);
                double yv = std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(i)])) / denom;
                cln_y[static_cast<size_t>(i)] = static_cast<float>(yv);
                int c = static_cast<int>(cln_mz[static_cast<size_t>(i)]);
                if (c < 0) c = 0;
                if (c >= detail::DDA_IDX_SZ) c = detail::DDA_IDX_SZ - 1;
                pref_y[c + 1] += yv;
                pref_y2[c + 1] += yv * yv;
            }
            for (int c = 1; c <= detail::DDA_IDX_SZ; ++c) {
                pref_y[c] += pref_y[c - 1];
                pref_y2[c] += pref_y2[c - 1];
            }
            detail::build_cell_index(cln_mz.data(), n_cln, cln_off);

            // Step 3: Occupancy-bounded per-100-Da denoising (2*tol_b*K_b/100 <= 0.10)
            // Automatically strips low-res ITMS baseline noise grass (K_b ~ 10-12) while keeping all FTMS/TOF peaks.
            cln_is_den.assign(static_cast<size_t>(n_cln), 0);
            for (int b = 0; b < N_BINS; ++b) {
                auto& bp = bin_pks[b];
                if (bp.empty()) continue;
                double mb = (static_cast<double>(b) + 0.5) * BIN_W;
                double tol_b = std::max(frag_tol_da, mb * frag_tol_ppm * 1e-6);
                int k_cap = static_cast<int>(std::floor((0.10 * BIN_W) / std::max(1e-6, 2.0 * tol_b)));
                if (k_cap < 4) k_cap = 4;
                if (static_cast<int>(bp.size()) > k_cap) {
                    std::nth_element(bp.begin(), bp.begin() + k_cap, bp.end(), [&](int a, int c_idx) {
                        if (cln_int[static_cast<size_t>(a)] != cln_int[static_cast<size_t>(c_idx)]) {
                            return cln_int[static_cast<size_t>(a)] > cln_int[static_cast<size_t>(c_idx)];
                        }
                        return a < c_idx;
                    });
                    bp.resize(static_cast<size_t>(k_cap));
                }
                double sum_w = 0.0;
                for (int idx : bp) {
                    cln_is_den[static_cast<size_t>(idx)] = 1;
                    sum_w += 0.5 + 0.5 * std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(idx)]) / max_i_raw);
                }
                bin_cnt_den[b] = static_cast<int32_t>(bp.size());
                bin_mean_w[b] = sum_w / static_cast<double>(bp.size());
            }
            den_mz.clear(); den_int.clear(); den_sq.clear();
            double tic_den = 0.0;
            for (int i = 0; i < n_cln; ++i) {
                if (cln_is_den[static_cast<size_t>(i)]) {
                    den_mz.push_back(cln_mz[static_cast<size_t>(i)]);
                    den_int.push_back(cln_int[static_cast<size_t>(i)]);
                    den_sq.push_back(std::sqrt(cln_int[static_cast<size_t>(i)]));
                    tic_den += static_cast<double>(cln_int[static_cast<size_t>(i)]);
                }
            }
            double inv_sq_max = 1.0 / std::sqrt(max_i_raw);
            if (const_frag_tol) {
                for (int b = 0; b < N_BINS; ++b) {
                    double rho = (static_cast<double>(bin_cnt_den[b]) + 0.25) / BIN_W;
                    double lam = 2.0 * frag_tol_da * rho;
                    double ph = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
                    bin_info[b] = -std::log(ph);
                    bin_miss_pen[b] = bin_info[b] * ph * bin_mean_w[b];
                }
            }
            const int n_den = static_cast<int>(den_mz.size());
            if (n_den < 4 || tic_den <= 0.0) continue;
            detail::build_cell_index(den_mz.data(), n_den, den_off);

            double inv_tic = 1.0 / tic_den;
            double inv_sq_norm = 1.0 / std::sqrt(tic_den);
            double mz_lo = cln_mz.front();
            double mz_hi = cln_mz.back();

            cands.clear();
            double sum_s = 0.0;
            double sum_s2 = 0.0;
            int64_t n_eval = 0;

            for (int z = z_lo; z <= z_hi; ++z) {
                double corr_pmz = pmz / (1.0 + pre_shift_ppm * 1e-6);
                double obs_neutral_0 = (corr_pmz - MASS_PROTON) * static_cast<double>(z);
                for (int iso = min_iso_err; iso <= max_iso_err; ++iso) {
                    double target_neutral = obs_neutral_0 - static_cast<double>(iso) * MASS_C13_DIFF;
                    if (target_neutral < 400.0) continue;
                    double iso_prior = 0.0;
                    if (iso >= -1 && iso <= 2) iso_prior = iso_log_prior[static_cast<size_t>(iso + 1)];
                    double mass_tol = std::max(0.002, (pmz * pre_tol_ppm * 1e-6) * static_cast<double>(z));
                    auto it_l = std::lower_bound(db.sorted_masses.begin(), db.sorted_masses.end(), target_neutral - mass_tol);
                    auto it_r = std::upper_bound(db.sorted_masses.begin(), db.sorted_masses.end(), target_neutral + mass_tol);
                    int64_t p_l = it_l - db.sorted_masses.begin();
                    int64_t p_r = it_r - db.sorted_masses.begin();

                    for (int64_t pi = p_l; pi < p_r; ++pi) {
                        const auto& pf = db.peptidoforms[static_cast<size_t>(pi)];
                        const std::string& seq = db.sequences[static_cast<size_t>(pf.seq_idx)];
                        const size_t L = seq.size();
                        if (L < 3) continue;

                        double calc_m = pf.neutral_mass;
                        double calc_mz = (calc_m + static_cast<double>(iso) * MASS_C13_DIFF) / static_cast<double>(z) + MASS_PROTON;
                        double pre_da = (corr_pmz - calc_mz) * static_cast<double>(z);
                        double pre_ppm = 1e6 * (corr_pmz - calc_mz) / calc_mz;
                        // Smooth heavy-tailed Student-t (df=4) precursor log-likelihood (zero hard cliff)
                        double ll_pre = 0.0;
                        if (use_pre_ll) {
                            double pz = pre_ppm / pre_sig_eff;
                            ll_pre = -2.5 * std::log1p(0.25 * pz * pz);
                        }

                        b_mass.resize(L);
                        double acc = 0.0;
                        uint8_t phos_st_prefix[128];
                        uint8_t phos_st_cnt = 0;
                        for (size_t k = 0; k < L; ++k) {
                            acc += aa[static_cast<unsigned char>(seq[k])];
                            for (uint8_t m = 0; m < pf.n_mods; ++m) {
                                if (pf.mod_pos[m] == static_cast<int8_t>(k)) {
                                    acc += mod_type_mass(pf.mod_type[m]);
                                    if (pf.mod_type[m] == 2 && (seq[k] == 'S' || seq[k] == 'T')) ++phos_st_cnt;
                                }
                            }
                            b_mass[k] = acc;
                            if (k < 128) phos_st_prefix[k] = phos_st_cnt;
                        }
                        double total_res = acc;

                        int n_b = 0, n_y = 0, n_b2 = 0, n_y2 = 0, n_theo = 0;
                        double matched_i = 0.0;
                        double matched_sq_i = 0.0;
                        double pll = 0.0;
                        double xc = 0.0;
                        double xc_var = 0.0;
                        double rms_sum = 0.0;
                        double fmass_ll = 0.0;
                        int rms_cnt = 0;
                        int cur_b_run = 0, sum_b_run = 0, max_run = 0;
                        int cur_y_run = 0, sum_y_run = 0;
                        err_ppm.clear();
                        err_da.clear();

                        auto check_ion = [&](double theo_mz, bool is_b, int fz, bool count_primary) {
                            if (theo_mz < mz_lo - 1.0 || theo_mz > mz_hi + 1.0) return;
                            double shifted = theo_mz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
                            double tol = std::max(frag_tol_da, shifted * frag_tol_ppm * 1e-6);

                            // Continuous ±75 Da background-subtracted XCorr contribution on full cleaned peaks
                            int cc = static_cast<int>(shifted);
                            if (cc < 0) cc = 0;
                            if (cc >= detail::DDA_IDX_SZ) cc = detail::DDA_IDX_SZ - 1;
                            int w_lo = std::max(0, cc - 75);
                            int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                            double span_w = static_cast<double>(std::max(1, w_hi - w_lo));
                            double frac_w = std::min(1.0, (2.0 * tol) / span_w);
                            double bg = frac_w * (pref_y[w_hi] - pref_y[w_lo]);
                            double m2 = frac_w * (pref_y2[w_hi] - pref_y2[w_lo]);
                            int pk_c = detail::find_best_indexed(cln_mz.data(), cln_y.data(), cln_off, shifted, tol);
                            double y_obs = (pk_c >= 0) ? static_cast<double>(cln_y[static_cast<size_t>(pk_c)]) : 0.0;
                            double ion_w = (fz == 1) ? 1.0 : 0.75;
                            xc += ion_w * (y_obs - bg);
                            xc_var += ion_w * ion_w * std::max(1e-6, m2 - bg * bg);

                            // Occupancy-denoised matching for hyperscore & null-centered Poisson-LLR
                            int b = static_cast<int>(shifted / BIN_W);
                            if (b < 0) b = 0;
                            if (b >= N_BINS) b = N_BINS - 1;
                            double info, miss_pen;
                            if (const_frag_tol) {
                                info = bin_info[b];
                                miss_pen = bin_miss_pen[b];
                            } else {
                                double rho = (static_cast<double>(bin_cnt_den[b]) + 0.25) / BIN_W;
                                double lam = 2.0 * tol * rho;
                                double ph = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
                                info = -std::log(ph);
                                miss_pen = info * ph * bin_mean_w[b];
                            }
                            ++n_theo;

                            int pk = detail::find_best_indexed(den_mz.data(), den_int.data(), den_off, shifted, tol);
                            if (pk >= 0) {
                                double inten = static_cast<double>(den_int[static_cast<size_t>(pk)]);
                                double sq_i = static_cast<double>(den_sq[static_cast<size_t>(pk)]);
                                double w_int = 0.5 + 0.5 * (sq_i * inv_sq_max);
                                // Exact zero-mean null-centered Poisson surprise
                                pll += info * w_int - miss_pen;
                                matched_i += inten;
                                matched_sq_i += sq_i;
                                double dm_da = den_mz[static_cast<size_t>(pk)] - shifted;
                                double dm_ppm = 1e6 * dm_da / shifted;
                                double norm_e = dm_da / tol;
                                rms_sum += norm_e * norm_e;
                                ++rms_cnt;
                                if (use_frag_ll) {
                                    double fsig = std::max(frag_sigma_da, shifted * frag_sigma_ppm * 1e-6);
                                    fsig = std::max(fsig, 0.1 * tol);
                                    double fz_e = dm_da / fsig;
                                    // Smooth Student-t (df=4) vs Uniform(-tol, tol) log-Bayes-factor (clamped to [-2.5, +2.5])
                                    double bf = std::log((SQRT_2_OVER_PI * tol) / fsig) - 2.5 * std::log1p(0.25 * fz_e * fz_e);
                                    fmass_ll += std::clamp(bf, -2.5, 2.5);
                                }
                                err_ppm.push_back(dm_ppm);
                                err_da.push_back(dm_da);
                                if (count_primary) {
                                    if (fz == 1) {
                                        if (is_b) {
                                            ++n_b; ++cur_b_run;
                                            if (cur_b_run >= 2) ++sum_b_run;
                                            if (cur_b_run > max_run) max_run = cur_b_run;
                                        } else {
                                            ++n_y; ++cur_y_run;
                                            if (cur_y_run >= 2) ++sum_y_run;
                                            if (cur_y_run > max_run) max_run = cur_y_run;
                                        }
                                    } else {
                                        if (is_b) ++n_b2; else ++n_y2;
                                    }
                                }
                            } else {
                                pll -= miss_pen;
                                if (count_primary && fz == 1) {
                                    if (is_b) cur_b_run = 0; else cur_y_run = 0;
                                }
                            }
                        };

                        int max_fz = (z >= 3) ? 2 : 1;
                        for (int fz = 1; fz <= max_fz; ++fz) {
                            double inv_fz = 1.0 / static_cast<double>(fz);
                            cur_b_run = 0;
                            for (size_t k = 1; k + 1 < L; ++k) {
                                double bm = b_mass[k];
                                check_ion((bm + fz * MASS_PROTON) * inv_fz, true, fz, true);
                                if (include_phospho_nl && fz == 1 && k < 128 && phos_st_prefix[k] > 0) {
                                    check_ion((bm - MASS_H3PO4 + MASS_PROTON), true, 1, false);
                                }
                            }
                            cur_y_run = 0;
                            for (size_t k = 1; k + 1 < L; ++k) {
                                size_t cut = L - 1 - k;
                                double ym = (total_res - b_mass[cut - 1]) + MASS_H2O;
                                check_ion((ym + fz * MASS_PROTON) * inv_fz, false, fz, true);
                                if (include_phospho_nl && fz == 1 && cut - 1 < 128 && (phos_st_cnt > phos_st_prefix[cut - 1])) {
                                    check_ion((ym - MASS_H3PO4 + MASS_PROTON), false, 1, false);
                                }
                            }
                        }
                        {
                            double y1 = aa[static_cast<unsigned char>(seq[L - 1])] + MASS_H2O + MASS_PROTON;
                            check_ion(y1, false, 1, false);
                        }

                        int nb_tot = n_b + n_b2;
                        int ny_tot = n_y + n_y2;
                        int n_tot_hit = nb_tot + ny_tot;
                        double hs = 0.0;
                        if (n_tot_hit > 0) {
                            double scaled_i = std::max(1e-12, (matched_i / max_i_raw) * 100.0);
                            hs = std::lgamma(static_cast<double>(nb_tot) + 1.0)
                               + std::lgamma(static_cast<double>(ny_tot) + 1.0)
                               + std::log(scaled_i);
                        }
                        // Exact Bennett-Chernoff tail log-surprise (-log P_null(X >= xc)) in nats:
                        // Smoothly interpolates from Gaussian z^2/2 (large V) to Poisson x*log(x/V) (sparse FTMS/short peptides).
                        double xcorr_llr = 0.0;
                        if (xc > 0.0) {
                            double v = std::max(1e-6, xc_var);
                            double u = xc / v;
                            double hu = (u < 1e-4) ? (0.5 * u * u) : ((1.0 + u) * std::log1p(u) - u);
                            xcorr_llr = v * hu;
                        } else if (xc < 0.0) {
                            double v = std::max(1.0, xc_var);
                            xcorr_llr = xc / std::sqrt(v);
                        }
                        double xcorr_z = xcorr_llr;
                        // Continuous Bayesian composite ranking score (all terms in nats)
                        double comb = 0.50 * hs + 0.30 * pll + 0.35 * xcorr_llr + 0.35 * fmass_ll + ll_pre + iso_prior;
                        sum_s += comb;
                        sum_s2 += comb * comb;
                        ++n_eval;

                        if (n_tot_hit >= 2 || pll > 2.0 || xcorr_llr > 4.0) {
                            CandScore cs{};
                            cs.pf_idx = static_cast<int32_t>(pi);
                            cs.charge = static_cast<int8_t>(z);
                            cs.iso_err = static_cast<int8_t>(iso);
                            cs.hyperscore = hs;
                            cs.poisson_ll = pll;
                            cs.xcorr = xc;
                            cs.xcorr_z = xcorr_z;
                            cs.nl_xcorr = 0.0;
                            cs.matched_int_frac = std::min(1.0, matched_i * inv_tic);
                            cs.sqrt_cosine = std::min(1.0, matched_sq_i * inv_sq_norm / std::sqrt(static_cast<double>(std::max(1, n_theo))));
                            cs.series_cont = static_cast<double>(sum_b_run + sum_y_run) / static_cast<double>(std::max<size_t>(1, 2 * (L - 2)));
                            cs.max_run = static_cast<double>(max_run);
                            cs.n_b = static_cast<double>(n_b);
                            cs.n_y = static_cast<double>(n_y);
                            cs.n_b2 = static_cast<double>(n_b2);
                            cs.n_y2 = static_cast<double>(n_y2);
                            cs.n_theo = static_cast<double>(n_theo);
                            cs.frag_rms_err = (rms_cnt > 0) ? std::sqrt(rms_sum / static_cast<double>(rms_cnt)) : 1.0;
                            cs.frag_mass_ll = fmass_ll;
                            if (!err_ppm.empty()) {
                                size_t mid = err_ppm.size() / 2;
                                std::nth_element(err_ppm.begin(), err_ppm.begin() + static_cast<std::ptrdiff_t>(mid), err_ppm.end());
                                cs.frag_med_ppm = err_ppm[mid];
                                for (double& v : err_ppm) v = std::abs(v - cs.frag_med_ppm);
                                std::nth_element(err_ppm.begin(), err_ppm.begin() + static_cast<std::ptrdiff_t>(mid), err_ppm.end());
                                cs.frag_mad_ppm = 1.4826 * err_ppm[mid];
                                std::nth_element(err_da.begin(), err_da.begin() + static_cast<std::ptrdiff_t>(mid), err_da.end());
                                cs.frag_med_da = err_da[mid];
                                for (double& v : err_da) v = std::abs(v - cs.frag_med_da);
                                std::nth_element(err_da.begin(), err_da.begin() + static_cast<std::ptrdiff_t>(mid), err_da.end());
                                cs.frag_mad_da = 1.4826 * err_da[mid];
                            }
                            cs.pre_da = pre_da;
                            cs.pre_ppm = pre_ppm;
                            cs.comb = comb;
                            cands.push_back(cs);
                        }
                    }
                }
            }

            if (cands.empty()) continue;
            auto cand_less = [&](const CandScore& a, const CandScore& b) {
                if (a.comb != b.comb) return a.comb > b.comb;
                if (a.xcorr_z != b.xcorr_z) return a.xcorr_z > b.xcorr_z;
                if (a.hyperscore != b.hyperscore) return a.hyperscore > b.hyperscore;
                if (a.poisson_ll != b.poisson_ll) return a.poisson_ll > b.poisson_ll;
                const auto& pa = db.peptidoforms[static_cast<size_t>(a.pf_idx)];
                const auto& pb = db.peptidoforms[static_cast<size_t>(b.pf_idx)];
                const std::string& sa = db.sequences[static_cast<size_t>(pa.seq_idx)];
                const std::string& sb = db.sequences[static_cast<size_t>(pb.seq_idx)];
                uint64_t ha = detail::label_free_cand_hash(pa, sa, a.charge, a.iso_err);
                uint64_t hb = detail::label_free_cand_hash(pb, sb, b.charge, b.iso_err);
                if (ha != hb) return ha < hb;
                if (sa != sb) return sa < sb;
                if (a.charge != b.charge) return a.charge < b.charge;
                if (a.iso_err != b.iso_err) return a.iso_err < b.iso_err;
                if (pa.n_mods != pb.n_mods) return pa.n_mods < pb.n_mods;
                if (pa.mod_type[0] != pb.mod_type[0]) return pa.mod_type[0] < pb.mod_type[0];
                if (pa.mod_pos[0] != pb.mod_pos[0]) return pa.mod_pos[0] < pb.mod_pos[0];
                if (pa.mod_type[1] != pb.mod_type[1]) return pa.mod_type[1] < pb.mod_type[1];
                if (pa.mod_pos[1] != pb.mod_pos[1]) return pa.mod_pos[1] < pb.mod_pos[1];
                if (pa.neutral_mass != pb.neutral_mass) return pa.neutral_mass < pb.neutral_mass;
                return pa.pair_id < pb.pair_id;
            };
            std::sort(cands.begin(), cands.end(), cand_less);

            double mean_s = (n_eval > 0) ? (sum_s / static_cast<double>(n_eval)) : 0.0;
            double var_s = (n_eval > 1) ? std::max(0.0, (sum_s2 - static_cast<double>(n_eval) * mean_s * mean_s) / static_cast<double>(n_eval - 1)) : 0.0;
            double std_s = std::sqrt(var_s);

            int32_t nearest_ms1_pos = -1;
            float rt_s = run.rt_min[static_cast<size_t>(sidx)];
            if (compute_ms1 && !ms1_rts.empty()) {
                auto it = std::lower_bound(ms1_rts.begin(), ms1_rts.end(), rt_s);
                if (it == ms1_rts.begin()) nearest_ms1_pos = 0;
                else if (it == ms1_rts.end()) nearest_ms1_pos = static_cast<int32_t>(ms1_rts.size() - 1);
                else {
                    size_t i1 = static_cast<size_t>(it - ms1_rts.begin());
                    size_t i0 = i1 - 1;
                    nearest_ms1_pos = static_cast<int32_t>((rt_s - ms1_rts[i0] <= ms1_rts[i1] - rt_s) ? i0 : i1);
                }
            }

            // Evaluate zero-mean background-subtracted CID neutral-loss (b/y - H2O, -NH3) + a2 XCorr
            // on the top 16 candidates (O(1) cost, symmetric across targets & paired decoys)
            constexpr double MASS_CO = 27.99491461957;
            auto eval_nl_ion = [&](double theo_mz, double& nl_s) {
                if (theo_mz < mz_lo - 1.0 || theo_mz > mz_hi + 1.0) return;
                double shifted = theo_mz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
                double tol = std::max(frag_tol_da, shifted * frag_tol_ppm * 1e-6);
                int cc = static_cast<int>(shifted);
                if (cc < 0) cc = 0;
                if (cc >= detail::DDA_IDX_SZ) cc = detail::DDA_IDX_SZ - 1;
                int w_lo = std::max(0, cc - 75);
                int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                double frac_w = std::min(1.0, (2.0 * tol) / static_cast<double>(std::max(1, w_hi - w_lo)));
                double bg = frac_w * (pref_y[w_hi] - pref_y[w_lo]);
                int pk_c = detail::find_best_indexed(cln_mz.data(), cln_y.data(), cln_off, shifted, tol);
                double y_obs = (pk_c >= 0) ? static_cast<double>(cln_y[static_cast<size_t>(pk_c)]) : 0.0;
                nl_s += (y_obs - bg);
            };
            size_t n_ref = std::min<size_t>(16, cands.size());
            for (size_t ri = 0; ri < n_ref; ++ri) {
                auto& cs = cands[ri];
                const auto& pf = db.peptidoforms[static_cast<size_t>(cs.pf_idx)];
                const std::string& seq = db.sequences[static_cast<size_t>(pf.seq_idx)];
                const size_t L = seq.size();
                if (L < 3) continue;
                b_mass.resize(L);
                double acc = 0.0;
                uint8_t h2o_pre[128], nh3_pre[128];
                uint8_t ch2o = 0, cnh3 = 0;
                for (size_t k = 0; k < L; ++k) {
                    char c = seq[k];
                    acc += aa[static_cast<unsigned char>(c)];
                    for (uint8_t m = 0; m < pf.n_mods; ++m) {
                        if (pf.mod_pos[m] == static_cast<int8_t>(k)) acc += mod_type_mass(pf.mod_type[m]);
                    }
                    b_mass[k] = acc;
                    if (c == 'S' || c == 'T' || c == 'E' || c == 'D') ++ch2o;
                    if (c == 'R' || c == 'K' || c == 'Q' || c == 'N') ++cnh3;
                    if (k < 128) { h2o_pre[k] = ch2o; nh3_pre[k] = cnh3; }
                }
                double tot_r = acc;
                double nl_s = 0.0;
                // a2 ion (b2 - CO)
                if (L >= 3) eval_nl_ion(b_mass[1] - MASS_CO + MASS_PROTON, nl_s);
                for (size_t k = 1; k + 1 < L && k < 128; ++k) {
                    double bm = b_mass[k] + MASS_PROTON;
                    if (h2o_pre[k] > 0) eval_nl_ion(bm - MASS_H2O, nl_s);
                    if (nh3_pre[k] > 0) eval_nl_ion(bm - MASS_NH3, nl_s);
                    size_t cut = L - 1 - k;
                    double ym = (tot_r - b_mass[cut - 1]) + MASS_H2O + MASS_PROTON;
                    if (cut - 1 < 128) {
                        if (ch2o > h2o_pre[cut - 1]) eval_nl_ion(ym - MASS_H2O, nl_s);
                        if (cnh3 > nh3_pre[cut - 1]) eval_nl_ion(ym - MASS_NH3, nl_s);
                    }
                }
                cs.nl_xcorr = nl_s / std::sqrt(static_cast<double>(L));
                cs.comb += 0.6 * cs.nl_xcorr;
            }
            if (n_ref > 1) {
                std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(n_ref), cand_less);
            }

            // Retain up to top_k distinct sequences (so positional mod isomers don't crowd out distinct runner-ups)
            kept_idx.clear();
            for (size_t j = 0; j < cands.size() && static_cast<int>(kept_idx.size()) < top_k_per_spec; ++j) {
                int32_t s_j = db.peptidoforms[static_cast<size_t>(cands[j].pf_idx)].seq_idx;
                bool dup = false;
                for (size_t ki : kept_idx) {
                    if (db.peptidoforms[static_cast<size_t>(cands[ki].pf_idx)].seq_idx == s_j) { dup = true; break; }
                }
                if (!dup) kept_idx.push_back(j);
            }
            auto& out_vec = per_spec[static_cast<size_t>(mi)];
            out_vec.reserve(kept_idx.size());
            // Small per-spectrum MS1 XIC cache keyed by (iso_err, charge, rounded mass) to avoid redundant XIC scans
            struct Ms1Cache { int8_t z; double mono_mz; double cos, ppm, log_int, dt; };
            Ms1Cache ms1_cache[8];
            int n_ms1_cache = 0;
            for (int r = 0; r < static_cast<int>(kept_idx.size()); ++r) {
                const size_t ci = kept_idx[static_cast<size_t>(r)];
                const auto& cs = cands[ci];
                const auto& pf = db.peptidoforms[static_cast<size_t>(cs.pf_idx)];
                double next_comb = 0.0;
                double next_pll = 0.0;
                double next_xc = 0.0;
                for (size_t j = 0; j < cands.size(); ++j) {
                    if (j == ci) continue;
                    const auto& o = db.peptidoforms[static_cast<size_t>(cands[j].pf_idx)];
                    if (o.seq_idx != pf.seq_idx) {
                        next_comb = cands[j].comb;
                        next_pll = cands[j].poisson_ll;
                        next_xc = cands[j].xcorr;
                        break;
                    }
                }
                PsmHit h{};
                h.spec_idx = sidx;
                h.scan_num = run.scan_num[static_cast<size_t>(sidx)];
                h.pf_idx = cs.pf_idx;
                h.pair_id = pf.pair_id;
                h.decoy_rank = pf.decoy_rank;
                h.orig_pep_id = pf.orig_pep_id;
                h.seq_idx = pf.seq_idx;
                h.mod_pos[0] = pf.mod_pos[0]; h.mod_pos[1] = pf.mod_pos[1];
                h.mod_type[0] = pf.mod_type[0]; h.mod_type[1] = pf.mod_type[1];
                h.n_mods = pf.n_mods;
                h.missed = pf.missed;
                h.charge = cs.charge;
                h.isotope_err = cs.iso_err;
                h.rank = static_cast<uint8_t>(r);
                h.rt_min = rt_s;
                h.exp_mz = pmz;
                h.calc_mass = pf.neutral_mass;
                h.pre_ppm = cs.pre_ppm;
                h.pre_da = cs.pre_da;
                h.hyperscore = cs.hyperscore;
                h.poisson_ll = cs.poisson_ll;
                h.xcorr = cs.xcorr;
                h.xcorr_z = cs.xcorr_z;
                h.delta_xcorr = (cs.xcorr - next_xc) / std::max(0.5, std::abs(cs.xcorr));
                h.nl_xcorr = cs.nl_xcorr;
                h.comb_score = cs.comb;
                h.delta_next = cs.comb - next_comb;
                h.delta_poisson = cs.poisson_ll - next_pll;
                h.matched_int_frac = cs.matched_int_frac;
                h.sqrt_cosine = cs.sqrt_cosine;
                h.series_cont = cs.series_cont;
                h.max_run = cs.max_run;
                h.n_b = cs.n_b;
                h.n_y = cs.n_y;
                h.n_b2 = cs.n_b2;
                h.n_y2 = cs.n_y2;
                h.n_theo = cs.n_theo;
                h.frag_rms_err = cs.frag_rms_err;
                h.frag_mass_ll = cs.frag_mass_ll;
                h.frag_med_ppm = cs.frag_med_ppm;
                h.frag_med_da = cs.frag_med_da;
                h.frag_mad_ppm = cs.frag_mad_ppm;
                h.frag_mad_da = cs.frag_mad_da;
                h.spec_cand_count = static_cast<double>(n_eval);
                h.spec_score_mean = mean_s;
                h.spec_score_std = std_s;
                h.spec_score_max2 = next_comb;
                if (compute_ms1 && nearest_ms1_pos >= 0) {
                    double mono_mz = ((pf.neutral_mass / static_cast<double>(cs.charge)) + MASS_PROTON) * (1.0 + pre_shift_ppm * 1e-6);
                    bool hit_c = false;
                    for (int k = 0; k < n_ms1_cache; ++k) {
                        if (ms1_cache[k].z == cs.charge && std::abs(ms1_cache[k].mono_mz - mono_mz) < 1e-6) {
                            h.ms1_iso_cos = ms1_cache[k].cos;
                            h.ms1_ppm = ms1_cache[k].ppm;
                            h.ms1_log_int = ms1_cache[k].log_int;
                            h.ms1_apex_dt = ms1_cache[k].dt;
                            hit_c = true;
                            break;
                        }
                    }
                    if (!hit_c) {
                        detail::integrate_ms1_xic(
                            run, ms1_indices, ms1_rts, nearest_ms1_pos, rt_s,
                            mono_mz, cs.charge, pf.neutral_mass,
                            std::max(10.0, pre_tol_ppm),
                            h.ms1_iso_cos, h.ms1_ppm, h.ms1_log_int, h.ms1_apex_dt
                        );
                        if (n_ms1_cache < 8) {
                            ms1_cache[n_ms1_cache++] = Ms1Cache{cs.charge, mono_mz, h.ms1_iso_cos, h.ms1_ppm, h.ms1_log_int, h.ms1_apex_dt};
                        }
                    }
                }
                out_vec.push_back(h);
            }
        }
    }

    size_t total = 0;
    for (const auto& v : per_spec) total += v.size();
    std::vector<PsmHit> hits;
    hits.reserve(total);
    for (const auto& v : per_spec) hits.insert(hits.end(), v.begin(), v.end());
    return hits;
}

} // namespace cupella
