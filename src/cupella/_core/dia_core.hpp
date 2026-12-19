#pragma once
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include "dda_core.hpp"
#include "ptm_core.hpp"
#include <array>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct DiaPeakHit {
    int32_t prec_idx = 0;
    int32_t peak_rank = 0;      // 0 = best apex
    int32_t apex_scan_idx = 0;  // index inside run
    float   rt_apex = 0.0f;
    float   fwhm_scans = 0.0f;
    uint8_t is_staggered = 0;
    // Library spectral similarity (sqrt, linear, log, Pearson, interference-resilient, rank)
    double  lib_cos = 0.0;              // raw sqrt-space Gaussian-weighted cosine
    double  lib_nsa = 0.0;              // normalized spectral contrast angle 1 - 2*acos(cos)/pi
    double  lib_cos_demux = 0.0;        // staggered-demux sqrt-space cosine
    double  lib_cos_lin_demux = 0.0;    // staggered-demux linear-space cosine
    double  lib_cos_log_demux = 0.0;    // staggered-demux log1p-space cosine
    double  lib_pearson_demux = 0.0;    // staggered-demux mean-centered Pearson (sqrt-space)
    double  lib_cos_no_top1 = 0.0;      // demux sqrt-cosine dropping single most-interfered fragment
    double  lib_cos_clipped = 0.0;      // demux sqrt-cosine capping positive excess at median ratio
    double  lib_spearman = 0.0;         // rank correlation between demux areas and library intensities
    double  lib_cos_coel = 0.0;         // sqrt-cosine of coelution-weighted demux areas
    // Fragment matching & intensity coverage
    double  n_frag_matched = 0.0;       // raw hits within apex +- 1 scan
    double  n_frag_demux = 0.0;         // fragments with demux area > 0 in [w0, w1)
    double  n_frag_apex_both = 0.0;     // fragments present in both parities within apex +- 2 scans
    double  frac_frag_demux = 0.0;      // n_frag_demux / nf
    double  matched_lib_frac_raw = 0.0; // library-intensity fraction matched (raw)
    double  matched_lib_frac_demux = 0.0; // library-intensity fraction matched (demux)
    double  n_top3_demux = 0.0;         // top-3 library fragments present in demux
    double  top_frag_rank_match = 0.0;  // 1 / (1 + lib_rank_of_strongest_demux_frag)
    // Staggered-window cycle-consistency
    double  stag_area_ratio = 0.0;      // weighted sum min(a0,a1) / sum max(a0,a1)
    double  stag_med_ratio = 0.0;       // median min(a0,a1) / max(a0,a1) over active fragments
    double  stag_spec_cos = 0.0;        // sqrt-cosine(a0, a1), invariant to edge transmission scale
    double  stag_log_ratio_mad = 0.0;   // MAD of log(a0/a1) across dual-parity fragments
    double  stag_trace_corr = 0.0;      // mean-centered Pearson of interp parity-0 vs parity-1 trace
    double  stag_demux_frac = 0.0;      // sum(demux_area) / sum(raw_area)
    // Co-elution & chromatographic peak shape
    double  coelute_med = 0.0;          // leave-one-out demux cosine median
    double  coelute_mean = 0.0;         // leave-one-out demux cosine library-weighted mean
    double  coel_p_wmean = 0.0;         // leave-one-out mean-centered Pearson (demux) weighted mean
    double  coel_p_med = 0.0;           // leave-one-out mean-centered Pearson (demux) median
    double  coel_p_top3 = 0.0;          // mean pairwise Pearson among top-3 library fragments (demux)
    double  coel_p_raw_wmean = 0.0;     // leave-one-out Pearson on raw trace (weighted mean)
    double  coel_gauss_corr = 0.0;      // Pearson of composite demux trace vs ideal Gaussian
    double  coel_peak_sym = 0.0;        // left-vs-right symmetry Pearson of composite trace
    double  apex_snr = 0.0;             // log1p apex smoothed intensity / out-of-apex background scale
    double  frag_bg_snr = 0.0;          // library-weighted log1p(apex_area / strip_bg_mean)
    double  delta_apex_sm = 0.0;        // log1p(sm_apex / max(second_best_sm, bg_scale))
    // Statistical surprise (100-Da Poisson & exact empirical strip occupancy IDF)
    double  poisson_ll = 0.0;           // 100-Da local-density Poisson LL
    double  idf_ll_raw = 0.0;           // exact out-of-apex empirical occupancy LL (raw)
    double  idf_ll_demux = 0.0;         // exact out-of-apex empirical occupancy LL (demux)
    double  idf_ll_w = 0.0;             // library-weighted empirical occupancy LL (demux)
    // Mass accuracy & temporal stability
    double  frag_rms_err = 0.0;         // Gaussian-averaged normalized RMS ppm error
    double  frag_w_abs_ppm = 0.0;       // library-weighted mean |ppm| / ms2_tol_ppm
    double  frag_med_ppm = 0.0;         // signed median ppm error (for calibration)
    double  frag_mad_ppm = 0.0;         // intra-apex MAD ppm error around frag_med_ppm
    double  frag_ppm_trace_std = 0.0;   // within-fragment temporal ppm jitter near apex
    // MS1 isotope envelope & MS1-MS2 co-elution
    double  ms1_iso_cos = 0.0;          // Gaussian-weighted [M0, M+1, M+2] vs Averagine cosine
    double  ms1_ms2_coelute = 0.0;      // mean-centered Pearson(MS1 M0, MS2 comp) across [w0, w1)
    double  ms1_iso_coelute = 0.0;      // mean-centered Pearson(MS1 M0, MS1 M+1) across [w0, w1)
    double  ms1_m1_frac = 0.0;          // I_{M-1} / (I_{M-1} + I_{M0}) pre-isotope interference
    double  ms1_ppm = 0.0;              // Gaussian-weighted mean M0 ppm error
    double  ms1_area = 0.0;             // Gaussian-weighted M0 + M+1 area
    double  ms1_bg_snr = 0.0;           // log1p(ms1_area / out-of-apex M0 strip background)
    double  xic_area = 0.0;             // Gaussian-weighted integrated demux MS2 area
    double  rank_score = 0.0;           // initial symmetric composite ranking score
    // Complementary theoretical b/y ion support (outside top library transitions)
    double  xby_n_hit = 0.0;
    double  xby_frac = 0.0;
    double  xby_n_both = 0.0;
    double  xby_idf_ll = 0.0;
    double  xby_hyperscore = 0.0;
    double  xby_series_cont = 0.0;
    double  xby_coel_p = 0.0;
    double  xby_gauss_corr = 0.0;
    double  xby_ppm_rms = 1.0;
    double  xby_int_frac = 0.0;
    // Explained MS2 TIC, spectral log-ratio dispersion, sub-scan RT dispersion & MS1-MS2 ratio
    double  lib_int_frac = 0.0;
    double  lib_log_ratio_mad = 0.0;
    double  frag_rt_disp = 0.0;
    double  ms1_ms2_rt_diff = 0.0;
    double  ms1_ms2_area_ratio = 0.0;
    // Joint chimeric NNLS fragment deconvolution (Lawson-Hanson)
    double  nnls_frac = 1.0;
    double  nnls_cos = 0.0;
    double  nnls_interf_frac = 0.0;
    double  nnls_r2_gain = 0.0;
    double  nnls_n_comp = 0.0;
    // Internal local precursor index (used during strip NNLS, not exported as feature)
    int32_t local_pi = 0;
    // Per-fragment Gaussian-weighted integrated demux areas (up to 8 top transitions)
    double  frag_areas[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// Compact deterministic 0.1-Da bucketed m/z-sorted inverted peak index over a subset of scans.
// Enables O(log B + k_hits) full-run XIC extraction instead of O(T * log N_peaks) binary searches.
struct MzPeakEntry {
    double  mz;
    float   inten;
    int32_t local_t;
};

struct MzInvertedIndex {
    static constexpr int    N_BINS = 20000;   // [0, 2000) Da at 0.1 Da; overflow in last bin
    static constexpr double INV_BIN_W = 10.0; // 1 / 0.1 Da
    int64_t n_scans = 0;
    std::vector<int32_t> bin_offsets;         // size N_BINS + 1
    std::vector<MzPeakEntry> peaks;           // sorted by (mz, local_t)
    std::vector<float> scan_rt;               // size n_scans

    static inline int mz_bin(double mz) noexcept {
        if (mz <= 0.0) return 0;
        int b = static_cast<int>(mz * INV_BIN_W);
        return b < N_BINS ? b : (N_BINS - 1);
    }

    inline void query(double lo_mz, double hi_mz, int32_t& out_lo, int32_t& out_hi) const noexcept {
        if (peaks.empty() || lo_mz > hi_mz) { out_lo = 0; out_hi = 0; return; }
        int b0 = mz_bin(lo_mz);
        int b1 = mz_bin(hi_mz);
        int32_t s0 = bin_offsets[static_cast<size_t>(b0)];
        int32_t s1 = bin_offsets[static_cast<size_t>(b1 + 1)];
        const MzPeakEntry* base = peaks.data();
        // Advance to first peak >= lo_mz (binary search when range is large, linear when tiny)
        if (s1 - s0 > 16) {
            int32_t lo = s0, hi = s1;
            while (lo < hi) {
                int32_t mid = lo + ((hi - lo) >> 1);
                if (base[mid].mz < lo_mz) lo = mid + 1;
                else hi = mid;
            }
            s0 = lo;
        } else {
            while (s0 < s1 && base[s0].mz < lo_mz) ++s0;
        }
        int32_t e0 = s0;
        if (s1 - e0 > 16) {
            int32_t lo = e0, hi = s1;
            while (lo < hi) {
                int32_t mid = lo + ((hi - lo) >> 1);
                if (base[mid].mz <= hi_mz) lo = mid + 1;
                else hi = mid;
            }
            e0 = lo;
        } else {
            while (e0 < s1 && base[e0].mz <= hi_mz) ++e0;
        }
        out_lo = s0;
        out_hi = e0;
    }
};

inline MzInvertedIndex build_mz_inverted_index(
    const SpectraRun& run,
    const int32_t* scans,
    int64_t n_scans
) {
    MzInvertedIndex idx;
    idx.n_scans = n_scans;
    idx.bin_offsets.assign(static_cast<size_t>(MzInvertedIndex::N_BINS + 1), 0);
    idx.scan_rt.resize(static_cast<size_t>(n_scans));
    if (n_scans <= 0) return idx;

    int64_t total_peaks = 0;
    for (int64_t t = 0; t < n_scans; ++t) {
        int32_t s = scans[t];
        idx.scan_rt[static_cast<size_t>(t)] = run.rt_min[static_cast<size_t>(s)];
        int64_t lo = run.offsets[static_cast<size_t>(s)];
        int64_t hi = run.offsets[static_cast<size_t>(s + 1)];
        total_peaks += (hi - lo);
        for (int64_t p = lo; p < hi; ++p) {
            int b = MzInvertedIndex::mz_bin(run.mz[static_cast<size_t>(p)]);
            ++idx.bin_offsets[static_cast<size_t>(b + 1)];
        }
    }
    for (int b = 0; b < MzInvertedIndex::N_BINS; ++b) {
        idx.bin_offsets[static_cast<size_t>(b + 1)] += idx.bin_offsets[static_cast<size_t>(b)];
    }
    idx.peaks.resize(static_cast<size_t>(total_peaks));
    std::vector<int32_t> cursor(idx.bin_offsets.begin(), idx.bin_offsets.begin() + MzInvertedIndex::N_BINS);
    for (int64_t t = 0; t < n_scans; ++t) {
        int32_t s = scans[t];
        int64_t lo = run.offsets[static_cast<size_t>(s)];
        int64_t hi = run.offsets[static_cast<size_t>(s + 1)];
        int32_t lt = static_cast<int32_t>(t);
        for (int64_t p = lo; p < hi; ++p) {
            double mz = run.mz[static_cast<size_t>(p)];
            float inten = run.intensity[static_cast<size_t>(p)];
            int b = MzInvertedIndex::mz_bin(mz);
            int32_t dst = cursor[static_cast<size_t>(b)]++;
            idx.peaks[static_cast<size_t>(dst)] = MzPeakEntry{mz, inten, lt};
        }
    }
    for (int b = 0; b < MzInvertedIndex::N_BINS; ++b) {
        int32_t b0 = idx.bin_offsets[static_cast<size_t>(b)];
        int32_t b1 = idx.bin_offsets[static_cast<size_t>(b + 1)];
        if (b1 - b0 > 1) {
            std::sort(idx.peaks.begin() + b0, idx.peaks.begin() + b1,
                      [](const MzPeakEntry& a, const MzPeakEntry& c) {
                          return a.mz < c.mz || (a.mz == c.mz && a.local_t < c.local_t);
                      });
        }
    }
    return idx;
}

namespace dia_detail {

inline double pearson_corr(const double* x, const double* y, int64_t n) noexcept {
    if (n < 3) return 0.0;
    double sx = 0.0, sy = 0.0;
    for (int64_t i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
    double inv_n = 1.0 / static_cast<double>(n);
    double mx = sx * inv_n, my = sy * inv_n;
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if (dx2 <= 1e-24 || dy2 <= 1e-24) return 0.0;
    return std::clamp(num / std::sqrt(dx2 * dy2), -1.0, 1.0);
}

inline double spearman_small(const double* x, const double* y, int64_t n) noexcept {
    if (n < 3) return 0.0;
    double rx[16], ry[16];
    int64_t m = n < 16 ? n : 16;
    auto avg_ranks = [m](const double* a, double* r) {
        for (int64_t i = 0; i < m; ++i) {
            int64_t lt = 0, eq = 0;
            for (int64_t j = 0; j < m; ++j) {
                if (a[j] < a[i]) ++lt;
                else if (a[j] == a[i]) ++eq;
            }
            r[i] = static_cast<double>(lt) + 0.5 * static_cast<double>(eq - 1);
        }
    };
    avg_ranks(x, rx);
    avg_ranks(y, ry);
    return pearson_corr(rx, ry, m);
}

inline double median_inplace(std::vector<double>& v) noexcept {
    if (v.empty()) return 0.0;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    double hi = v[mid];
    if (v.size() % 2 == 1) return hi;
    auto lo_it = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*lo_it + hi);
}

struct SparseFragHit {
    int32_t lt;
    float   inten;
    float   ppm;
};

} // namespace dia_detail

// Extract XICs and score top_p elution apexes for a single DIA isolation strip's precursors.
// win_scans: sorted (by RT) global scan indices belonging to this isolation strip.
// win_parity: optional (nullptr or length n_win_scans) 0/1 parity tag for staggered windows.
// ms1_idx_ptr: optional prebuilt MzInvertedIndex over ms1_scans (if nullptr, built from ms1_scans).
// Disjoint-slice parallel over precursors: 1t == Nt byte-identical!
inline std::vector<DiaPeakHit> score_dia_window_indexed(
    const SpectraRun& run,
    const int32_t* win_scans,
    int64_t n_win_scans,
    const int8_t* win_parity,
    const MzInvertedIndex& ms1_idx,
    int64_t n_prec,
    const int32_t* prec_global_idx,
    const double* prec_mz,
    const int32_t* prec_charge,
    const float* rt_lo,
    const float* rt_hi,
    const int64_t* frag_offsets,
    const double* frag_mz,
    const float* frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads = 0,
    double raw_pick_mix = 0.25,
    const int32_t* prec_pair_id = nullptr,
    const char* seq_buf = nullptr,
    const int32_t* seq_off = nullptr,
    const uint8_t* use_xby = nullptr,
    bool run_nnls = true
) {
    if (n_win_scans < 3 || n_prec == 0 || top_p <= 0) return {};
    constexpr double PI = 3.14159265358979323846;

    // Build per-strip deterministic 0.1-Da inverted peak index (~0.5 ms per strip, ~4-6 MB L3-resident)
    MzInvertedIndex ms2_idx = build_mz_inverted_index(run, win_scans, n_win_scans);
    const std::vector<float>& win_rt = ms2_idx.scan_rt;

    // 100-Da local peak density per scan (for reference Poisson LL)
    constexpr int N_BINS = 40;
    constexpr double BIN_W = 100.0;
    std::vector<float> scan_rho(static_cast<size_t>(n_win_scans) * N_BINS, 0.005f);
    std::vector<double> scan_tic(static_cast<size_t>(n_win_scans), 0.0);
    for (int64_t t = 0; t < n_win_scans; ++t) {
        int32_t s = win_scans[t];
        int64_t lo = run.offsets[static_cast<size_t>(s)];
        int64_t hi = run.offsets[static_cast<size_t>(s + 1)];
        float* row = scan_rho.data() + static_cast<size_t>(t) * N_BINS;
        double tic = 0.0;
        for (int64_t p = lo; p < hi; ++p) {
            int b = static_cast<int>(run.mz[static_cast<size_t>(p)] / BIN_W);
            if (b >= 0 && b < N_BINS) row[b] += static_cast<float>(1.0 / BIN_W);
            tic += static_cast<double>(run.intensity[static_cast<size_t>(p)]);
        }
        scan_tic[static_cast<size_t>(t)] = tic;
    }

    // Staggered parity tables & exact RT-weighted opposite-parity linear interpolation indices
    std::vector<uint8_t> par(static_cast<size_t>(n_win_scans), 0);
    int64_t n_par0 = 0, n_par1 = 0;
    if (win_parity != nullptr) {
        for (int64_t t = 0; t < n_win_scans; ++t) {
            uint8_t p = win_parity[t] != 0 ? 1 : 0;
            par[static_cast<size_t>(t)] = p;
            if (p == 0) ++n_par0; else ++n_par1;
        }
    } else {
        n_par0 = n_win_scans;
    }
    const bool is_staggered = (n_par0 >= 2 && n_par1 >= 2);
    std::vector<int32_t> opp_prev(static_cast<size_t>(n_win_scans), -1);
    std::vector<int32_t> opp_next(static_cast<size_t>(n_win_scans), -1);
    std::vector<float> opp_wp(static_cast<size_t>(n_win_scans), 0.0f);
    std::vector<float> opp_wn(static_cast<size_t>(n_win_scans), 0.0f);
    if (is_staggered) {
        int32_t last_seen[2] = {-1, -1};
        for (int64_t t = 0; t < n_win_scans; ++t) {
            uint8_t p = par[static_cast<size_t>(t)];
            opp_prev[static_cast<size_t>(t)] = last_seen[1 - p];
            last_seen[p] = static_cast<int32_t>(t);
        }
        int32_t next_seen[2] = {-1, -1};
        for (int64_t t = n_win_scans - 1; t >= 0; --t) {
            uint8_t p = par[static_cast<size_t>(t)];
            opp_next[static_cast<size_t>(t)] = next_seen[1 - p];
            next_seen[p] = static_cast<int32_t>(t);
        }
        for (int64_t t = 0; t < n_win_scans; ++t) {
            int32_t ip = opp_prev[static_cast<size_t>(t)];
            int32_t in = opp_next[static_cast<size_t>(t)];
            if (ip >= 0 && in >= 0) {
                float rt = win_rt[static_cast<size_t>(t)];
                float rp = win_rt[static_cast<size_t>(ip)];
                float rn = win_rt[static_cast<size_t>(in)];
                float denom = rn - rp;
                if (denom > 1e-6f) {
                    float wn = std::clamp((rt - rp) / denom, 0.0f, 1.0f);
                    opp_wn[static_cast<size_t>(t)] = wn;
                    opp_wp[static_cast<size_t>(t)] = 1.0f - wn;
                } else {
                    opp_wp[static_cast<size_t>(t)] = 0.5f;
                    opp_wn[static_cast<size_t>(t)] = 0.5f;
                }
            } else if (ip >= 0) {
                opp_wp[static_cast<size_t>(t)] = 1.0f;
            } else if (in >= 0) {
                opp_wn[static_cast<size_t>(t)] = 1.0f;
            }
        }
    }

    // Map each window scan to nearest local MS1 scan index (in [0, ms1_idx.n_scans))
    const int64_t n_ms1 = ms1_idx.n_scans;
    const std::vector<float>& ms1_rt = ms1_idx.scan_rt;
    std::vector<int32_t> win_to_ms1(static_cast<size_t>(n_win_scans), -1);
    for (int64_t t = 0; t < n_win_scans; ++t) {
        if (n_ms1 == 0) break;
        float r = win_rt[static_cast<size_t>(t)];
        auto it = std::lower_bound(ms1_rt.begin(), ms1_rt.end(), r);
        if (it == ms1_rt.begin()) win_to_ms1[static_cast<size_t>(t)] = 0;
        else if (it == ms1_rt.end()) win_to_ms1[static_cast<size_t>(t)] = static_cast<int32_t>(n_ms1 - 1);
        else {
            int64_t i1 = it - ms1_rt.begin();
            int64_t i0 = i1 - 1;
            win_to_ms1[static_cast<size_t>(t)] = (r - ms1_rt[static_cast<size_t>(i0)] <= ms1_rt[static_cast<size_t>(i1)] - r)
                                                 ? static_cast<int32_t>(i0) : static_cast<int32_t>(i1);
        }
    }

    // Gaussian matched-filter kernel of radius ceil(2.5 * sig)
    const double sig = std::clamp(sigma_scans, 0.75, 25.0);
    const int rad = std::clamp(static_cast<int>(std::ceil(2.5 * sig)), 2, 48);
    const int half_w = std::clamp(static_cast<int>(std::ceil(2.0 * sig)), 2, 32);
    std::vector<double> kern(static_cast<size_t>(2 * rad + 1));
    double ksum = 0.0;
    for (int d = -rad; d <= rad; ++d) {
        double v = std::exp(-0.5 * (static_cast<double>(d) / sig) * (static_cast<double>(d) / sig));
        kern[static_cast<size_t>(d + rad)] = v;
        ksum += v;
    }
    for (double& v : kern) v /= ksum;
    // Unnormalized Gaussian weights for apex integration & ideal-Gaussian shape correlation
    std::vector<double> g_wt(static_cast<size_t>(2 * half_w + 1));
    for (int d = -half_w; d <= half_w; ++d) {
        g_wt[static_cast<size_t>(d + half_w)] = std::exp(-0.5 * (static_cast<double>(d) / sig) * (static_cast<double>(d) / sig));
    }

    const int32_t nws32 = static_cast<int32_t>(n_win_scans);
    const double ms1_tol_eff = std::max(10.0, ms1_tol_ppm);
    const double ms2_tol_eff = std::max(1.0, ms2_tol_ppm);
    const double mix_raw = std::clamp(raw_pick_mix, 0.0, 1.0);
    const int max_hits_per_prec = top_p;

    std::vector<std::vector<DiaPeakHit>> per_prec(static_cast<size_t>(n_prec));

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#else
    (void)n_threads;
#endif
    {
        // Thread-local epoch-stamped scratch (zero heap allocs inside hot loop!)
        std::vector<uint32_t> f_ep(static_cast<size_t>(n_win_scans), 0);
        std::vector<float>    f_bi(static_cast<size_t>(n_win_scans), 0.0f);
        std::vector<int32_t>  f_hpos(static_cast<size_t>(n_win_scans), -1);
        uint32_t cur_fep = 1;

        std::vector<uint32_t> s_ep(static_cast<size_t>(n_win_scans), 0);
        std::vector<double>   s_raw_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<double>   s_dem_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<int32_t>  s_raw_c(static_cast<size_t>(n_win_scans), 0);
        std::vector<int32_t>  s_dem_c(static_cast<size_t>(n_win_scans), 0);
        std::vector<int32_t>  s_touched;
        s_touched.reserve(256);
        uint32_t cur_sep = 1;

        std::vector<uint32_t> sm_ep(static_cast<size_t>(n_win_scans), 0);
        std::vector<double>   sm_v(static_cast<size_t>(n_win_scans), 0.0);
        std::vector<int32_t>  sm_touched;
        sm_touched.reserve(512);
        uint32_t cur_smep = 1;

        // MS1 epoch-stamped dedup
        std::vector<uint32_t> m_ep(static_cast<size_t>(std::max<int64_t>(1, n_ms1)), 0);
        std::vector<float>    m_bi(static_cast<size_t>(std::max<int64_t>(1, n_ms1)), 0.0f);
        std::vector<int32_t>  m_hpos(static_cast<size_t>(std::max<int64_t>(1, n_ms1)), -1);
        uint32_t cur_mep = 1;

        std::vector<double> lib_w, lib_lin;
        std::vector<int32_t> f_tot_cnt;
        std::vector<double> f_tot_int;
        std::vector<int32_t> hit_off;
        std::vector<dia_detail::SparseFragHit> all_hits;
        all_hits.reserve(1024);

        // MS1 sparse hits for [M-1, M0, M+1, M+2]
        std::vector<dia_detail::SparseFragHit> ms1_hits[4];
        for (int k = 0; k < 4; ++k) ms1_hits[k].reserve(128);

        std::vector<std::pair<double, int32_t>> peaks;
        peaks.reserve(64);
        std::vector<int32_t> chosen;
        chosen.reserve(8);
        std::vector<double> tmp_vec, ppms, ratio_vec, log_ratio_vec;
        tmp_vec.reserve(16); ppms.reserve(16); ratio_vec.reserve(16); log_ratio_vec.reserve(16);

        // Local dense patch around each chosen apex (nf x W, W <= 65)
        std::vector<double> loc_raw, loc_dem, loc_ppm;
        std::vector<double> loc_c_dem, loc_c_raw, loc_c_p0, loc_c_p1;
        std::vector<double> loc_g, loc_tr_a, loc_tr_b, loc_other;
        std::vector<double> f_area_raw, f_area_dem, f_area_p0, f_area_p1, f_coel_p;
        std::vector<double> loc_ms1[4];
        std::vector<double> xby_mz;
        std::vector<uint8_t> xby_type; // 0=b, 1=y
        std::vector<int16_t> xby_num;
        std::vector<uint8_t> xby_is_lib;
        xby_mz.reserve(64); xby_type.reserve(64); xby_num.reserve(64); xby_is_lib.reserve(64);
        std::vector<double> xby_occ_p;
        std::vector<int32_t> xby_hit_off;
        std::vector<int32_t> xby_hit_lt;
        std::vector<float> xby_hit_i, xby_hit_ppm;
        std::vector<double> loc_xby_tr, frag_cents;
        xby_occ_p.reserve(64); xby_hit_off.reserve(65); xby_hit_lt.reserve(512); xby_hit_i.reserve(512); xby_hit_ppm.reserve(512);
        frag_cents.reserve(16);

        auto bump_fep = [&]() noexcept {
            if (++cur_fep == 0) { std::fill(f_ep.begin(), f_ep.end(), 0); cur_fep = 1; }
        };
        auto bump_sep = [&]() noexcept {
            if (++cur_sep == 0) { std::fill(s_ep.begin(), s_ep.end(), 0); cur_sep = 1; }
        };
        auto bump_smep = [&]() noexcept {
            if (++cur_smep == 0) { std::fill(sm_ep.begin(), sm_ep.end(), 0); cur_smep = 1; }
        };
        auto bump_mep = [&]() noexcept {
            if (++cur_mep == 0) { std::fill(m_ep.begin(), m_ep.end(), 0); cur_mep = 1; }
        };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64)
#endif
        for (int64_t pi = 0; pi < n_prec; ++pi) {
            const int64_t fo = frag_offsets[pi];
            const int64_t fe = frag_offsets[pi + 1];
            const int64_t nf = fe - fo;
            if (nf < 2) continue;

            const float r0 = rt_lo[pi];
            const float r1 = rt_hi[pi];
            if (r0 > r1) continue;
            const int32_t t0 = static_cast<int32_t>(std::lower_bound(win_rt.begin(), win_rt.end(), r0) - win_rt.begin());
            const int32_t t1 = static_cast<int32_t>(std::upper_bound(win_rt.begin(), win_rt.end(), r1) - win_rt.begin());
            const int32_t T = t1 - t0;
            if (T < 3) continue;
            const int32_t t0_pad = std::max<int32_t>(0, t0 - 2);
            const int32_t t1_pad = std::min<int32_t>(nws32, t1 + 2);

            // Normalize library intensities (sqrt-space unit vector + linear normalized)
            lib_w.resize(static_cast<size_t>(nf));
            lib_lin.resize(static_cast<size_t>(nf));
            double lw_sq = 0.0, ll_sum = 0.0;
            for (int64_t f = 0; f < nf; ++f) {
                double lv = std::max(0.0, static_cast<double>(frag_int[fo + f]));
                lib_lin[static_cast<size_t>(f)] = lv;
                ll_sum += lv;
                double w = std::sqrt(lv);
                lib_w[static_cast<size_t>(f)] = w;
                lw_sq += w * w;
            }
            if (lw_sq <= 0.0 || ll_sum <= 0.0) continue;
            const double inv_lw = 1.0 / std::sqrt(lw_sq);
            for (int64_t f = 0; f < nf; ++f) {
                lib_w[static_cast<size_t>(f)] *= inv_lw;
                lib_lin[static_cast<size_t>(f)] /= ll_sum;
            }

            // Query inverted MS2 index for each fragment (O(1) + O(k_hits))
            f_tot_cnt.assign(static_cast<size_t>(nf), 0);
            f_tot_int.assign(static_cast<size_t>(nf), 0.0);
            hit_off.resize(static_cast<size_t>(nf + 1));
            all_hits.clear();
            bump_sep();
            s_touched.clear();
            int n_frags_in_win = 0;
            int n_raw_hit2 = 0;
            const double inv_nf = 1.0 / static_cast<double>(nf);
            const MzPeakEntry* pk_data = ms2_idx.peaks.data();

            for (int64_t f = 0; f < nf; ++f) {
                hit_off[static_cast<size_t>(f)] = static_cast<int32_t>(all_hits.size());
                const double tmz = frag_mz[fo + f] * (1.0 + ms2_shift_ppm * 1e-6);
                const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                const double inv_tmz_ppm = 1e6 / tmz;
                int32_t p0 = 0, p1 = 0;
                ms2_idx.query(tmz - tol, tmz + tol, p0, p1);
                if (p0 >= p1) continue;

                bump_fep();
                int32_t cnt = 0;
                double isum = 0.0;
                const size_t h_start = all_hits.size();
                for (int32_t p = p0; p < p1; ++p) {
                    const MzPeakEntry& pk = pk_data[p];
                    const int32_t lt = pk.local_t;
                    const size_t ltu = static_cast<size_t>(lt);
                    if (f_ep[ltu] != cur_fep) {
                        f_ep[ltu] = cur_fep;
                        f_bi[ltu] = pk.inten;
                        ++cnt;
                        isum += static_cast<double>(pk.inten);
                        if (lt >= t0_pad && lt < t1_pad) {
                            f_hpos[ltu] = static_cast<int32_t>(all_hits.size());
                            all_hits.push_back(dia_detail::SparseFragHit{
                                lt, pk.inten, static_cast<float>((pk.mz - tmz) * inv_tmz_ppm)
                            });
                        } else {
                            f_hpos[ltu] = -1;
                        }
                    } else if (pk.inten > f_bi[ltu]) {
                        isum += static_cast<double>(pk.inten - f_bi[ltu]);
                        f_bi[ltu] = pk.inten;
                        int32_t hp = f_hpos[ltu];
                        if (hp >= 0) {
                            all_hits[static_cast<size_t>(hp)].inten = pk.inten;
                            all_hits[static_cast<size_t>(hp)].ppm = static_cast<float>((pk.mz - tmz) * inv_tmz_ppm);
                        }
                    }
                }
                f_tot_cnt[static_cast<size_t>(f)] = cnt;
                f_tot_int[static_cast<size_t>(f)] = isum;
                const size_t h_end = all_hits.size();
                if (h_end == h_start) continue;
                ++n_frags_in_win;

                // Accumulate composite raw & staggered-demux traces on touched scans in [t0, t1)
                const double wf = lib_w[static_cast<size_t>(f)];
                for (size_t hi = h_start; hi < h_end; ++hi) {
                    const int32_t lt = all_hits[hi].lt;
                    if (lt < t0 || lt >= t1) continue;
                    const double y_obs = static_cast<double>(all_hits[hi].inten);
                    if (y_obs <= 0.0) continue;
                    double y_dem = y_obs;
                    if (is_staggered) {
                        const size_t ltu = static_cast<size_t>(lt);
                        double y_opp = 0.0;
                        int32_t ip = opp_prev[ltu];
                        if (ip >= 0 && f_ep[static_cast<size_t>(ip)] == cur_fep) {
                            y_opp += static_cast<double>(opp_wp[ltu]) * static_cast<double>(f_bi[static_cast<size_t>(ip)]);
                        }
                        int32_t in = opp_next[ltu];
                        if (in >= 0 && f_ep[static_cast<size_t>(in)] == cur_fep) {
                            y_opp += static_cast<double>(opp_wn[ltu]) * static_cast<double>(f_bi[static_cast<size_t>(in)]);
                        }
                        y_dem = std::min(y_obs, y_opp);
                    }
                    const size_t ltu = static_cast<size_t>(lt);
                    if (s_ep[ltu] != cur_sep) {
                        s_ep[ltu] = cur_sep;
                        s_raw_v[ltu] = wf * std::sqrt(y_obs);
                        s_raw_c[ltu] = 1;
                        if (y_dem > 0.0) {
                            s_dem_v[ltu] = wf * std::sqrt(y_dem);
                            s_dem_c[ltu] = 1;
                        } else {
                            s_dem_v[ltu] = 0.0;
                            s_dem_c[ltu] = 0;
                        }
                        s_touched.push_back(lt);
                    } else {
                        s_raw_v[ltu] += wf * std::sqrt(y_obs);
                        if (++s_raw_c[ltu] == 2) ++n_raw_hit2;
                        if (y_dem > 0.0) {
                            s_dem_v[ltu] += wf * std::sqrt(y_dem);
                            ++s_dem_c[ltu];
                        }
                    }
                }
            }
            hit_off[static_cast<size_t>(nf)] = static_cast<int32_t>(all_hits.size());
            if (n_frags_in_win < 2 || n_raw_hit2 == 0) continue;

            // Sparse Gaussian matched-filter smoothing on touched scans
            bump_smep();
            sm_touched.clear();
            for (int32_t lt : s_touched) {
                const size_t ltu = static_cast<size_t>(lt);
                double cr = s_raw_v[ltu] * (static_cast<double>(s_raw_c[ltu]) * inv_nf);
                double cp = cr;
                if (is_staggered) {
                    double cd = s_dem_v[ltu] * (static_cast<double>(s_dem_c[ltu]) * inv_nf);
                    cp = (1.0 - mix_raw) * cd + mix_raw * cr;
                }
                if (cp <= 0.0) continue;
                int32_t u_lo = std::max(t0, lt - rad);
                int32_t u_hi = std::min(t1 - 1, lt + rad);
                for (int32_t u = u_lo; u <= u_hi; ++u) {
                    const size_t uu = static_cast<size_t>(u);
                    double add = cp * kern[static_cast<size_t>(u - lt + rad)];
                    if (sm_ep[uu] != cur_smep) {
                        sm_ep[uu] = cur_smep;
                        sm_v[uu] = add;
                        sm_touched.push_back(u);
                    } else {
                        sm_v[uu] += add;
                    }
                }
            }
            if (sm_touched.empty()) continue;

            // Compute exact sum & local maxima over sm_touched
            auto get_sm = [&](int32_t u) noexcept -> double {
                return (sm_ep[static_cast<size_t>(u)] == cur_smep) ? sm_v[static_cast<size_t>(u)] : 0.0;
            };
            double sum_sm = 0.0;
            peaks.clear();
            for (int32_t u : sm_touched) {
                double v = sm_v[static_cast<size_t>(u)];
                sum_sm += v;
                if (u > t0 && u + 1 < t1 && v > 0.0 && v >= get_sm(u - 1) && v >= get_sm(u + 1)) {
                    peaks.emplace_back(v, u);
                }
            }
            if (peaks.empty()) continue;
            std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });

            // Non-maximum suppression of radius max(2, rad)
            chosen.clear();
            double top_sm0 = peaks[0].first;
            double top_sm1 = 0.0;
            const int32_t nms_r = std::max(2, rad);
            for (const auto& kv : peaks) {
                int32_t tc = kv.second;
                bool clash = false;
                for (int32_t prev : chosen) {
                    if (std::abs(tc - prev) <= nms_r) { clash = true; break; }
                }
                if (!clash) {
                    if (chosen.size() == 1) top_sm1 = kv.first;
                    chosen.push_back(tc);
                    if (static_cast<int>(chosen.size()) >= std::max(max_hits_per_prec, 2)) break;
                }
            }
            const size_t n_score_peaks = std::min(chosen.size(), static_cast<size_t>(max_hits_per_prec));
            if (n_score_peaks == 0) continue;

            // Query MS1 inverted index ONCE per surviving precursor (M-1, M0, M+1, M+2)
            const double pmz = prec_mz[pi];
            const int32_t pz = prec_charge[pi];
            const double p_neutral = (pmz - MASS_PROTON) * static_cast<double>(pz);
            const auto theo_iso = averagine_envelope3(p_neutral);
            double ms1_m0_tot_int = 0.0;
            const bool do_ms1 = (n_ms1 > 0 && pz > 0 && pmz > 0.0);
            if (do_ms1) {
                const double corr_pmz = pmz * (1.0 + ms1_shift_ppm * 1e-6);
                const double iso_step = MASS_C13_DIFF / static_cast<double>(pz);
                const int32_t mt0 = std::max<int32_t>(0, win_to_ms1[static_cast<size_t>(t0)] - 2);
                const int32_t mt1 = std::min<int32_t>(static_cast<int32_t>(n_ms1), win_to_ms1[static_cast<size_t>(t1 - 1)] + 3);
                const MzPeakEntry* mpk = ms1_idx.peaks.data();
                for (int k = 0; k < 4; ++k) {
                    ms1_hits[k].clear();
                    double tmz = corr_pmz + static_cast<double>(k - 1) * iso_step;
                    if (tmz <= 0.0) continue;
                    double mtol = std::max(0.002, tmz * ms1_tol_eff * 1e-6);
                    int32_t p0 = 0, p1 = 0;
                    ms1_idx.query(tmz - mtol, tmz + mtol, p0, p1);
                    if (p0 >= p1) continue;
                    bump_mep();
                    const double inv_ppm = 1e6 / tmz;
                    for (int32_t p = p0; p < p1; ++p) {
                        const MzPeakEntry& pk = mpk[p];
                        int32_t lt = pk.local_t;
                        size_t ltu = static_cast<size_t>(lt);
                        if (m_ep[ltu] != cur_mep) {
                            m_ep[ltu] = cur_mep;
                            m_bi[ltu] = pk.inten;
                            if (k == 1) { ms1_m0_tot_int += static_cast<double>(pk.inten); }
                            if (lt >= mt0 && lt < mt1) {
                                m_hpos[ltu] = static_cast<int32_t>(ms1_hits[k].size());
                                ms1_hits[k].push_back(dia_detail::SparseFragHit{
                                    lt, pk.inten, static_cast<float>((pk.mz - tmz) * inv_ppm)
                                });
                            } else {
                                m_hpos[ltu] = -1;
                            }
                        } else if (pk.inten > m_bi[ltu]) {
                            if (k == 1) ms1_m0_tot_int += static_cast<double>(pk.inten - m_bi[ltu]);
                            m_bi[ltu] = pk.inten;
                            int32_t hp = m_hpos[ltu];
                            if (hp >= 0) {
                                ms1_hits[k][static_cast<size_t>(hp)].inten = pk.inten;
                                ms1_hits[k][static_cast<size_t>(hp)].ppm = static_cast<float>((pk.mz - tmz) * inv_ppm);
                            }
                        }
                    }
                }
            }

            // Precompute complementary theoretical b/y hits ONCE per surviving precursor (strictly T/D symmetric)
            const bool do_xby = (seq_buf != nullptr && seq_off != nullptr && use_xby != nullptr && use_xby[pi] != 0);
            int32_t xby_seq_len = 0;
            int32_t xby_n_extra_theo = 0;
            if (do_xby) {
                const int32_t gpi = prec_global_idx[pi];
                const char* sptr = seq_buf + seq_off[gpi];
                const size_t L = static_cast<size_t>(seq_off[gpi + 1] - seq_off[gpi]);
                xby_seq_len = static_cast<int32_t>(L);
                xby_mz.clear(); xby_type.clear(); xby_num.clear(); xby_is_lib.clear();
                xby_hit_off.clear(); xby_hit_lt.clear(); xby_hit_i.clear(); xby_hit_ppm.clear();
                xby_occ_p.clear();
                if (L >= 5 && L <= 64) {
                    const auto& aa = aa_mass_table(true);
                    double pref[64];
                    double acc = 0.0;
                    bool aa_ok = true;
                    for (size_t j = 0; j < L; ++j) {
                        unsigned char c = static_cast<unsigned char>(sptr[j]);
                        if (c >= 128 || aa[c] < 0.0) { aa_ok = false; break; }
                        acc += aa[c];
                        pref[j] = acc;
                    }
                    if (aa_ok) {
                        const int max_fz = (pz >= 3) ? 2 : 1;
                        int32_t c_lo = chosen[0], c_hi = chosen[0];
                        for (size_t k = 1; k < n_score_peaks; ++k) {
                            if (chosen[k] < c_lo) c_lo = chosen[k];
                            if (chosen[k] > c_hi) c_hi = chosen[k];
                        }
                        c_lo = std::max<int32_t>(0, c_lo - half_w);
                        c_hi = std::min<int32_t>(nws32 - 1, c_hi + half_w);
                        const int32_t excl_w = 4 * half_w + 1;
                        const double n_out_approx = static_cast<double>(std::max<int32_t>(1, nws32 - excl_w));
                        auto add_ion = [&](double imz, uint8_t itype, int16_t inum) {
                            if (imz < 200.0 || imz > 1800.0) return;
                            bool in_lib = false;
                            for (int64_t f = 0; f < nf; ++f) {
                                if (std::abs(frag_mz[fo + f] - imz) <= 0.02) { in_lib = true; break; }
                            }
                            if (!in_lib) ++xby_n_extra_theo;
                            xby_mz.push_back(imz);
                            xby_type.push_back(itype);
                            xby_num.push_back(inum);
                            xby_is_lib.push_back(in_lib ? 1 : 0);
                            xby_hit_off.push_back(static_cast<int32_t>(xby_hit_lt.size()));
                            const double tmz = imz * (1.0 + ms2_shift_ppm * 1e-6);
                            const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                            const double inv_ppm = 1e6 / tmz;
                            int32_t p0 = 0, p1 = 0;
                            ms2_idx.query(tmz - tol, tmz + tol, p0, p1);
                            int32_t cnt = 0;
                            int32_t cnt_near = 0;
                            for (int32_t p = p0; p < p1; ++p) {
                                const MzPeakEntry& pk = pk_data[p];
                                ++cnt;
                                if (pk.local_t >= c_lo && pk.local_t <= c_hi) {
                                    ++cnt_near;
                                    xby_hit_lt.push_back(pk.local_t);
                                    xby_hit_i.push_back(pk.inten);
                                    xby_hit_ppm.push_back(static_cast<float>((pk.mz - tmz) * inv_ppm));
                                }
                            }
                            int32_t out_c = std::max<int32_t>(0, cnt - cnt_near);
                            double po = std::clamp((static_cast<double>(out_c) + 0.5) / (n_out_approx + 1.0), 1e-6, 0.999999);
                            xby_occ_p.push_back(po);
                        };
                        for (int fz = 1; fz <= max_fz; ++fz) {
                            double inv_fz = 1.0 / static_cast<double>(fz);
                            for (size_t cut = 1; cut + 1 < L; ++cut) {
                                add_ion((pref[cut] + fz * MASS_PROTON) * inv_fz, 0, static_cast<int16_t>(cut + 1));
                                double ym = (acc - pref[L - 2 - cut]) + MASS_H2O;
                                add_ion((ym + fz * MASS_PROTON) * inv_fz, 1, static_cast<int16_t>(cut + 1));
                            }
                        }
                        xby_hit_off.push_back(static_cast<int32_t>(xby_hit_lt.size()));
                    }
                }
            }

            // Score each chosen apex using a tiny local dense patch [w0_pad, w1_pad)
            auto& out_vec = per_prec[static_cast<size_t>(pi)];
            for (size_t pk_i = 0; pk_i < n_score_peaks; ++pk_i) {
                const int32_t tc = chosen[pk_i];
                const int32_t w0 = std::max(t0, tc - half_w);
                const int32_t w1 = std::min(t1, tc + half_w + 1);
                const int32_t W = w1 - w0;
                if (W < 3) continue;
                const int32_t w0p = std::max(t0_pad, w0 - 2);
                const int32_t w1p = std::min(t1_pad, w1 + 2);
                const int32_t Wp = w1p - w0p;
                const int32_t ex0 = std::max<int32_t>(0, tc - 2 * half_w);
                const int32_t ex1 = std::min<int32_t>(nws32, tc + 2 * half_w + 1);
                const int32_t n_out_scans = std::max<int32_t>(1, nws32 - (ex1 - ex0));

                // FWHM on smoothed trace around tc
                const double sm_tc = get_sm(tc);
                const double half_val = 0.5 * sm_tc;
                int32_t wl = tc, wr = tc;
                while (wl > t0 && get_sm(wl) > half_val) --wl;
                while (wr + 1 < t1 && get_sm(wr) > half_val) ++wr;
                const float fwhm = static_cast<float>(std::max<int32_t>(1, wr - wl));

                // Out-of-apex background scale of sm
                double in_sm = 0.0;
                for (int32_t u = w0; u < w1; ++u) in_sm += get_sm(u);
                const double bg_mean_sm = std::max(0.0, sum_sm - in_sm) / static_cast<double>(std::max<int32_t>(1, T - W));
                const double snr = std::log1p(sm_tc / std::max(bg_mean_sm, 1e-3));
                const double delta_sm = (pk_i == 0)
                    ? std::log1p(sm_tc / std::max(top_sm1, std::max(bg_mean_sm, 1e-3)))
                    : -std::log1p(top_sm0 / std::max(sm_tc, std::max(bg_mean_sm, 1e-3)));

                // Gaussian weights on [w0, w1) and parity-specific weight sums
                loc_g.resize(static_cast<size_t>(W));
                double gsum_tot = 0.0, gsum_p0 = 0.0, gsum_p1 = 0.0;
                for (int32_t j = 0; j < W; ++j) {
                    int32_t u = w0 + j;
                    double gv = g_wt[static_cast<size_t>(u - tc + half_w)];
                    loc_g[static_cast<size_t>(j)] = gv;
                    gsum_tot += gv;
                    if (par[static_cast<size_t>(u)] == 0) gsum_p0 += gv; else gsum_p1 += gv;
                }
                const double inv_gp0 = (gsum_p0 > 1e-12) ? (1.0 / gsum_p0) : 0.0;
                const double inv_gp1 = (gsum_p1 > 1e-12) ? (1.0 / gsum_p1) : 0.0;

                // Fill tiny dense patch [nf x W] for raw, demux, ppm
                loc_raw.assign(static_cast<size_t>(nf * W), 0.0);
                loc_dem.assign(static_cast<size_t>(nf * W), 0.0);
                loc_ppm.assign(static_cast<size_t>(nf * W), 0.0);
                f_area_raw.assign(static_cast<size_t>(nf), 0.0);
                f_area_dem.assign(static_cast<size_t>(nf), 0.0);
                f_area_p0.assign(static_cast<size_t>(nf), 0.0);
                f_area_p1.assign(static_cast<size_t>(nf), 0.0);
                loc_c_dem.assign(static_cast<size_t>(W), 0.0);
                loc_c_raw.assign(static_cast<size_t>(W), 0.0);
                loc_c_p0.assign(static_cast<size_t>(W), 0.0);
                loc_c_p1.assign(static_cast<size_t>(W), 0.0);

                // Tiny padded buffer for opposite-parity lookup of one fragment at a time
                double pad_i[80];
                int n_matched_raw = 0, n_demux = 0, n_apex_both = 0, n_top3_dem = 0;
                double matched_lfrac_raw = 0.0, matched_lfrac_dem = 0.0;
                double pll = 0.0, idf_raw = 0.0, idf_dem = 0.0, idf_w = 0.0;
                double bg_snr_sum = 0.0;
                double rms_sum = 0.0, w_abs_ppm_sum = 0.0, w_abs_ppm_den = 0.0;
                double ppm_tstd_num = 0.0, ppm_tstd_den = 0.0;
                int strongest_dem_f = -1;
                double strongest_dem_a = 0.0;
                ppms.clear();
                ratio_vec.clear();
                log_ratio_vec.clear();
                const float* rho_row = scan_rho.data() + static_cast<size_t>(tc) * N_BINS;

                for (int64_t f = 0; f < nf; ++f) {
                    const int32_t h0 = hit_off[static_cast<size_t>(f)];
                    const int32_t h1 = hit_off[static_cast<size_t>(f + 1)];
                    int32_t in_ex_cnt = 0;
                    double in_ex_int = 0.0;
                    for (int32_t j = 0; j < Wp; ++j) pad_i[j] = 0.0;
                    for (int32_t hi = h0; hi < h1; ++hi) {
                        const auto& sh = all_hits[static_cast<size_t>(hi)];
                        if (sh.lt >= ex0 && sh.lt < ex1) {
                            ++in_ex_cnt;
                            in_ex_int += static_cast<double>(sh.inten);
                        }
                        if (sh.lt >= w0p && sh.lt < w1p) {
                            pad_i[sh.lt - w0p] = static_cast<double>(sh.inten);
                            if (sh.lt >= w0 && sh.lt < w1) {
                                loc_ppm[static_cast<size_t>(f * W + (sh.lt - w0))] = static_cast<double>(sh.ppm);
                            }
                        }
                    }

                    double a_raw = 0.0, a_dem = 0.0, a_p0 = 0.0, a_p1 = 0.0;
                    double ppm_num = 0.0, ppm_den = 0.0;
                    bool apex_hit = false, apex_p0 = false, apex_p1 = false;
                    const double wf = lib_w[static_cast<size_t>(f)];
                    const double lf = lib_lin[static_cast<size_t>(f)];
                    for (int32_t j = 0; j < W; ++j) {
                        int32_t u = w0 + j;
                        double gv = loc_g[static_cast<size_t>(j)];
                        double yo = pad_i[u - w0p];
                        double yd = yo;
                        if (is_staggered) {
                            double yopp = 0.0;
                            int32_t ip = opp_prev[static_cast<size_t>(u)];
                            if (ip >= w0p && ip < w1p) yopp += static_cast<double>(opp_wp[static_cast<size_t>(u)]) * pad_i[ip - w0p];
                            int32_t in = opp_next[static_cast<size_t>(u)];
                            if (in >= w0p && in < w1p) yopp += static_cast<double>(opp_wn[static_cast<size_t>(u)]) * pad_i[in - w0p];
                            yd = std::min(yo, yopp);
                            if (par[static_cast<size_t>(u)] == 0) {
                                loc_c_p0[static_cast<size_t>(j)] += wf * std::sqrt(yo);
                                loc_c_p1[static_cast<size_t>(j)] += wf * std::sqrt(yopp);
                            } else {
                                loc_c_p1[static_cast<size_t>(j)] += wf * std::sqrt(yo);
                                loc_c_p0[static_cast<size_t>(j)] += wf * std::sqrt(yopp);
                            }
                        }
                        loc_raw[static_cast<size_t>(f * W + j)] = yo;
                        loc_dem[static_cast<size_t>(f * W + j)] = yd;
                        a_raw += gv * yo;
                        a_dem += gv * yd;
                        if (par[static_cast<size_t>(u)] == 0) a_p0 += gv * yo; else a_p1 += gv * yo;
                        if (yo > 0.0) {
                            loc_c_raw[static_cast<size_t>(j)] += wf * std::sqrt(yo);
                            int32_t dt = std::abs(u - tc);
                            if (dt <= 1) apex_hit = true;
                            if (dt <= 2) {
                                if (par[static_cast<size_t>(u)] == 0) apex_p0 = true; else apex_p1 = true;
                                double pw = gv * std::sqrt(yo);
                                ppm_num += pw * loc_ppm[static_cast<size_t>(f * W + j)];
                                ppm_den += pw;
                            }
                        }
                        if (yd > 0.0) {
                            loc_c_dem[static_cast<size_t>(j)] += wf * std::sqrt(yd);
                        }
                    }
                    // Normalized parity mean intensity (removes parity-centering imbalance at tc)
                    double n_p0 = a_p0 * inv_gp0;
                    double n_p1 = a_p1 * inv_gp1;
                    f_area_raw[static_cast<size_t>(f)] = a_raw;
                    f_area_dem[static_cast<size_t>(f)] = a_dem;
                    f_area_p0[static_cast<size_t>(f)] = n_p0;
                    f_area_p1[static_cast<size_t>(f)] = n_p1;

                    if (is_staggered && (n_p0 > 0.0 || n_p1 > 0.0)) {
                        ratio_vec.push_back(std::min(n_p0, n_p1) / std::max(n_p0, n_p1));
                        if (n_p0 > 0.0 && n_p1 > 0.0) {
                            log_ratio_vec.push_back(std::log(n_p0 / n_p1));
                        }
                    }

                    // Out-of-apex exact empirical strip occupancy & background intensity
                    const int32_t out_cnt = std::max<int32_t>(0, f_tot_cnt[static_cast<size_t>(f)] - in_ex_cnt);
                    const double out_int = std::max(0.0, f_tot_int[static_cast<size_t>(f)] - in_ex_int);
                    const double p_occ = std::clamp((static_cast<double>(out_cnt) + 0.5) / (static_cast<double>(n_out_scans) + 1.0), 1e-6, 0.999999);
                    const double bg_mean = out_int / static_cast<double>(n_out_scans);
                    const double info_occ = -std::log(p_occ);

                    // 100-Da Poisson LL
                    const double tmz = frag_mz[fo + f] * (1.0 + ms2_shift_ppm * 1e-6);
                    const int b = std::clamp(static_cast<int>(tmz / BIN_W), 0, N_BINS - 1);
                    const double tol = std::max(0.0015, tmz * ms2_tol_ppm * 1e-6);
                    const double lam = 2.0 * tol * static_cast<double>(rho_row[b]);
                    const double p_hit = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);

                    if (apex_hit) {
                        ++n_matched_raw;
                        matched_lfrac_raw += lf;
                        pll += -std::log(p_hit);
                        idf_raw += info_occ;
                        double pe = (ppm_den > 0.0) ? (ppm_num / ppm_den) : 0.0;
                        double ne = pe / ms2_tol_eff;
                        rms_sum += ne * ne;
                        ppms.push_back(pe);
                        // Within-fragment temporal ppm jitter near apex
                        double j_num = 0.0, j_den = 0.0;
                        int j_cnt = 0;
                        for (int32_t j = 0; j < W; ++j) {
                            int32_t u = w0 + j;
                            if (std::abs(u - tc) <= 3 && loc_raw[static_cast<size_t>(f * W + j)] > 0.0) {
                                double pw = loc_g[static_cast<size_t>(j)];
                                j_num += pw * std::abs(loc_ppm[static_cast<size_t>(f * W + j)] - pe);
                                j_den += pw;
                                ++j_cnt;
                            }
                        }
                        if (j_cnt >= 2 && j_den > 0.0) {
                            ppm_tstd_num += lf * (j_num / j_den);
                            ppm_tstd_den += lf;
                        }
                    } else {
                        pll += 0.25 * std::log(1.0 - p_hit);
                        idf_raw += 0.25 * std::log(1.0 - p_occ);
                    }
                    if (is_staggered ? (apex_p0 && apex_p1) : apex_hit) {
                        ++n_apex_both;
                    }
                    if (a_dem > 0.0) {
                        ++n_demux;
                        matched_lfrac_dem += lf;
                        if (f < 3) ++n_top3_dem;
                        idf_dem += info_occ;
                        idf_w += lf * info_occ;
                        bg_snr_sum += lf * std::log1p((a_dem / std::max(gsum_tot, 1e-12)) / std::max(bg_mean, 1.0));
                        if (ppm_den > 0.0) {
                            w_abs_ppm_sum += lf * std::abs(ppm_num / ppm_den);
                            w_abs_ppm_den += lf;
                        }
                        if (a_dem > strongest_dem_a) {
                            strongest_dem_a = a_dem;
                            strongest_dem_f = static_cast<int>(f);
                        }
                    } else {
                        idf_dem += 0.25 * std::log(1.0 - p_occ);
                    }
                }
                if (n_matched_raw < 2) continue;

                // Spectral similarity metrics (raw & demux)
                double tot_raw = 0.0, tot_dem = 0.0;
                double dot_sr = 0.0, n_sr = 0.0;
                double dot_sd = 0.0, n_sd = 0.0;
                double dot_ld = 0.0, n_ld = 0.0, n_ll = 0.0;
                for (int64_t f = 0; f < nf; ++f) {
                    double ar = f_area_raw[static_cast<size_t>(f)];
                    double ad = f_area_dem[static_cast<size_t>(f)];
                    double wf = lib_w[static_cast<size_t>(f)];
                    double lf = lib_lin[static_cast<size_t>(f)];
                    tot_raw += ar; tot_dem += ad;
                    dot_sr += wf * std::sqrt(ar); n_sr += ar;
                    dot_sd += wf * std::sqrt(ad); n_sd += ad;
                    dot_ld += lf * ad; n_ld += ad * ad; n_ll += lf * lf;
                }
                if (n_sr <= 0.0) continue;
                const double lcos = std::clamp(dot_sr / std::sqrt(n_sr), 0.0, 1.0);
                const double lnsa = 1.0 - 2.0 * std::acos(lcos) / PI;
                const double lcos_dem = (n_sd > 0.0) ? std::clamp(dot_sd / std::sqrt(n_sd), 0.0, 1.0) : 0.0;
                const double lcos_lin = (n_ld > 0.0 && n_ll > 0.0) ? std::clamp(dot_ld / std::sqrt(n_ld * n_ll), 0.0, 1.0) : 0.0;

                // Log-space cosine & sqrt-space mean-centered Pearson & Spearman & clipped & drop-top1-interferer
                double lcos_log = 0.0, lpear = 0.0, lspear = 0.0, lcos_clip = 0.0, lcos_notop1 = lcos_dem;
                if (tot_dem > 0.0) {
                    double d_lg = 0.0, na_lg = 0.0, nl_lg = 0.0;
                    double obs_sq[16], obs_d[16], lib_d[16];
                    int64_t m_cap = nf < 16 ? nf : 16;
                    tmp_vec.clear();
                    for (int64_t f = 0; f < nf; ++f) {
                        double ad = f_area_dem[static_cast<size_t>(f)];
                        double lf = lib_lin[static_cast<size_t>(f)];
                        double la = std::log1p(100.0 * ad / tot_dem);
                        double ll = std::log1p(100.0 * lf);
                        d_lg += la * ll; na_lg += la * la; nl_lg += ll * ll;
                        if (f < m_cap) {
                            obs_sq[f] = std::sqrt(ad);
                            obs_d[f] = ad;
                            lib_d[f] = lf;
                        }
                        if (ad > 0.0 && lf > 1e-6) tmp_vec.push_back(ad / lf);
                    }
                    if (na_lg > 0.0 && nl_lg > 0.0) lcos_log = std::clamp(d_lg / std::sqrt(na_lg * nl_lg), 0.0, 1.0);
                    lpear = dia_detail::pearson_corr(obs_sq, lib_w.data(), m_cap);
                    lspear = dia_detail::spearman_small(obs_d, lib_d, m_cap);

                    if (!tmp_vec.empty()) {
                        double med_scale = dia_detail::median_inplace(tmp_vec);
                        // Clipped cosine (cap additive positive interference at med_scale * lf)
                        double dc = 0.0, nc = 0.0;
                        int worst_f = -1;
                        double worst_exc = 0.0;
                        for (int64_t f = 0; f < nf; ++f) {
                            double ad = f_area_dem[static_cast<size_t>(f)];
                            double lf = lib_lin[static_cast<size_t>(f)];
                            double cap = med_scale * lf;
                            double ac = std::min(ad, cap);
                            dc += lib_w[static_cast<size_t>(f)] * std::sqrt(ac);
                            nc += ac;
                            double exc = ad - cap;
                            if (exc > worst_exc) { worst_exc = exc; worst_f = static_cast<int>(f); }
                        }
                        if (nc > 0.0) lcos_clip = std::clamp(dc / std::sqrt(nc), 0.0, 1.0);
                        // Drop single most positively interfered fragment (when nf >= 3)
                        if (worst_f >= 0 && nf >= 3) {
                            double dn = 0.0, nn = 0.0, ln = 0.0;
                            for (int64_t f = 0; f < nf; ++f) {
                                if (static_cast<int>(f) == worst_f) continue;
                                double ad = f_area_dem[static_cast<size_t>(f)];
                                double wf = lib_w[static_cast<size_t>(f)];
                                dn += wf * std::sqrt(ad);
                                nn += ad;
                                ln += wf * wf;
                            }
                            if (nn > 0.0 && ln > 0.0) lcos_notop1 = std::clamp(dn / std::sqrt(nn * ln), 0.0, 1.0);
                        }
                    }
                }

                // Staggered cycle-consistency metrics
                double stag_ar = 0.0, stag_mr = 0.0, stag_sc = 0.0, stag_lmad = 0.0, stag_tc = 0.0;
                const double stag_df = (tot_raw > 0.0) ? std::clamp(tot_dem / tot_raw, 0.0, 1.0) : 0.0;
                if (is_staggered) {
                    double mn_s = 0.0, mx_s = 0.0, d01 = 0.0, n0 = 0.0, n1 = 0.0;
                    for (int64_t f = 0; f < nf; ++f) {
                        double a0 = f_area_p0[static_cast<size_t>(f)];
                        double a1 = f_area_p1[static_cast<size_t>(f)];
                        double wf = lib_w[static_cast<size_t>(f)];
                        mn_s += wf * std::min(a0, a1);
                        mx_s += wf * std::max(a0, a1);
                        d01 += std::sqrt(a0 * a1);
                        n0 += a0; n1 += a1;
                    }
                    stag_ar = (mx_s > 0.0) ? std::clamp(mn_s / mx_s, 0.0, 1.0) : 0.0;
                    stag_mr = dia_detail::median_inplace(ratio_vec);
                    stag_sc = (n0 > 0.0 && n1 > 0.0) ? std::clamp(d01 / std::sqrt(n0 * n1), 0.0, 1.0) : 0.0;
                    if (log_ratio_vec.size() >= 2) {
                        double mlr = dia_detail::median_inplace(log_ratio_vec);
                        for (double& v : log_ratio_vec) v = std::abs(v - mlr);
                        stag_lmad = 1.4826 * dia_detail::median_inplace(log_ratio_vec);
                    } else if (log_ratio_vec.size() == 1) {
                        stag_lmad = std::abs(log_ratio_vec[0]);
                    } else {
                        stag_lmad = 3.0;
                    }
                    stag_tc = dia_detail::pearson_corr(loc_c_p0.data(), loc_c_p1.data(), W);
                }

                // Co-elution (exact leave-one-out cosine & mean-centered Pearson on demux and raw)
                loc_tr_a.resize(static_cast<size_t>(W));
                loc_other.resize(static_cast<size_t>(W));
                f_coel_p.assign(static_cast<size_t>(nf), 0.0);
                tmp_vec.clear();
                ratio_vec.clear(); // reuse for leave-one-out cosine
                double cp_sum = 0.0, cp_wsum = 0.0;
                double cc_sum = 0.0, cc_wsum = 0.0;
                double cr_sum = 0.0, cr_wsum = 0.0;
                const double* base_c = (tot_dem > 0.0) ? loc_c_dem.data() : loc_c_raw.data();
                const double* base_x = (tot_dem > 0.0) ? loc_dem.data() : loc_raw.data();
                for (int64_t f = 0; f < nf; ++f) {
                    const double wf = lib_w[static_cast<size_t>(f)];
                    const double lf = lib_lin[static_cast<size_t>(f)];
                    double fn = 0.0, on = 0.0, fd = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double fv = std::sqrt(base_x[static_cast<size_t>(f * W + j)]);
                        double ov = std::max(0.0, base_c[j] - wf * fv);
                        loc_tr_a[static_cast<size_t>(j)] = fv;
                        loc_other[static_cast<size_t>(j)] = ov;
                        fn += fv * fv; on += ov * ov; fd += fv * ov;
                    }
                    if (fn > 1e-24 && on > 1e-24) {
                        double c = std::clamp(fd / std::sqrt(fn * on), 0.0, 1.0);
                        ratio_vec.push_back(c);
                        cc_sum += wf * c; cc_wsum += wf;
                        double pc = dia_detail::pearson_corr(loc_tr_a.data(), loc_other.data(), W);
                        f_coel_p[static_cast<size_t>(f)] = pc;
                        tmp_vec.push_back(pc);
                        cp_sum += lf * pc; cp_wsum += lf;
                    }
                    // Raw leave-one-out Pearson
                    double rfn = 0.0, ron = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double fv = std::sqrt(loc_raw[static_cast<size_t>(f * W + j)]);
                        double ov = std::max(0.0, loc_c_raw[static_cast<size_t>(j)] - wf * fv);
                        loc_tr_a[static_cast<size_t>(j)] = fv;
                        loc_other[static_cast<size_t>(j)] = ov;
                        rfn += fv * fv; ron += ov * ov;
                    }
                    if (rfn > 1e-24 && ron > 1e-24) {
                        cr_sum += lf * dia_detail::pearson_corr(loc_tr_a.data(), loc_other.data(), W);
                        cr_wsum += lf;
                    }
                }
                const double c_med = dia_detail::median_inplace(ratio_vec);
                const double c_mean = (cc_wsum > 0.0) ? (cc_sum / cc_wsum) : 0.0;
                const double cp_med = dia_detail::median_inplace(tmp_vec);
                const double cp_wmean = (cp_wsum > 0.0) ? (cp_sum / cp_wsum) : 0.0;
                const double cr_wmean = (cr_wsum > 0.0) ? (cr_sum / cr_wsum) : 0.0;

                // Pairwise Pearson among top-3 library fragments (demux)
                double cp_top3 = 0.0;
                int cp_top3_cnt = 0;
                const int64_t n_t3 = std::min<int64_t>(nf, 3);
                loc_tr_b.resize(static_cast<size_t>(W));
                for (int64_t a = 0; a < n_t3; ++a) {
                    if (f_area_dem[static_cast<size_t>(a)] <= 0.0) continue;
                    for (int32_t j = 0; j < W; ++j) loc_tr_a[static_cast<size_t>(j)] = std::sqrt(loc_dem[static_cast<size_t>(a * W + j)]);
                    for (int64_t b = a + 1; b < n_t3; ++b) {
                        if (f_area_dem[static_cast<size_t>(b)] <= 0.0) continue;
                        for (int32_t j = 0; j < W; ++j) loc_tr_b[static_cast<size_t>(j)] = std::sqrt(loc_dem[static_cast<size_t>(b * W + j)]);
                        cp_top3 += dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), W);
                        ++cp_top3_cnt;
                    }
                }
                if (cp_top3_cnt > 0) cp_top3 /= static_cast<double>(cp_top3_cnt);

                // Co-elution-weighted demux library cosine
                double lcos_coel = 0.0;
                if (tot_dem > 0.0) {
                    double dc = 0.0, nc = 0.0;
                    for (int64_t f = 0; f < nf; ++f) {
                        double cw = std::max(0.0, f_coel_p[static_cast<size_t>(f)]);
                        double ac = f_area_dem[static_cast<size_t>(f)] * cw;
                        dc += lib_w[static_cast<size_t>(f)] * std::sqrt(ac);
                        nc += ac;
                    }
                    if (nc > 0.0) lcos_coel = std::clamp(dc / std::sqrt(nc), 0.0, 1.0);
                }

                // Apex Gaussian shape correlation & left-right symmetry
                const double gauss_corr = dia_detail::pearson_corr(base_c, loc_g.data(), W);
                double peak_sym = 0.0;
                int32_t sym_r = std::min(tc - w0, (w1 - 1) - tc);
                if (sym_r >= 3) {
                    const int32_t cj = tc - w0;
                    for (int32_t d = 0; d < sym_r; ++d) {
                        loc_tr_a[static_cast<size_t>(d)] = base_c[cj - 1 - d];
                        loc_tr_b[static_cast<size_t>(d)] = base_c[cj + 1 + d];
                    }
                    peak_sym = dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), sym_r);
                }

                // MS1 envelope & MS1-MS2 / M0-M+1 co-elution from pre-queried sparse MS1 hits
                double ms1_cos = 0.0, ms1_ppm = 0.0, ms1_area = 0.0, ms1_ms2 = 0.0, ms1_ic = 0.0, ms1_m1f = 0.0, ms1_bsnr = 0.0;
                if (do_ms1) {
                    for (int k = 0; k < 4; ++k) loc_ms1[k].assign(static_cast<size_t>(W), 0.0);
                    const int32_t mw0 = win_to_ms1[static_cast<size_t>(w0)];
                    const int32_t mw1 = win_to_ms1[static_cast<size_t>(w1 - 1)];
                    const int32_t mex0 = win_to_ms1[static_cast<size_t>(ex0)];
                    const int32_t mex1 = win_to_ms1[static_cast<size_t>(ex1 - 1)];
                    double m_in_int = 0.0;
                    double m0_ppm_num = 0.0, m0_ppm_den = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        if (ms1_hits[k].empty()) continue;
                        for (const auto& mh : ms1_hits[k]) {
                            if (k == 1 && mh.lt >= mex0 && mh.lt <= mex1) {
                                m_in_int += static_cast<double>(mh.inten);
                            }
                            if (mh.lt < mw0 || mh.lt > mw1) continue;
                            for (int32_t j = 0; j < W; ++j) {
                                if (win_to_ms1[static_cast<size_t>(w0 + j)] == mh.lt) {
                                    loc_ms1[k][static_cast<size_t>(j)] = static_cast<double>(mh.inten);
                                    if (k == 1) {
                                        double pw = loc_g[static_cast<size_t>(j)] * std::sqrt(static_cast<double>(mh.inten));
                                        m0_ppm_num += pw * static_cast<double>(mh.ppm);
                                        m0_ppm_den += pw;
                                    }
                                }
                            }
                        }
                    }
                    double ma[4] = {0.0, 0.0, 0.0, 0.0};
                    for (int32_t j = 0; j < W; ++j) {
                        double gv = loc_g[static_cast<size_t>(j)];
                        for (int k = 0; k < 4; ++k) ma[k] += gv * loc_ms1[k][static_cast<size_t>(j)];
                    }
                    double nobs = std::sqrt(ma[1] * ma[1] + ma[2] * ma[2] + ma[3] * ma[3]);
                    if (nobs > 0.0) {
                        ms1_cos = std::clamp((ma[1] * theo_iso[0] + ma[2] * theo_iso[1] + ma[3] * theo_iso[2]) / nobs, 0.0, 1.0);
                    }
                    ms1_area = ma[1] + ma[2];
                    if (m0_ppm_den > 0.0) ms1_ppm = m0_ppm_num / m0_ppm_den;
                    if (ma[0] + ma[1] > 0.0) ms1_m1f = ma[0] / (ma[0] + ma[1]);
                    if (ma[1] > 0.0) {
                        for (int32_t j = 0; j < W; ++j) loc_tr_a[static_cast<size_t>(j)] = std::sqrt(loc_ms1[1][static_cast<size_t>(j)]);
                        ms1_ms2 = dia_detail::pearson_corr(loc_tr_a.data(), base_c, W);
                        if (ma[2] > 0.0) {
                            for (int32_t j = 0; j < W; ++j) loc_tr_b[static_cast<size_t>(j)] = std::sqrt(loc_ms1[2][static_cast<size_t>(j)]);
                            ms1_ic = dia_detail::pearson_corr(loc_tr_a.data(), loc_tr_b.data(), W);
                        }
                    }
                    int32_t mn_out = std::max<int32_t>(1, static_cast<int32_t>(n_ms1) - (mex1 - mex0 + 1));
                    double m_bg = std::max(0.0, ms1_m0_tot_int - m_in_int) / static_cast<double>(mn_out);
                    ms1_bsnr = std::log1p((ma[1] / std::max(gsum_tot, 1e-12)) / std::max(m_bg, 1.0));
                }

                DiaPeakHit h{};
                h.prec_idx = prec_global_idx[pi];
                h.peak_rank = static_cast<int32_t>(pk_i);
                h.apex_scan_idx = win_scans[tc];
                h.rt_apex = win_rt[static_cast<size_t>(tc)];
                h.fwhm_scans = fwhm;
                h.is_staggered = is_staggered ? 1 : 0;
                h.lib_cos = lcos;
                h.lib_nsa = lnsa;
                h.lib_cos_demux = lcos_dem;
                h.lib_cos_lin_demux = lcos_lin;
                h.lib_cos_log_demux = lcos_log;
                h.lib_pearson_demux = lpear;
                h.lib_cos_no_top1 = lcos_notop1;
                h.lib_cos_clipped = lcos_clip;
                h.lib_spearman = lspear;
                h.lib_cos_coel = lcos_coel;
                h.n_frag_matched = static_cast<double>(n_matched_raw);
                h.n_frag_demux = static_cast<double>(n_demux);
                h.n_frag_apex_both = static_cast<double>(n_apex_both);
                h.frac_frag_demux = static_cast<double>(n_demux) * inv_nf;
                h.matched_lib_frac_raw = matched_lfrac_raw;
                h.matched_lib_frac_demux = matched_lfrac_dem;
                h.n_top3_demux = static_cast<double>(n_top3_dem);
                h.top_frag_rank_match = (strongest_dem_f >= 0) ? (1.0 / static_cast<double>(1 + strongest_dem_f)) : 0.0;
                h.stag_area_ratio = stag_ar;
                h.stag_med_ratio = stag_mr;
                h.stag_spec_cos = stag_sc;
                h.stag_log_ratio_mad = stag_lmad;
                h.stag_trace_corr = stag_tc;
                h.stag_demux_frac = stag_df;
                h.coelute_med = c_med;
                h.coelute_mean = c_mean;
                h.coel_p_wmean = cp_wmean;
                h.coel_p_med = cp_med;
                h.coel_p_top3 = cp_top3;
                h.coel_p_raw_wmean = cr_wmean;
                h.coel_gauss_corr = gauss_corr;
                h.coel_peak_sym = peak_sym;
                h.apex_snr = snr;
                h.frag_bg_snr = bg_snr_sum;
                h.delta_apex_sm = delta_sm;
                h.poisson_ll = pll;
                h.idf_ll_raw = idf_raw;
                h.idf_ll_demux = idf_dem;
                h.idf_ll_w = idf_w;
                h.frag_rms_err = std::sqrt(rms_sum / static_cast<double>(n_matched_raw));
                h.frag_w_abs_ppm = (w_abs_ppm_den > 0.0) ? (w_abs_ppm_sum / (w_abs_ppm_den * ms2_tol_eff)) : 1.0;
                if (!ppms.empty()) {
                    h.frag_med_ppm = dia_detail::median_inplace(ppms);
                    for (double& v : ppms) v = std::abs(v - h.frag_med_ppm);
                    h.frag_mad_ppm = 1.4826 * dia_detail::median_inplace(ppms);
                }
                h.frag_ppm_trace_std = (ppm_tstd_den > 0.0) ? (ppm_tstd_num / (ppm_tstd_den * ms2_tol_eff)) : 1.0;
                h.ms1_iso_cos = ms1_cos;
                h.ms1_ms2_coelute = ms1_ms2;
                h.ms1_iso_coelute = ms1_ic;
                h.ms1_m1_frac = ms1_m1f;
                h.ms1_ppm = ms1_ppm;
                h.ms1_area = ms1_area;
                h.ms1_bg_snr = ms1_bsnr;
                h.xic_area = (tot_dem > 0.0) ? tot_dem : tot_raw;
                const double cos_use = is_staggered ? lcos_dem : lcos;
                const double stag_bonus = is_staggered ? (4.0 * stag_sc + 2.0 * stag_tc) : 0.0;
                // Gaussian-weighted MS2 TIC across [w0, w1) and sub-scan RT apex centroid dispersion
                double g_tic = 0.0;
                for (int32_t j = 0; j < W; ++j) g_tic += loc_g[static_cast<size_t>(j)] * scan_tic[static_cast<size_t>(w0 + j)];
                const double lib_ifrac = (g_tic > 1e-12) ? std::clamp(tot_raw / g_tic, 0.0, 1.0) : 0.0;

                // Spectral log-ratio MAD & per-fragment sub-scan RT centroid dispersion
                double lrmad = 3.0;
                frag_cents.clear();
                tmp_vec.clear();
                double fc_num[16], fc_w[16];
                int fc_cnt = 0;
                for (int64_t f = 0; f < nf; ++f) {
                    double ad = (tot_dem > 0.0) ? f_area_dem[static_cast<size_t>(f)] : f_area_raw[static_cast<size_t>(f)];
                    double lf = lib_lin[static_cast<size_t>(f)];
                    if (ad > 0.0 && lf > 1e-6) tmp_vec.push_back(std::log(ad / lf));
                    if (ad > 0.0 && fc_cnt < 16) {
                        double tn = 0.0, td = 0.0;
                        for (int32_t j = 0; j < W; ++j) {
                            double v = base_x[static_cast<size_t>(f * W + j)];
                            if (v > 0.0) { tn += static_cast<double>(w0 + j) * v; td += v; }
                        }
                        if (td > 0.0) {
                            double cm = tn / td;
                            frag_cents.push_back(cm);
                            fc_num[fc_cnt] = cm;
                            fc_w[fc_cnt] = lf;
                            ++fc_cnt;
                        }
                    }
                }
                if (tmp_vec.size() >= 2) {
                    double m_lr = dia_detail::median_inplace(tmp_vec);
                    for (double& v : tmp_vec) v = std::abs(v - m_lr);
                    lrmad = std::min(5.0, 1.4826 * dia_detail::median_inplace(tmp_vec));
                }
                double med_fcent = static_cast<double>(tc);
                double f_rt_disp = 2.0;
                if (fc_cnt >= 2) {
                    med_fcent = dia_detail::median_inplace(frag_cents);
                    double dn = 0.0, dd = 0.0;
                    for (int k = 0; k < fc_cnt; ++k) {
                        dn += fc_w[k] * std::abs(fc_num[k] - med_fcent);
                        dd += fc_w[k];
                    }
                    f_rt_disp = (dd > 0.0) ? std::min(3.0, (dn / dd) / sig) : 2.0;
                }
                double ms1_rt_diff = 2.0;
                if (do_ms1 && ms1_area > 0.0) {
                    double mn = 0.0, md = 0.0;
                    for (int32_t j = 0; j < W; ++j) {
                        double mv = loc_ms1[1][static_cast<size_t>(j)];
                        if (mv > 0.0) { mn += static_cast<double>(w0 + j) * mv; md += mv; }
                    }
                    if (md > 0.0) ms1_rt_diff = std::min(3.0, std::abs((mn / md) - med_fcent) / sig);
                }

                // Evaluate complementary b/y ions & their composite elution chromatogram at this apex tc
                double x_nh = 0.0, x_fr = 0.0, x_nb = 0.0, x_idf = 0.0, x_hs = 0.0, x_sc = 0.0;
                double x_coel = 0.0, x_gauss = 0.0, x_ppm_rms = 1.0, x_ifrac = lib_ifrac;
                if (do_xby && xby_n_extra_theo > 0 && xby_seq_len >= 5) {
                    uint8_t b_ladder[66] = {};
                    uint8_t y_ladder[66] = {};
                    loc_xby_tr.assign(static_cast<size_t>(W), 0.0);
                    int nb_ex = 0, ny_ex = 0, nh_ex = 0, nboth_ex = 0;
                    double sum_sqi = 0.0, x_ppm_sq = 0.0, x_g_area = 0.0;
                    const size_t n_ions = xby_mz.size();
                    for (size_t ii = 0; ii < n_ions; ++ii) {
                        int32_t h0 = xby_hit_off[ii];
                        int32_t h1 = xby_hit_off[ii + 1];
                        const bool is_extra = (xby_is_lib[ii] == 0);
                        bool hit1 = false, hit_p0 = false, hit_p1 = false;
                        float best_i = 0.0f;
                        float best_e = 0.0f;
                        for (int32_t hi = h0; hi < h1; ++hi) {
                            int32_t lt = xby_hit_lt[static_cast<size_t>(hi)];
                            float iv = xby_hit_i[static_cast<size_t>(hi)];
                            if (is_extra && lt >= w0 && lt < w1 && iv > 0.0f) {
                                int32_t j = lt - w0;
                                loc_xby_tr[static_cast<size_t>(j)] += std::sqrt(static_cast<double>(iv));
                                x_g_area += loc_g[static_cast<size_t>(j)] * static_cast<double>(iv);
                            }
                            int32_t dt = std::abs(lt - tc);
                            if (dt <= 2) {
                                if (par[static_cast<size_t>(lt)] == 0) hit_p0 = true; else hit_p1 = true;
                                if (dt <= 1) {
                                    hit1 = true;
                                    if (iv > best_i) {
                                        best_i = iv;
                                        best_e = xby_hit_ppm[static_cast<size_t>(hi)];
                                    }
                                }
                            }
                        }
                        if (hit1) {
                            int16_t num = xby_num[ii];
                            if (num >= 0 && num < 66) {
                                if (xby_type[ii] == 0) b_ladder[num] = 1; else y_ladder[num] = 1;
                            }
                        }
                        if (is_extra) {
                            double po = xby_occ_p[ii];
                            if (hit1) {
                                ++nh_ex;
                                if (xby_type[ii] == 0) ++nb_ex; else ++ny_ex;
                                x_idf += -std::log(po);
                                sum_sqi += std::sqrt(static_cast<double>(best_i));
                                double ne = static_cast<double>(best_e) / ms2_tol_eff;
                                x_ppm_sq += ne * ne;
                            } else {
                                x_idf += 0.1 * std::log(1.0 - po);
                            }
                            if (is_staggered ? (hit_p0 && hit_p1) : hit1) ++nboth_ex;
                        }
                    }
                    int max_b = 0, cur_b = 0, max_y = 0, cur_y = 0;
                    for (int k = 1; k < xby_seq_len && k < 66; ++k) {
                        if (b_ladder[k]) { if (++cur_b > max_b) max_b = cur_b; } else cur_b = 0;
                        if (y_ladder[k]) { if (++cur_y > max_y) max_y = cur_y; } else cur_y = 0;
                    }
                    x_nh = static_cast<double>(nh_ex);
                    x_fr = x_nh / static_cast<double>(xby_n_extra_theo);
                    x_nb = static_cast<double>(nboth_ex);
                    double ref_sq = std::max(1.0, std::sqrt(tot_raw));
                    x_hs = std::lgamma(1.0 + static_cast<double>(nb_ex))
                           + std::lgamma(1.0 + static_cast<double>(ny_ex))
                           + std::log1p(sum_sqi / ref_sq);
                    x_sc = static_cast<double>(max_b + max_y) / static_cast<double>(std::max<int32_t>(1, 2 * (xby_seq_len - 1)));
                    if (x_g_area > 0.0) {
                        x_coel = dia_detail::pearson_corr(loc_xby_tr.data(), base_c, W);
                        x_gauss = dia_detail::pearson_corr(loc_xby_tr.data(), loc_g.data(), W);
                    }
                    if (nh_ex > 0) x_ppm_rms = std::sqrt(x_ppm_sq / static_cast<double>(nh_ex));
                    x_ifrac = (g_tic > 1e-12) ? std::clamp((tot_raw + x_g_area) / g_tic, 0.0, 1.0) : 0.0;
                }
                h.xby_n_hit = x_nh;
                h.xby_frac = x_fr;
                h.xby_n_both = x_nb;
                h.xby_idf_ll = x_idf;
                h.xby_hyperscore = x_hs;
                h.xby_series_cont = x_sc;
                h.xby_coel_p = x_coel;
                h.xby_gauss_corr = x_gauss;
                h.xby_ppm_rms = x_ppm_rms;
                h.xby_int_frac = x_ifrac;
                h.lib_int_frac = lib_ifrac;
                h.lib_log_ratio_mad = lrmad;
                h.frag_rt_disp = f_rt_disp;
                h.ms1_ms2_rt_diff = ms1_rt_diff;
                h.ms1_ms2_area_ratio = std::log1p(ms1_area / std::max(h.xic_area, 1.0));
                h.nnls_frac = 1.0;
                h.nnls_cos = cos_use;
                h.nnls_interf_frac = 0.0;
                h.nnls_r2_gain = cos_use * cos_use;
                h.nnls_n_comp = 0.0;
                h.local_pi = static_cast<int32_t>(pi);
                h.rank_score = idf_dem + 6.0 * cos_use + 4.0 * cp_wmean + 2.0 * gauss_corr
                               + 0.5 * snr + 2.0 * ms1_cos + 2.0 * ms1_ms2 + stag_bonus
                               - 1.5 * f_rt_disp + 0.3 * x_nb + 1.5 * x_sc + 1.5 * std::max(0.0, x_coel);
                for (int64_t f = 0; f < std::min<int64_t>(nf, 8); ++f) {
                    h.frag_areas[f] = (tot_dem > 0.0) ? f_area_dem[static_cast<size_t>(f)] : f_area_raw[static_cast<size_t>(f)];
                }
                out_vec.push_back(h);
            }
        }
    }

    size_t total = 0;
    for (const auto& v : per_prec) total += v.size();
    std::vector<DiaPeakHit> out;
    out.reserve(total);
    for (const auto& v : per_prec) out.insert(out.end(), v.begin(), v.end());

    // Joint chimeric NNLS fragment deconvolution (Lawson-Hanson) over co-eluting fragment-sharing peaks.
    // Strictly blind to target/decoy labels; excludes same pair_id to preserve exact Multi-Knockoff+ symmetry.
    if (run_nnls && prec_pair_id != nullptr && out.size() >= 2) {
        const size_t H = out.size();
        // Estimate chromatographic peak width in minutes from win_rt spacing
        std::vector<double> dts;
        dts.reserve(static_cast<size_t>(std::min<int64_t>(n_win_scans, 512)));
        int64_t dt_step = std::max<int64_t>(1, (n_win_scans - 1) / 512);
        for (int64_t t = 0; t + 1 < n_win_scans; t += dt_step) {
            double dt = static_cast<double>(win_rt[static_cast<size_t>(t + 1)] - win_rt[static_cast<size_t>(t)]);
            if (dt > 0.0) dts.push_back(dt);
        }
        double med_dt = dts.empty() ? 0.05 : dia_detail::median_inplace(dts);
        const double sig_rt_min = std::max(0.02, sig * med_dt);
        const double inv_4sig2 = 0.25 / (sig_rt_min * sig_rt_min);
        const double rt_rad_min = 2.5 * sig_rt_min;

        // Symmetric empirical competitor threshold: med + 1.5 * MAD of rank_score among n_frag_matched >= 3 peaks
        std::vector<double> rscores;
        rscores.reserve(H / 2);
        for (size_t i = 0; i < H; ++i) {
            if (out[i].n_frag_matched >= 3.0) rscores.push_back(out[i].rank_score);
        }
        double comp_thr = -1e30;
        if (rscores.size() >= 20) {
            double med = dia_detail::median_inplace(rscores);
            for (double& v : rscores) v = std::abs(v - med);
            double mad = std::max(1e-3, 1.4826 * dia_detail::median_inplace(rscores));
            comp_thr = med + 1.5 * mad;
        }
        std::vector<int32_t> comp_hits;
        comp_hits.reserve(rscores.size() / 4 + 16);
        for (size_t i = 0; i < H; ++i) {
            if (out[i].n_frag_matched >= 3.0 && out[i].rank_score >= comp_thr && out[i].xic_area > 0.0) {
                comp_hits.push_back(static_cast<int32_t>(i));
            }
        }
        if (!comp_hits.empty()) {
            struct CompFrag { double fmz; int32_t c_pos; uint8_t f_slot; };
            std::vector<CompFrag> cfrags;
            cfrags.reserve(comp_hits.size() * 6);
            for (size_t cp = 0; cp < comp_hits.size(); ++cp) {
                const auto& ch = out[static_cast<size_t>(comp_hits[cp])];
                int64_t fo = frag_offsets[ch.local_pi];
                int64_t nf = std::min<int64_t>(8, frag_offsets[ch.local_pi + 1] - fo);
                for (int64_t f = 0; f < nf; ++f) {
                    if (ch.frag_areas[f] > 0.0) {
                        cfrags.push_back(CompFrag{frag_mz[fo + f], static_cast<int32_t>(cp), static_cast<uint8_t>(f)});
                    }
                }
            }
            std::sort(cfrags.begin(), cfrags.end(), [](const CompFrag& a, const CompFrag& b) {
                if (a.fmz != b.fmz) return a.fmz < b.fmz;
                if (a.c_pos != b.c_pos) return a.c_pos < b.c_pos;
                return a.f_slot < b.f_slot;
            });

            // Write cleaned areas into separate buffer so parallel reads of out[c].frag_areas are race-free!
            std::vector<std::array<double, 8>> clean_areas(H);
            std::vector<uint8_t> has_clean(H, 0);

#ifdef _OPENMP
            #pragma omp parallel num_threads(n_threads > 0 ? n_threads : omp_get_max_threads())
#endif
            {
                std::vector<int32_t> neigh;
                neigh.reserve(32);
                std::vector<double> A, b_vec, x_sol, A_sub, x_sub, y_pos;
                A.reserve(1024); b_vec.reserve(96); x_sol.reserve(16);
                A_sub.reserve(1024); x_sub.reserve(16); y_pos.reserve(16);
                constexpr int MAX_K = 11;
                double lib_norm[MAX_K + 1][8];
                double lib_mz_u[MAX_K + 1][8];
                int nf_u[MAX_K + 1];
                int32_t hit_u[MAX_K + 1];
                double rho[MAX_K + 1][MAX_K + 1];

#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 128)
#endif
                for (int64_t hi = 0; hi < static_cast<int64_t>(H); ++hi) {
                    auto& h = out[static_cast<size_t>(hi)];
                    if (h.xic_area <= 0.0) continue;
                    const int64_t fo_i = frag_offsets[h.local_pi];
                    const int nf_i = static_cast<int>(std::min<int64_t>(8, frag_offsets[h.local_pi + 1] - fo_i));
                    const int32_t pid_i = prec_pair_id[h.local_pi];
                    const double rt_i = static_cast<double>(h.rt_apex);

                    // Find co-eluting competitors sharing >= 1 observed fragment within ms2_tol
                    neigh.clear();
                    for (int f = 0; f < nf_i; ++f) {
                        if (h.frag_areas[f] <= 0.0) continue;
                        double fm = frag_mz[fo_i + f];
                        double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                        auto it = std::lower_bound(cfrags.begin(), cfrags.end(), fm - tol,
                                                   [](const CompFrag& cf, double v) { return cf.fmz < v; });
                        while (it != cfrags.end() && it->fmz <= fm + tol) {
                            int32_t ch_idx = comp_hits[static_cast<size_t>(it->c_pos)];
                            const auto& ch = out[static_cast<size_t>(ch_idx)];
                            if (ch_idx != static_cast<int32_t>(hi) &&
                                prec_pair_id[ch.local_pi] != pid_i &&
                                std::abs(static_cast<double>(ch.rt_apex) - rt_i) <= rt_rad_min) {
                                neigh.push_back(ch_idx);
                            }
                            ++it;
                        }
                    }

                    // Normalize peak i's library linear profile
                    double lsum_i = 0.0;
                    y_pos.clear();
                    for (int f = 0; f < nf_i; ++f) {
                        double lv = std::max(0.0, static_cast<double>(frag_int[fo_i + f]));
                        lib_norm[0][f] = lv;
                        lib_mz_u[0][f] = frag_mz[fo_i + f];
                        lsum_i += lv;
                        if (h.frag_areas[f] > 0.0) y_pos.push_back(h.frag_areas[f]);
                    }
                    if (lsum_i <= 0.0 || y_pos.empty()) continue;
                    for (int f = 0; f < nf_i; ++f) lib_norm[0][f] /= lsum_i;
                    double y_scale = dia_detail::median_inplace(y_pos);

                    if (neigh.empty()) {
                        // Continuous standalone Poisson-weighted R^2 (matches limit as competitor -> 0)
                        double bb = 0.0, ab = 0.0, aa = 0.0;
                        for (int f = 0; f < nf_i; ++f) {
                            double yv = h.frag_areas[f];
                            double wr = 1.0 / std::sqrt(std::max({yv, y_scale * 0.01, 1e-6}));
                            double av = wr * lib_norm[0][f];
                            double bv = wr * yv;
                            bb += bv * bv; ab += av * bv; aa += av * av;
                        }
                        double r2 = (bb > 1e-18 && aa > 1e-18) ? std::clamp((ab * ab) / (aa * bb), 0.0, 1.0) : 0.0;
                        h.nnls_r2_gain = r2;
                        continue;
                    }

                    // Deduplicate and sort competitors deterministically by (-rank_score, prec_idx, peak_rank)
                    std::sort(neigh.begin(), neigh.end());
                    neigh.erase(std::unique(neigh.begin(), neigh.end()), neigh.end());
                    const int n_found = static_cast<int>(neigh.size());
                    std::sort(neigh.begin(), neigh.end(), [&](int32_t a, int32_t b) {
                        const auto& ha = out[static_cast<size_t>(a)];
                        const auto& hb = out[static_cast<size_t>(b)];
                        if (ha.rank_score != hb.rank_score) return ha.rank_score > hb.rank_score;
                        if (ha.prec_idx != hb.prec_idx) return ha.prec_idx < hb.prec_idx;
                        return ha.peak_rank < hb.peak_rank;
                    });
                    const int K = std::min(n_found, MAX_K);
                    const int n_col = 1 + K;
                    hit_u[0] = static_cast<int32_t>(hi);
                    nf_u[0] = nf_i;
                    int m_rows = nf_i;
                    for (int k = 0; k < K; ++k) {
                        int32_t ci = neigh[static_cast<size_t>(k)];
                        hit_u[k + 1] = ci;
                        int64_t fo_c = frag_offsets[out[static_cast<size_t>(ci)].local_pi];
                        int nf_c = static_cast<int>(std::min<int64_t>(8, frag_offsets[out[static_cast<size_t>(ci)].local_pi + 1] - fo_c));
                        nf_u[k + 1] = nf_c;
                        m_rows += nf_c;
                        double ls = 0.0;
                        for (int f = 0; f < nf_c; ++f) {
                            double lv = std::max(0.0, static_cast<double>(frag_int[fo_c + f]));
                            lib_norm[k + 1][f] = lv;
                            lib_mz_u[k + 1][f] = frag_mz[fo_c + f];
                            ls += lv;
                        }
                        if (ls > 0.0) for (int f = 0; f < nf_c; ++f) lib_norm[k + 1][f] /= ls;
                    }
                    for (int a = 0; a < n_col; ++a) {
                        rho[a][a] = 1.0;
                        double ra = static_cast<double>(out[static_cast<size_t>(hit_u[a])].rt_apex);
                        for (int b = a + 1; b < n_col; ++b) {
                            double dr = ra - static_cast<double>(out[static_cast<size_t>(hit_u[b])].rt_apex);
                            double rv = std::exp(-dr * dr * inv_4sig2);
                            rho[a][b] = rv; rho[b][a] = rv;
                        }
                    }

                    A.assign(static_cast<size_t>(m_rows * n_col), 0.0);
                    b_vec.assign(static_cast<size_t>(m_rows), 0.0);
                    int r_cur = 0;
                    double b_norm2 = 0.0;
                    for (int k = 0; k < n_col; ++k) {
                        const auto& hk = out[static_cast<size_t>(hit_u[k])];
                        for (int f = 0; f < nf_u[k]; ++f) {
                            double fm = lib_mz_u[k][f];
                            double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                            double yv = hk.frag_areas[f];
                            double wr = 1.0 / std::sqrt(std::max({yv, y_scale * 0.01, 1e-6}));
                            double bv = wr * yv;
                            b_vec[static_cast<size_t>(r_cur)] = bv;
                            b_norm2 += bv * bv;
                            for (int l = 0; l < n_col; ++l) {
                                if (l == k) {
                                    A[static_cast<size_t>(r_cur * n_col + l)] = wr * lib_norm[k][f];
                                } else {
                                    double sum_l = 0.0;
                                    for (int fl = 0; fl < nf_u[l]; ++fl) {
                                        if (std::abs(lib_mz_u[l][fl] - fm) <= tol) sum_l += lib_norm[l][fl];
                                    }
                                    if (sum_l > 0.0) A[static_cast<size_t>(r_cur * n_col + l)] = wr * rho[k][l] * sum_l;
                                }
                            }
                            ++r_cur;
                        }
                    }
                    if (b_norm2 <= 1e-24) continue;
                    const double b_norm = std::sqrt(b_norm2);
                    const double inv_bn = 1.0 / b_norm;
                    for (double& v : b_vec) v *= inv_bn;
                    // Solve min ||A (x * inv_bn) - (b * inv_bn)||^2
                    bool conv = false;
                    int n_it = 0;
                    nnls_lawson_hanson(A.data(), m_rows, n_col, b_vec.data(), x_sol, conv, n_it);
                    if (!conv) continue;
                    // Solve reduced system without column 0 (competitors only) for exact partial R^2
                    A_sub.resize(static_cast<size_t>(m_rows * K));
                    for (int r = 0; r < m_rows; ++r) {
                        for (int k = 0; k < K; ++k) A_sub[static_cast<size_t>(r * K + k)] = A[static_cast<size_t>(r * n_col + k + 1)];
                    }
                    bool conv_s = false;
                    int n_its = 0;
                    nnls_lawson_hanson(A_sub.data(), m_rows, K, b_vec.data(), x_sub, conv_s, n_its);

                    double bi2 = 0.0, rss_w = 0.0, rss_wo = 0.0;
                    double ab_alone = 0.0, aa_alone = 0.0;
                    for (int r = 0; r < nf_i; ++r) {
                        double bv = b_vec[static_cast<size_t>(r)];
                        double a0 = A[static_cast<size_t>(r * n_col)];
                        bi2 += bv * bv; ab_alone += a0 * bv; aa_alone += a0 * a0;
                        double pw = 0.0, pwo = 0.0;
                        for (int l = 0; l < n_col; ++l) pw += A[static_cast<size_t>(r * n_col + l)] * x_sol[static_cast<size_t>(l)];
                        if (conv_s) {
                            for (int k = 0; k < K; ++k) pwo += A[static_cast<size_t>(r * n_col + k + 1)] * x_sub[static_cast<size_t>(k)];
                        } else {
                            pwo = pw - a0 * x_sol[0];
                        }
                        double rw = bv - pw, rwo = bv - pwo;
                        rss_w += rw * rw; rss_wo += rwo * rwo;
                    }
                    const double a_alone = (aa_alone > 1e-18) ? std::max(0.0, ab_alone / aa_alone) : 0.0;
                    const double r2_gain = (bi2 > 1e-18) ? std::clamp((rss_wo - rss_w) / bi2, 0.0, 1.0) : 0.0;
                    const double nfrac = (a_alone > 1e-12) ? std::clamp(x_sol[0] / a_alone, 0.0, 2.0) : 0.0;

                    // Residual-subtracted clean fragment areas for peak i (un-scale x by b_norm)
                    double sum_orig = 0.0, sum_clean = 0.0, dot_c = 0.0, ln_c = 0.0;
                    std::array<double, 8> yc = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int f = 0; f < nf_i; ++f) {
                        double fm = lib_mz_u[0][f];
                        double tol = std::max(0.0015, fm * ms2_tol_ppm * 1e-6);
                        double yv = h.frag_areas[f];
                        double interf = 0.0;
                        for (int l = 1; l < n_col; ++l) {
                            double xl = x_sol[static_cast<size_t>(l)] * b_norm;
                            if (xl <= 0.0) continue;
                            for (int fl = 0; fl < nf_u[l]; ++fl) {
                                if (std::abs(lib_mz_u[l][fl] - fm) <= tol) interf += rho[0][l] * lib_norm[l][fl] * xl;
                            }
                        }
                        double cv = std::max(0.0, yv - interf);
                        yc[static_cast<size_t>(f)] = cv;
                        sum_orig += yv;
                        sum_clean += cv;
                        double wf = std::sqrt(lib_norm[0][f]);
                        dot_c += wf * std::sqrt(cv);
                        ln_c += lib_norm[0][f];
                    }
                    h.nnls_frac = nfrac;
                    h.nnls_cos = (sum_clean > 0.0 && ln_c > 0.0) ? std::clamp(dot_c / std::sqrt(sum_clean * ln_c), 0.0, 1.0) : 0.0;
                    h.nnls_interf_frac = (sum_orig > 1e-12) ? std::clamp((sum_orig - sum_clean) / sum_orig, 0.0, 1.0) : 0.0;
                    h.nnls_r2_gain = r2_gain;
                    h.nnls_n_comp = std::log1p(static_cast<double>(n_found));
                    if (sum_clean > 0.0) {
                        clean_areas[static_cast<size_t>(hi)] = yc;
                        has_clean[static_cast<size_t>(hi)] = 1;
                    }
                }
            }
            for (size_t i = 0; i < H; ++i) {
                if (has_clean[i]) {
                    for (int f = 0; f < 8; ++f) out[i].frag_areas[f] = clean_areas[i][static_cast<size_t>(f)];
                }
            }
        }
    }

    return out;
}

// Backwards-compatible wrapper building a temporary MS1 index when called standalone.
inline std::vector<DiaPeakHit> score_dia_window(
    const SpectraRun& run,
    const int32_t* win_scans,
    int64_t n_win_scans,
    const int32_t* ms1_scans,
    int64_t n_ms1_scans,
    int64_t n_prec,
    const int32_t* prec_global_idx,
    const double* prec_mz,
    const int32_t* prec_charge,
    const float* rt_lo,
    const float* rt_hi,
    const int64_t* frag_offsets,
    const double* frag_mz,
    const float* frag_int,
    double ms2_tol_ppm,
    double ms2_shift_ppm,
    double ms1_tol_ppm,
    double ms1_shift_ppm,
    double sigma_scans,
    int top_p,
    int n_threads = 0,
    const int8_t* win_parity = nullptr,
    double raw_pick_mix = 0.0
) {
    MzInvertedIndex ms1_idx = build_mz_inverted_index(run, ms1_scans, n_ms1_scans);
    return score_dia_window_indexed(
        run, win_scans, n_win_scans, win_parity, ms1_idx, n_prec,
        prec_global_idx, prec_mz, prec_charge, rt_lo, rt_hi,
        frag_offsets, frag_mz, frag_int,
        ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
        sigma_scans, top_p, n_threads, raw_pick_mix
    );
}


// Deterministic 64-block OpenMP damped Newton-IRLS for L2-regularized logistic regression.
// Reads contiguous X_base (N x d_b) and X_dyn (N x d_d) indirectly via idx (length n_fit) with zero copies.
// Fixed-block reduction in ascending block order guarantees 1t == Nt bit-identical output!
struct IrlsResult {
    std::vector<double> theta; // length d_b + d_d + 1 (last is intercept)
    bool converged = false;
    int n_iter = 0;
};

inline IrlsResult fit_l2_logistic_irls_indexed(
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_fit,
    const float* y,
    const double* mu,
    const double* inv_sd,
    double lam,
    const double* theta0,
    int max_iter = 20,
    int n_threads = 0
) {
    const int64_t d = d_b + d_d;
    const int64_t p = d + 1;
    IrlsResult res;
    res.theta.assign(static_cast<size_t>(p), 0.0);
    if (theta0 != nullptr) {
        for (int64_t j = 0; j < p; ++j) res.theta[static_cast<size_t>(j)] = theta0[j];
    }
    if (n_fit <= 0 || d <= 0) { res.converged = true; return res; }

    const double inv_n = 1.0 / static_cast<double>(n_fit);
    const double reg_w = lam * inv_n;
    constexpr int N_BLK = 64;
    const int64_t pu = static_cast<int64_t>(p);
    const size_t h_sz = static_cast<size_t>(pu * pu);

    std::vector<double> blk_loss(N_BLK, 0.0);
    std::vector<double> blk_g(static_cast<size_t>(N_BLK) * static_cast<size_t>(pu), 0.0);
    std::vector<double> blk_H(static_cast<size_t>(N_BLK) * h_sz, 0.0);
    std::vector<double> g(static_cast<size_t>(pu), 0.0);
    std::vector<double> H(h_sz, 0.0);
    std::vector<double> step(static_cast<size_t>(pu), 0.0);
    std::vector<double> cand(static_cast<size_t>(pu), 0.0);
    std::vector<double> aug(static_cast<size_t>(pu * (pu + 1)), 0.0);

    auto eval_loss = [&](const std::vector<double>& th) -> double {
        double reg_term = 0.0;
        for (int64_t j = 0; j < d; ++j) reg_term += th[static_cast<size_t>(j)] * th[static_cast<size_t>(j)];
        reg_term *= 0.5 * reg_w;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads > 0 ? n_threads : omp_get_max_threads()) schedule(static)
#else
        (void)n_threads;
#endif
        for (int blk = 0; blk < N_BLK; ++blk) {
            int64_t s0 = (n_fit * blk) / N_BLK;
            int64_t s1 = (n_fit * (blk + 1)) / N_BLK;
            double acc = 0.0;
            for (int64_t k = s0; k < s1; ++k) {
                int64_t r = idx[k];
                const float* xb = X_base + r * d_b;
                const float* xd = X_dyn + r * d_d;
                double z = th[static_cast<size_t>(d)];
                for (int64_t j = 0; j < d_b; ++j) {
                    if (inv_sd[j] == 0.0) continue;
                    double v = std::clamp((static_cast<double>(xb[j]) - mu[j]) * inv_sd[j], -10.0, 10.0);
                    z += v * th[static_cast<size_t>(j)];
                }
                for (int64_t j = 0; j < d_d; ++j) {
                    int64_t jj = d_b + j;
                    if (inv_sd[jj] == 0.0) continue;
                    double v = std::clamp((static_cast<double>(xd[j]) - mu[jj]) * inv_sd[jj], -10.0, 10.0);
                    z += v * th[static_cast<size_t>(jj)];
                }
                double sp = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
                acc += sp - static_cast<double>(y[k]) * z;
            }
            blk_loss[static_cast<size_t>(blk)] = acc;
        }
        double tot = 0.0;
        for (int blk = 0; blk < N_BLK; ++blk) tot += blk_loss[static_cast<size_t>(blk)];
        return tot * inv_n + reg_term;
    };

    double loss = eval_loss(res.theta);

    for (int it = 0; it < max_iter; ++it) {
        res.n_iter = it + 1;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads > 0 ? n_threads : omp_get_max_threads()) schedule(static)
#endif
        for (int blk = 0; blk < N_BLK; ++blk) {
            int64_t s0 = (n_fit * blk) / N_BLK;
            int64_t s1 = (n_fit * (blk + 1)) / N_BLK;
            double* lg = blk_g.data() + static_cast<size_t>(blk) * static_cast<size_t>(pu);
            double* lH = blk_H.data() + static_cast<size_t>(blk) * h_sz;
            std::fill(lg, lg + pu, 0.0);
            std::fill(lH, lH + h_sz, 0.0);
            std::vector<double> zv(static_cast<size_t>(pu), 0.0);
            for (int64_t k = s0; k < s1; ++k) {
                int64_t r = idx[k];
                const float* xb = X_base + r * d_b;
                const float* xd = X_dyn + r * d_d;
                double z = res.theta[static_cast<size_t>(d)];
                for (int64_t j = 0; j < d_b; ++j) {
                    double v = (inv_sd[j] != 0.0) ? std::clamp((static_cast<double>(xb[j]) - mu[j]) * inv_sd[j], -10.0, 10.0) : 0.0;
                    zv[static_cast<size_t>(j)] = v;
                    z += v * res.theta[static_cast<size_t>(j)];
                }
                for (int64_t j = 0; j < d_d; ++j) {
                    int64_t jj = d_b + j;
                    double v = (inv_sd[jj] != 0.0) ? std::clamp((static_cast<double>(xd[j]) - mu[jj]) * inv_sd[jj], -10.0, 10.0) : 0.0;
                    zv[static_cast<size_t>(jj)] = v;
                    z += v * res.theta[static_cast<size_t>(jj)];
                }
                zv[static_cast<size_t>(d)] = 1.0;
                double pr;
                if (z >= 0.0) { double e = std::exp(-z); pr = 1.0 / (1.0 + e); }
                else { double e = std::exp(z); pr = e / (1.0 + e); }
                double diff = pr - static_cast<double>(y[k]);
                double w = pr * (1.0 - pr);
                for (int64_t i = 0; i < pu; ++i) lg[i] += diff * zv[static_cast<size_t>(i)];
                if (w > 1e-5) {
                    for (int64_t i = 0; i < pu; ++i) {
                        double wi = w * zv[static_cast<size_t>(i)];
                        if (wi == 0.0) continue;
                        double* hrow = lH + static_cast<size_t>(i * pu);
                        for (int64_t j = i; j < pu; ++j) hrow[j] += wi * zv[static_cast<size_t>(j)];
                    }
                }
            }
        }
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(H.begin(), H.end(), 0.0);
        for (int blk = 0; blk < N_BLK; ++blk) {
            const double* lg = blk_g.data() + static_cast<size_t>(blk) * static_cast<size_t>(pu);
            const double* lH = blk_H.data() + static_cast<size_t>(blk) * h_sz;
            for (int64_t i = 0; i < pu; ++i) g[static_cast<size_t>(i)] += lg[i];
            for (size_t q = 0; q < h_sz; ++q) H[q] += lH[q];
        }
        double gmax = 0.0;
        for (int64_t i = 0; i < d; ++i) {
            g[static_cast<size_t>(i)] = g[static_cast<size_t>(i)] * inv_n + reg_w * res.theta[static_cast<size_t>(i)];
            gmax = std::max(gmax, std::abs(g[static_cast<size_t>(i)]));
        }
        g[static_cast<size_t>(d)] *= inv_n;
        gmax = std::max(gmax, std::abs(g[static_cast<size_t>(d)]));
        if (gmax < 1e-7) { res.converged = true; break; }

        for (int64_t i = 0; i < pu; ++i) {
            for (int64_t j = i; j < pu; ++j) {
                double hv = H[static_cast<size_t>(i * pu + j)] * inv_n;
                H[static_cast<size_t>(i * pu + j)] = hv;
                H[static_cast<size_t>(j * pu + i)] = hv;
            }
            H[static_cast<size_t>(i * pu + i)] += (i < d) ? (inv_sd[i] != 0.0 ? reg_w : 1.0) : 1e-10;
        }
        // Solve H * step = -g with partial pivoting
        auto solve_sys = [&](double damp) -> bool {
            for (int64_t i = 0; i < pu; ++i) {
                for (int64_t j = 0; j < pu; ++j) {
                    aug[static_cast<size_t>(i * (pu + 1) + j)] = H[static_cast<size_t>(i * pu + j)] + (i == j ? damp : 0.0);
                }
                aug[static_cast<size_t>(i * (pu + 1) + pu)] = -g[static_cast<size_t>(i)];
            }
            for (int64_t i = 0; i < pu; ++i) {
                int64_t piv = i;
                double best = std::abs(aug[static_cast<size_t>(i * (pu + 1) + i)]);
                for (int64_t r = i + 1; r < pu; ++r) {
                    double v = std::abs(aug[static_cast<size_t>(r * (pu + 1) + i)]);
                    if (v > best) { best = v; piv = r; }
                }
                if (best <= 1e-30) return false;
                if (piv != i) {
                    for (int64_t c = i; c <= pu; ++c) {
                        std::swap(aug[static_cast<size_t>(i * (pu + 1) + c)], aug[static_cast<size_t>(piv * (pu + 1) + c)]);
                    }
                }
                double diag = aug[static_cast<size_t>(i * (pu + 1) + i)];
                for (int64_t r = i + 1; r < pu; ++r) {
                    double fac = aug[static_cast<size_t>(r * (pu + 1) + i)] / diag;
                    for (int64_t c = i; c <= pu; ++c) {
                        aug[static_cast<size_t>(r * (pu + 1) + c)] -= fac * aug[static_cast<size_t>(i * (pu + 1) + c)];
                    }
                }
            }
            for (int64_t i = pu - 1; i >= 0; --i) {
                double sum = aug[static_cast<size_t>(i * (pu + 1) + pu)];
                for (int64_t c = i + 1; c < pu; ++c) sum -= aug[static_cast<size_t>(i * (pu + 1) + c)] * step[static_cast<size_t>(c)];
                step[static_cast<size_t>(i)] = sum / aug[static_cast<size_t>(i * (pu + 1) + i)];
            }
            return true;
        };
        if (!solve_sys(0.0) && !solve_sys(1e-4) && !solve_sys(1e-2)) break;

        double slope = 0.0;
        for (int64_t i = 0; i < pu; ++i) slope += g[static_cast<size_t>(i)] * step[static_cast<size_t>(i)];
        if (slope >= 0.0) {
            slope = 0.0;
            for (int64_t i = 0; i < pu; ++i) { step[static_cast<size_t>(i)] = -g[static_cast<size_t>(i)]; slope -= g[static_cast<size_t>(i)] * g[static_cast<size_t>(i)]; }
        }
        double alpha = 1.0;
        double new_loss = loss;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (int64_t i = 0; i < pu; ++i) cand[static_cast<size_t>(i)] = res.theta[static_cast<size_t>(i)] + alpha * step[static_cast<size_t>(i)];
            double cl = eval_loss(cand);
            if (cl <= loss + 1e-4 * alpha * slope) {
                res.theta = cand;
                new_loss = cl;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        if (std::abs(loss - new_loss) < 1e-11) { res.converged = true; break; }
        loss = new_loss;
    }
    return res;
}

inline std::vector<double> score_linear_indexed(
    const float* X_base, int64_t d_b,
    const float* X_dyn, int64_t d_d,
    const int32_t* idx, int64_t n_eval,
    const double* mu,
    const double* inv_sd,
    const double* theta,
    int n_threads = 0
) {
    const int64_t d = d_b + d_d;
    std::vector<double> out(static_cast<size_t>(n_eval), 0.0);
    if (n_eval <= 0) return out;
    const double bias = theta[d];
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads > 0 ? n_threads : omp_get_max_threads()) schedule(static)
#else
    (void)n_threads;
#endif
    for (int64_t k = 0; k < n_eval; ++k) {
        int64_t r = idx[k];
        const float* xb = X_base + r * d_b;
        const float* xd = X_dyn + r * d_d;
        double z = bias;
        for (int64_t j = 0; j < d_b; ++j) {
            if (inv_sd[j] == 0.0) continue;
            double v = std::clamp((static_cast<double>(xb[j]) - mu[j]) * inv_sd[j], -10.0, 10.0);
            z += v * theta[j];
        }
        for (int64_t j = 0; j < d_d; ++j) {
            int64_t jj = d_b + j;
            if (inv_sd[jj] == 0.0) continue;
            double v = std::clamp((static_cast<double>(xd[j]) - mu[jj]) * inv_sd[jj], -10.0, 10.0);
            z += v * theta[jj];
        }
        out[static_cast<size_t>(k)] = z;
    }
    return out;
}

// Strictly interior-permutation-invariant RT features per target precursor:
// [20 AA counts, length, log(length), cterm_is_R, charge, irt, irt^2] (26 columns).
inline std::vector<double> compute_pair_rt_features(
    const std::vector<std::string>& seqs,
    const int32_t* charge,
    const double* irt
) {
    static constexpr int8_t AA_LUT[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1, 0,-1, 1, 2, 3, 4, 5, 6, 7,-1, 8, 9,10,11,-1,
        12,13,14,15,16,-1,17,18,-1,19,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    constexpr int D = 26;
    const size_t n = seqs.size();
    std::vector<double> out(n * D, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double* row = out.data() + i * D;
        const std::string& s = seqs[i];
        const size_t L = s.size();
        for (size_t j = 0; j < L; ++j) {
            unsigned char c = static_cast<unsigned char>(s[j]);
            if (c < 128 && AA_LUT[c] >= 0) row[AA_LUT[c]] += 1.0;
        }
        row[20] = static_cast<double>(L);
        row[21] = std::log(static_cast<double>(std::max<size_t>(1, L)));
        row[22] = (L > 0 && s[L - 1] == 'R') ? 1.0 : 0.0;
        row[23] = static_cast<double>(charge[i]);
        double iv = irt[i];
        row[24] = iv;
        row[25] = iv * iv;
    }
    return out;
}

} // namespace cupella
