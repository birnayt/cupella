#pragma once
#include "chemistry.hpp"
#include "dda_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cupella {

struct IsomerScore {
    std::vector<int32_t> sites; // 0-based positions of modification
    double ll_total = 0.0;      // full b/y + neutral loss local-density Poisson LL
    double ll_site_det = 0.0;   // strictly site-determining ions Poisson LL
    int32_t n_det_matched = 0;
    int32_t n_det_total = 0;
    double det_int_sum = 0.0;
};

// Exact Lawson-Hanson NNLS: minimize ||A x - b||_2^2 subject to x >= 0.
// A is row-major (m x n), b has length m. Returns (x, converged, n_iter).
inline void nnls_lawson_hanson(
    const double* A, int m, int n, const double* b,
    std::vector<double>& x, bool& converged, int& n_iter
) {
    x.assign(static_cast<size_t>(n), 0.0);
    converged = true;
    n_iter = 0;
    if (m <= 0 || n <= 0) return;

    std::vector<uint8_t> passive(static_cast<size_t>(n), 0);
    std::vector<double> w(static_cast<size_t>(n), 0.0);
    std::vector<double> resid(static_cast<size_t>(m), 0.0);
    std::vector<double> s(static_cast<size_t>(n), 0.0);
    const int max_iter = std::max(30, 5 * n);
    const double tol = 1e-12;

    auto solve_normal = [&](const std::vector<int>& P, std::vector<double>& sol) -> bool {
        int k = static_cast<int>(P.size());
        if (k == 0) return true;
        // Normal equations G = A_P^T A_P, rhs = A_P^T b, Cholesky/Gaussian elimination with partial pivoting
        std::vector<double> G(static_cast<size_t>(k * (k + 1)), 0.0);
        for (int i = 0; i < k; ++i) {
            int ci = P[static_cast<size_t>(i)];
            double rb = 0.0;
            for (int r = 0; r < m; ++r) rb += A[r * n + ci] * b[r];
            G[static_cast<size_t>(i * (k + 1) + k)] = rb;
            for (int j = i; j < k; ++j) {
                int cj = P[static_cast<size_t>(j)];
                double g = 0.0;
                for (int r = 0; r < m; ++r) g += A[r * n + ci] * A[r * n + cj];
                G[static_cast<size_t>(i * (k + 1) + j)] = g;
                G[static_cast<size_t>(j * (k + 1) + i)] = g;
            }
            G[static_cast<size_t>(i * (k + 1) + i)] += 1e-18;
        }
        for (int i = 0; i < k; ++i) {
            int piv = i;
            double best = std::abs(G[static_cast<size_t>(i * (k + 1) + i)]);
            for (int r = i + 1; r < k; ++r) {
                double v = std::abs(G[static_cast<size_t>(r * (k + 1) + i)]);
                if (v > best) { best = v; piv = r; }
            }
            if (best <= 1e-30) return false;
            if (piv != i) {
                for (int c = i; c <= k; ++c) {
                    std::swap(G[static_cast<size_t>(i * (k + 1) + c)], G[static_cast<size_t>(piv * (k + 1) + c)]);
                }
            }
            double diag = G[static_cast<size_t>(i * (k + 1) + i)];
            for (int r = i + 1; r < k; ++r) {
                double fac = G[static_cast<size_t>(r * (k + 1) + i)] / diag;
                for (int c = i; c <= k; ++c) {
                    G[static_cast<size_t>(r * (k + 1) + c)] -= fac * G[static_cast<size_t>(i * (k + 1) + c)];
                }
            }
        }
        sol.assign(static_cast<size_t>(k), 0.0);
        for (int i = k - 1; i >= 0; --i) {
            double sum = G[static_cast<size_t>(i * (k + 1) + k)];
            for (int c = i + 1; c < k; ++c) sum -= G[static_cast<size_t>(i * (k + 1) + c)] * sol[static_cast<size_t>(c)];
            sol[static_cast<size_t>(i)] = sum / G[static_cast<size_t>(i * (k + 1) + i)];
        }
        return true;
    };

    for (int outer = 0; outer < max_iter; ++outer) {
        ++n_iter;
        for (int r = 0; r < m; ++r) {
            double ax = 0.0;
            for (int c = 0; c < n; ++c) ax += A[r * n + c] * x[static_cast<size_t>(c)];
            resid[static_cast<size_t>(r)] = b[r] - ax;
        }
        int best_j = -1;
        double best_w = tol;
        for (int c = 0; c < n; ++c) {
            if (passive[static_cast<size_t>(c)]) continue;
            double wc = 0.0;
            for (int r = 0; r < m; ++r) wc += A[r * n + c] * resid[static_cast<size_t>(r)];
            w[static_cast<size_t>(c)] = wc;
            if (wc > best_w) { best_w = wc; best_j = c; }
        }
        if (best_j < 0) return; // KKT optimal
        passive[static_cast<size_t>(best_j)] = 1;

        for (int inner = 0; inner < max_iter; ++inner) {
            std::vector<int> P;
            for (int c = 0; c < n; ++c) if (passive[static_cast<size_t>(c)]) P.push_back(c);
            std::vector<double> sp;
            if (!solve_normal(P, sp)) {
                passive[static_cast<size_t>(best_j)] = 0;
                break;
            }
            std::fill(s.begin(), s.end(), 0.0);
            double min_sp = 1.0;
            for (size_t i = 0; i < P.size(); ++i) {
                s[static_cast<size_t>(P[i])] = sp[i];
                if (sp[i] < min_sp) min_sp = sp[i];
            }
            if (min_sp > 0.0) {
                x = s;
                break;
            }
            double alpha = 2.0;
            for (int c : P) {
                if (s[static_cast<size_t>(c)] <= 0.0) {
                    double denom = x[static_cast<size_t>(c)] - s[static_cast<size_t>(c)];
                    if (denom > 0.0) {
                        double a = x[static_cast<size_t>(c)] / denom;
                        if (a < alpha) alpha = a;
                    }
                }
            }
            for (int c : P) {
                x[static_cast<size_t>(c)] += alpha * (s[static_cast<size_t>(c)] - x[static_cast<size_t>(c)]);
                if (x[static_cast<size_t>(c)] <= 1e-15) {
                    x[static_cast<size_t>(c)] = 0.0;
                    passive[static_cast<size_t>(c)] = 0;
                }
            }
        }
    }
    converged = false;
}

// Enumerate and score all k-site positional isomers of a PTM (e.g. phosphorylation) on a spectrum.
inline std::vector<IsomerScore> score_ptm_isomers(
    const SpectraRun& run,
    int32_t spec_idx,
    const std::string& seq,
    const std::vector<int32_t>& candidate_sites,
    int k_mods,
    double mod_mass,
    bool include_nl_h3po4,
    int precursor_charge,
    double frag_tol_ppm,
    double frag_tol_da,
    double frag_shift_ppm,
    double frag_shift_da,
    bool static_carbam_c,
    const std::vector<int32_t>& fixed_var_pos,
    const std::vector<double>& fixed_var_mass
) {
    std::vector<IsomerScore> results;
    if (spec_idx < 0 || spec_idx >= run.n_spectra) return results;
    int S = static_cast<int>(candidate_sites.size());
    if (k_mods <= 0 || k_mods > S || S > 24) return results;
    int64_t lo = run.offsets[static_cast<size_t>(spec_idx)];
    int64_t hi = run.offsets[static_cast<size_t>(spec_idx + 1)];
    if (lo >= hi) return results;

    const auto& aa = aa_mass_table(static_carbam_c);
    const size_t L = seq.size();
    std::vector<double> base_res(L, 0.0);
    for (size_t i = 0; i < L; ++i) base_res[i] = aa[static_cast<unsigned char>(seq[i])];
    for (size_t i = 0; i < fixed_var_pos.size() && i < fixed_var_mass.size(); ++i) {
        if (fixed_var_pos[i] >= 0 && static_cast<size_t>(fixed_var_pos[i]) < L) {
            base_res[static_cast<size_t>(fixed_var_pos[i])] += fixed_var_mass[i];
        }
    }

    // 100-Da local peak density
    constexpr int N_BINS = 40;
    constexpr double BIN_W = 100.0;
    int32_t bin_cnt[N_BINS] = {};
    double max_i = 0.0;
    double mz_lo = run.mz[static_cast<size_t>(lo)];
    double mz_hi = run.mz[static_cast<size_t>(hi - 1)];
    for (int64_t p = lo; p < hi; ++p) {
        double inten = static_cast<double>(run.intensity[static_cast<size_t>(p)]);
        if (inten > max_i) max_i = inten;
        int b = static_cast<int>(run.mz[static_cast<size_t>(p)] / BIN_W);
        if (b >= 0 && b < N_BINS) ++bin_cnt[b];
    }
    if (max_i <= 0.0) return results;

    // Generate all C(S, k) combinations (cap cleanly at k<=3)
    std::vector<std::vector<int32_t>> combos;
    std::vector<int32_t> cur;
    auto rec = [&](auto&& self, int start, int rem) -> void {
        if (rem == 0) { combos.push_back(cur); return; }
        for (int i = start; i <= S - rem; ++i) {
            cur.push_back(candidate_sites[static_cast<size_t>(i)]);
            self(self, i + 1, rem - 1);
            cur.pop_back();
        }
    };
    rec(rec, 0, k_mods);
    const size_t C = combos.size();
    results.resize(C);

    // Site-determining ions for pair of sites span (min_site, max_site)
    int32_t min_s = *std::min_element(candidate_sites.begin(), candidate_sites.end());
    int32_t max_s = *std::max_element(candidate_sites.begin(), candidate_sites.end());
    int max_fz = (precursor_charge >= 3) ? 2 : 1;

    for (size_t ci = 0; ci < C; ++ci) {
        results[ci].sites = combos[ci];
        std::vector<double> pref(L, 0.0);
        std::vector<uint8_t> has_st_pref(L, 0);
        double acc = 0.0;
        uint8_t st = 0;
        for (size_t i = 0; i < L; ++i) {
            acc += base_res[i];
            for (int32_t sp : combos[ci]) {
                if (static_cast<size_t>(sp) == i) {
                    acc += mod_mass;
                    if (seq[i] == 'S' || seq[i] == 'T') ++st;
                }
            }
            pref[i] = acc;
            has_st_pref[i] = st;
        }
        double tot_res = acc;
        double ll_tot = 0.0, ll_det = 0.0, det_i = 0.0;
        int nd_m = 0, nd_t = 0;

        auto eval_ion = [&](double tmz, bool is_det, double weight) {
            if (tmz < mz_lo - 1.0 || tmz > mz_hi + 1.0) return;
            double shifted = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
            double tol = std::max(frag_tol_da, shifted * frag_tol_ppm * 1e-6);
            int b = std::clamp(static_cast<int>(shifted / BIN_W), 0, N_BINS - 1);
            double lam = 2.0 * tol * (static_cast<double>(bin_cnt[b]) + 0.5) / BIN_W;
            double p_hit = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
            if (is_det) ++nd_t;
            int64_t pk = detail::find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, shifted, tol);
            if (pk >= 0) {
                double inten = static_cast<double>(run.intensity[static_cast<size_t>(pk)]);
                double info = -std::log(p_hit);
                // Continuous mass-accuracy Gaussian bonus (bounded)
                double dm = (run.mz[static_cast<size_t>(pk)] - shifted) / tol;
                double contrib = weight * (info - 0.5 * dm * dm + 0.5 * std::log1p(9.0 * inten / max_i));
                ll_tot += contrib;
                if (is_det) { ll_det += contrib; ++nd_m; det_i += inten; }
            } else {
                double miss = weight * std::log(1.0 - p_hit);
                ll_tot += miss;
                if (is_det) ll_det += miss;
            }
        };

        for (int fz = 1; fz <= max_fz; ++fz) {
            double inv_fz = 1.0 / static_cast<double>(fz);
            double zw = (fz == 1) ? 1.0 : 0.7;
            for (size_t cut = 0; cut + 1 < L; ++cut) {
                // b_{cut+1} contains [0..cut], y_{L-1-cut} contains [cut+1..L-1]
                bool is_det = (static_cast<int32_t>(cut) >= min_s && static_cast<int32_t>(cut) < max_s);
                double bm = pref[cut];
                double ym = (tot_res - bm) + MASS_H2O;
                if (cut >= 1) {
                    eval_ion((bm + fz * MASS_PROTON) * inv_fz, is_det, zw);
                    if (include_nl_h3po4 && has_st_pref[cut] > 0) {
                        eval_ion((bm - MASS_H3PO4 + fz * MASS_PROTON) * inv_fz, is_det, 0.6 * zw);
                    }
                }
                eval_ion((ym + fz * MASS_PROTON) * inv_fz, is_det, zw);
                if (include_nl_h3po4 && st > has_st_pref[cut]) {
                    eval_ion((ym - MASS_H3PO4 + fz * MASS_PROTON) * inv_fz, is_det, 0.6 * zw);
                }
            }
        }
        results[ci].ll_total = ll_tot;
        results[ci].ll_site_det = ll_det;
        results[ci].n_det_matched = nd_m;
        results[ci].n_det_total = nd_t;
        results[ci].det_int_sum = det_i;
    }
    return results;
}

// Exact monoisotopic mass of phosphotyrosine immonium ion C8H11NO4P+ (Da)
inline constexpr double MASS_PY_IMMONIUM = 216.042021;

// Active-slot conditional generative fragmentation parameters for 7 physical ion classes:
//   0: NOISE (local 100-Da Poisson background + spectrum-wide peak intensity)
//   1: INTACT_UNMOD (r == 0 intact b/y)
//   2: INTACT_PY    (r >= 1 intact b/y with no labile beta-eliminating pS/pT residue)
//   3: INTACT_PST   (r >= 1 intact b/y containing at least one labile pS/pT residue)
//   4: LOSS_H3PO4   (r >= 1, m = r - 1 neutral loss -H2O mass channel for labile pS/pT)
//   5: LOSS_H2O     (m = r neutral loss -H2O from fragment)
//   6: LOSS_HPO3    (r >= 1, m = r - 1 trace -HPO3 intact loss; also trace pY -HPO3-H2O)
//   7: IMM_PY       (diagnostic pY immonium ion at 216.042021 Da, z=1)
struct PtmFragModel {
    double pi[8] = {0.0, 0.85, 0.85, 0.45, 0.70, 0.45, 0.18, 0.50};
    double mu[8] = {0.0, -1.1, -1.1, -1.7, -1.5, -1.9, -2.4, -2.0};
    double sd[8] = {1.0,  0.7,  0.7,  0.8,  0.8,  0.8,  0.8,  0.8};
};

namespace ptm_detail {

inline double log_norm_pdf(double x, double mu, double sd) {
    constexpr double HALF_LOG_2PI = 0.9189385332046727;
    double z = (x - mu) / sd;
    return -0.5 * z * z - std::log(sd) - HALF_LOG_2PI;
}

inline double logaddexp(double a, double b) {
    if (a == b) return a + 0.6931471805599453;
    double hi = (a > b) ? a : b;
    double lo = (a > b) ? b : a;
    if (!std::isfinite(lo)) return hi;
    return hi + std::log1p(std::exp(lo - hi));
}

inline void spectrum_noise_model(
    const SpectraRun& run, int64_t lo, int64_t hi,
    int32_t bin_cnt[40], double& max_i, double& mu_n, double& sd_n
) {
    constexpr int N_BINS = 40;
    constexpr double BIN_W = 100.0;
    for (int b = 0; b < N_BINS; ++b) bin_cnt[b] = 0;
    max_i = 0.0;
    for (int64_t p = lo; p < hi; ++p) {
        double inten = static_cast<double>(run.intensity[static_cast<size_t>(p)]);
        if (inten > max_i) max_i = inten;
        int b = static_cast<int>(run.mz[static_cast<size_t>(p)] / BIN_W);
        if (b >= 0 && b < N_BINS) ++bin_cnt[b];
    }
    if (max_i <= 0.0) { mu_n = -2.0; sd_n = 0.7; return; }
    const size_t n = static_cast<size_t>(hi - lo);
    std::vector<double> lri;
    lri.reserve(n);
    for (int64_t p = lo; p < hi; ++p) {
        double ri = std::max(1e-6, static_cast<double>(run.intensity[static_cast<size_t>(p)]) / max_i);
        lri.push_back(std::log10(ri));
    }
    size_t mid = n / 2;
    std::nth_element(lri.begin(), lri.begin() + static_cast<std::ptrdiff_t>(mid), lri.end());
    double med = lri[mid];
    if (n % 2 == 0) {
        double lo_max = *std::max_element(lri.begin(), lri.begin() + static_cast<std::ptrdiff_t>(mid));
        med = 0.5 * (med + lo_max);
    }
    for (double& v : lri) v = std::abs(v - med);
    std::nth_element(lri.begin(), lri.begin() + static_cast<std::ptrdiff_t>(mid), lri.end());
    double mad = lri[mid];
    if (n % 2 == 0) {
        double lo_max = *std::max_element(lri.begin(), lri.begin() + static_cast<std::ptrdiff_t>(mid));
        mad = 0.5 * (mad + lo_max);
    }
    mu_n = med;
    sd_n = std::max(0.35, 1.4826 * mad);
}

inline void build_prefix_masses(
    const std::string& seq, bool static_carbam_c,
    const std::vector<int32_t>& fixed_var_pos,
    const std::vector<double>& fixed_var_mass,
    std::vector<double>& pref, double& tot
) {
    const auto& aa = aa_mass_table(static_carbam_c);
    const size_t L = seq.size();
    pref.resize(L);
    double acc = 0.0;
    for (size_t i = 0; i < L; ++i) {
        unsigned char c = static_cast<unsigned char>(seq[i]);
        double rm = (c < 128 && aa[c] > 0.0) ? aa[c] : 0.0;
        for (size_t j = 0; j < fixed_var_pos.size() && j < fixed_var_mass.size(); ++j) {
            if (fixed_var_pos[j] >= 0 && static_cast<size_t>(fixed_var_pos[j]) == i) rm += fixed_var_mass[j];
        }
        acc += rm;
        pref[i] = acc;
    }
    tot = acc;
}

} // namespace ptm_detail

// Estimate run-specific conditional-on-active-slot fragmentation parameters strictly from
// non-site-determining fragment cuts (cut < min_STY and cut >= max_STY) of confident target PSMs.
// Uses weak conjugate Beta / Normal-Inverse-Gamma shrinkage so small runs stay well-behaved.
inline PtmFragModel estimate_ptm_frag_model(
    const SpectraRun& run,
    const std::vector<int32_t>& spec_indices,
    const std::vector<std::string>& seqs,
    const std::vector<int32_t>& charges,
    const std::vector<int32_t>& k_mods_list,
    const std::vector<std::vector<int32_t>>& fixed_var_pos_list,
    const std::vector<std::vector<double>>& fixed_var_mass_list,
    double mod_mass,
    double frag_tol_ppm,
    double frag_tol_da,
    double frag_shift_ppm,
    double frag_shift_da,
    bool static_carbam_c
) {
    PtmFragModel prior;
    constexpr double PRIOR_NU[8] = {0.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 10.0};
    constexpr double PRIOR_K0 = 10.0;
    double hits[8] = {};
    double n_tot[8] = {};
    double sum_x[8] = {};
    double sum_x2[8] = {};
    int64_t cnt_x[8] = {};

    std::vector<double> pref;
    const size_t n_psm = spec_indices.size();
    for (size_t idx = 0; idx < n_psm; ++idx) {
        int32_t sidx = spec_indices[idx];
        if (sidx < 0 || sidx >= run.n_spectra) continue;
        const std::string& seq = seqs[idx];
        int k = k_mods_list[idx];
        if (k <= 0 || seq.size() < 3) continue;
        int32_t min_s = -1, max_s = -1;
        int n_sty = 0;
        bool has_y = false, has_st = false;
        for (size_t i = 0; i < seq.size(); ++i) {
            char c = seq[i];
            if (c == 'S' || c == 'T' || c == 'Y') {
                if (min_s < 0) min_s = static_cast<int32_t>(i);
                max_s = static_cast<int32_t>(i);
                ++n_sty;
                if (c == 'Y') has_y = true;
                else has_st = true;
            }
        }
        if (n_sty < k) continue;
        int64_t lo = run.offsets[static_cast<size_t>(sidx)];
        int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
        if (hi - lo < 10) continue;
        double max_i = 0.0;
        for (int64_t p = lo; p < hi; ++p) {
            double v = static_cast<double>(run.intensity[static_cast<size_t>(p)]);
            if (v > max_i) max_i = v;
        }
        if (max_i <= 0.0) continue;
        double mz_lo = run.mz[static_cast<size_t>(lo)];
        double mz_hi = run.mz[static_cast<size_t>(hi - 1)];

        double tot = 0.0;
        ptm_detail::build_prefix_masses(
            seq, static_carbam_c,
            fixed_var_pos_list[idx], fixed_var_mass_list[idx], pref, tot
        );

        auto probe_slot = [&](const std::pair<double, int>* probes, int np) {
            int64_t pks[4] = {-1, -1, -1, -1};
            bool in_rng[4] = {};
            bool any_hit = false;
            for (int i = 0; i < np; ++i) {
                double tmz = probes[i].first;
                if (tmz < mz_lo + 0.5 || tmz > mz_hi - 0.5) continue;
                in_rng[i] = true;
                double sh = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
                double tol = std::max(frag_tol_da, sh * frag_tol_ppm * 1e-6);
                pks[i] = detail::find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, sh, tol);
                if (pks[i] >= 0) any_hit = true;
            }
            if (!any_hit) return;
            for (int i = 0; i < np; ++i) {
                if (!in_rng[i]) continue;
                int cls = probes[i].second;
                n_tot[cls] += 1.0;
                if (pks[i] >= 0) {
                    hits[cls] += 1.0;
                    double ri = std::max(1e-6, static_cast<double>(run.intensity[static_cast<size_t>(pks[i])]) / max_i);
                    double x = std::log10(ri);
                    sum_x[cls] += x;
                    sum_x2[cls] += x * x;
                    ++cnt_x[cls];
                }
            }
        };

        const size_t L = seq.size();
        int max_fz = (charges[idx] >= 3) ? 2 : 1;
        for (int fz = 1; fz <= max_fz; ++fz) {
            double inv_fz = 1.0 / static_cast<double>(fz);
            double zp = fz * MASS_PROTON;
            for (size_t cut = 0; cut + 1 < L; ++cut) {
                int32_t ci = static_cast<int32_t>(cut);
                if (ci >= min_s && ci < max_s) continue;
                bool b_is_unmod = (ci < min_s);
                double bm = pref[cut];
                double ym = (tot - bm) + MASS_H2O;
                double um = b_is_unmod ? bm : ym;
                double mm = b_is_unmod ? ym : bm;
                if (!b_is_unmod || cut >= 1) {
                    std::pair<double, int> up[2] = {
                        {(um + zp) * inv_fz, 1},
                        {(um - MASS_H2O + zp) * inv_fz, 5}
                    };
                    probe_slot(up, 2);
                }
                if (b_is_unmod || cut >= 1) {
                    if (has_y && !has_st) {
                        std::pair<double, int> mp[3] = {
                            {(mm + k * mod_mass + zp) * inv_fz, 2},
                            {(mm + (k - 1) * mod_mass + zp) * inv_fz, 6},
                            {(mm + (k - 1) * mod_mass - MASS_H2O + zp) * inv_fz, 6}
                        };
                        probe_slot(mp, 3);
                    } else if (has_st && !has_y) {
                        std::pair<double, int> mp[3] = {
                            {(mm + k * mod_mass + zp) * inv_fz, 3},
                            {(mm + (k - 1) * mod_mass - MASS_H2O + zp) * inv_fz, 4},
                            {(mm + (k - 1) * mod_mass + zp) * inv_fz, 6}
                        };
                        probe_slot(mp, 3);
                    }
                }
            }
        }
        if (has_y && !has_st && mz_lo <= MASS_PY_IMMONIUM && MASS_PY_IMMONIUM <= mz_hi) {
            double sh = MASS_PY_IMMONIUM * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
            double tol = std::max(frag_tol_da, sh * frag_tol_ppm * 1e-6);
            int64_t pk = detail::find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, sh, tol);
            n_tot[7] += 1.0;
            if (pk >= 0) {
                hits[7] += 1.0;
                double ri = std::max(1e-6, static_cast<double>(run.intensity[static_cast<size_t>(pk)]) / max_i);
                double x = std::log10(ri);
                sum_x[7] += x;
                sum_x2[7] += x * x;
                ++cnt_x[7];
            }
        }
    }

    PtmFragModel out = prior;
    for (int c = 1; c < 8; ++c) {
        double p0 = prior.pi[c], nu0 = PRIOR_NU[c];
        out.pi[c] = std::clamp((hits[c] + p0 * nu0) / (n_tot[c] + nu0), 1e-3, 1.0 - 1e-3);
        double mu0 = prior.mu[c], sd0 = prior.sd[c];
        if (cnt_x[c] > 0) {
            double nd = static_cast<double>(cnt_x[c]);
            double xm = sum_x[c] / nd;
            double mu = (nd * xm + PRIOR_K0 * mu0) / (nd + PRIOR_K0);
            double ss = std::max(0.0, sum_x2[c] - nd * xm * xm);
            double var = (ss + PRIOR_K0 * sd0 * sd0 + (PRIOR_K0 * nd / (PRIOR_K0 + nd)) * (xm - mu0) * (xm - mu0))
                       / (nd + PRIOR_K0);
            out.mu[c] = mu;
            out.sd[c] = std::sqrt(std::max(0.15, var));
        }
    }
    return out;
}

// Score all k-site positional isomers over a shared active-slot mass-channel universe using
// exact mixture log-Bayes-factors. Treats non-Y candidate sites (including decoy pAla)
// identically in emission parameters so decoy-site FLR calibration remains strictly unbiased.
inline std::vector<IsomerScore> score_ptm_isomers_bayes(
    const SpectraRun& run,
    int32_t spec_idx,
    const std::string& seq,
    const std::vector<int32_t>& candidate_sites,
    int k_mods,
    double mod_mass,
    bool include_nl_h3po4,
    int precursor_charge,
    double frag_tol_ppm,
    double frag_tol_da,
    double frag_shift_ppm,
    double frag_shift_da,
    bool static_carbam_c,
    const std::vector<int32_t>& fixed_var_pos,
    const std::vector<double>& fixed_var_mass,
    const PtmFragModel& model
) {
    std::vector<IsomerScore> results;
    if (spec_idx < 0 || spec_idx >= run.n_spectra) return results;
    int S = static_cast<int>(candidate_sites.size());
    if (k_mods <= 0 || k_mods > S || S > 24 || k_mods > 3) return results;
    int64_t lo = run.offsets[static_cast<size_t>(spec_idx)];
    int64_t hi = run.offsets[static_cast<size_t>(spec_idx + 1)];
    if (lo >= hi) return results;

    std::vector<std::vector<int32_t>> combos;
    std::vector<int32_t> cur;
    auto rec = [&](auto&& self, int start, int rem) -> void {
        if (combos.size() >= 2048) return;
        if (rem == 0) { combos.push_back(cur); return; }
        for (int i = start; i <= S - rem; ++i) {
            cur.push_back(candidate_sites[static_cast<size_t>(i)]);
            self(self, i + 1, rem - 1);
            cur.pop_back();
        }
    };
    rec(rec, 0, k_mods);
    const size_t C = combos.size();
    results.resize(C);
    for (size_t ci = 0; ci < C; ++ci) results[ci].sites = combos[ci];
    if (C <= 1) return results;

    constexpr int N_BINS = 40;
    constexpr double BIN_W = 100.0;
    constexpr double SQRT_2PI = 2.5066282746310002;
    int32_t bin_cnt[N_BINS] = {};
    double max_i = 0.0, mu_n = -2.0, sd_n = 0.7;
    ptm_detail::spectrum_noise_model(run, lo, hi, bin_cnt, max_i, mu_n, sd_n);
    if (max_i <= 0.0) return results;

    double mz_lo = run.mz[static_cast<size_t>(lo)];
    double mz_hi = run.mz[static_cast<size_t>(hi - 1)];
    std::vector<double> pref;
    double tot = 0.0;
    ptm_detail::build_prefix_masses(seq, static_carbam_c, fixed_var_pos, fixed_var_mass, pref, tot);

    struct ChanProbe {
        bool valid = false;
        int64_t pk = -1;
        double inten = 0.0;
        double llr[8] = {};
    };
    auto probe_channel = [&](double tmz, double fz_w) -> ChanProbe {
        ChanProbe cp{};
        if (tmz < mz_lo - 0.5 || tmz > mz_hi + 0.5) return cp;
        cp.valid = true;
        double sh = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da;
        double tol = std::max(frag_tol_da, sh * frag_tol_ppm * 1e-6);
        int b = std::clamp(static_cast<int>(sh / BIN_W), 0, N_BINS - 1);
        double lam = 2.0 * tol * (static_cast<double>(bin_cnt[b]) + 0.5) / BIN_W;
        double p_n = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.99);
        int64_t pk = detail::find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, sh, tol);
        cp.pk = pk;
        if (pk < 0) {
            double lp0 = std::log(1.0 - p_n);
            for (int c = 1; c < 8; ++c) {
                cp.llr[c] = fz_w * (std::log(std::max(1e-6, 1.0 - model.pi[c])) - lp0);
            }
        } else {
            double inten = static_cast<double>(run.intensity[static_cast<size_t>(pk)]);
            cp.inten = inten;
            double x = std::log10(std::max(1e-6, inten / max_i));
            double sig_m = std::max(1e-6, tol * 0.25);
            double dm = run.mz[static_cast<size_t>(pk)] - sh;
            double z_m = dm / sig_m;
            double log_gr = std::log(2.0 * tol / (SQRT_2PI * sig_m)) - 0.5 * std::min(16.0, z_m * z_m);
            double ln_n = ptm_detail::log_norm_pdf(x, mu_n, sd_n);
            for (int c = 1; c < 8; ++c) {
                double log_bf = std::log(std::max(1e-6, model.pi[c]) / p_n)
                              + (ptm_detail::log_norm_pdf(x, model.mu[c], model.sd[c]) - ln_n)
                              + log_gr;
                cp.llr[c] = fz_w * ptm_detail::logaddexp(std::log(std::max(1e-6, 1.0 - model.pi[c])), log_bf);
            }
        }
        return cp;
    };

    // Diagnostic pY immonium ion (216.042021 Da) when candidate set spans both Y and non-Y
    if (include_nl_h3po4) {
        bool any_y = false, any_nony = false;
        for (int32_t s : candidate_sites) {
            if (seq[static_cast<size_t>(s)] == 'Y') any_y = true;
            else any_nony = true;
        }
        if (any_y && any_nony) {
            ChanProbe imm = probe_channel(MASS_PY_IMMONIUM, 1.0);
            if (imm.valid) {
                for (size_t ci = 0; ci < C; ++ci) {
                    bool cy = false;
                    for (int32_t s : combos[ci]) {
                        if (seq[static_cast<size_t>(s)] == 'Y') { cy = true; break; }
                    }
                    if (cy) {
                        results[ci].ll_site_det += imm.llr[7];
                        results[ci].ll_total += imm.llr[7];
                        ++results[ci].n_det_total;
                        if (imm.pk >= 0) {
                            ++results[ci].n_det_matched;
                            results[ci].det_int_sum += imm.inten;
                        }
                    }
                }
            }
        }
    }

    const size_t L = seq.size();
    int max_fz = (precursor_charge >= 4) ? 3 : ((precursor_charge >= 3) ? 2 : 1);
    std::vector<int> r_tot(C, 0);
    std::vector<uint8_t> has_st(C, 0);

    for (int fz = 1; fz <= max_fz; ++fz) {
        double fz_w = (fz == 1) ? 1.0 : ((fz == 2) ? 0.7 : 0.5);
        double inv_fz = 1.0 / static_cast<double>(fz);
        double zp = fz * MASS_PROTON;
        for (size_t cut = 0; cut + 1 < L; ++cut) {
            for (int is_b = 1; is_b >= 0; --is_b) {
                if (is_b && cut == 0) continue;
                bool differs = false;
                for (size_t ci = 0; ci < C; ++ci) {
                    int rt = 0;
                    uint8_t st = 0;
                    for (int32_t s : combos[ci]) {
                        size_t su = static_cast<size_t>(s);
                        if ((is_b && su <= cut) || (!is_b && su > cut)) {
                            ++rt;
                            // Non-Y sites (S, T, and decoy A) share identical labile emission class
                            if (include_nl_h3po4 && seq[su] != 'Y') st = 1;
                        }
                    }
                    r_tot[ci] = rt;
                    has_st[ci] = st;
                    if (ci > 0 && (rt != r_tot[0] || st != has_st[0])) differs = true;
                }
                if (!differs) continue;

                double bm = is_b ? pref[cut] : ((tot - pref[cut]) + MASS_H2O);
                ChanProbe int_cp[4];
                ChanProbe nl_cp[4];
                bool any_hit = false;
                for (int m = 0; m <= k_mods; ++m) {
                    int_cp[m] = probe_channel((bm + m * mod_mass + zp) * inv_fz, fz_w);
                    if (int_cp[m].pk >= 0) any_hit = true;
                    nl_cp[m] = probe_channel((bm + m * mod_mass - MASS_H2O + zp) * inv_fz, fz_w);
                    if (nl_cp[m].pk >= 0) any_hit = true;
                }
                if (!any_hit) continue;

                for (int m = 0; m <= k_mods; ++m) {
                    if (int_cp[m].valid) {
                        for (size_t ci = 0; ci < C; ++ci) {
                            int rt = r_tot[ci];
                            int cls = 0;
                            if (m == rt) {
                                cls = (rt == 0) ? 1 : (has_st[ci] ? 3 : 2);
                            } else if (include_nl_h3po4 && rt >= 1 && m == rt - 1) {
                                cls = 6;
                            }
                            if (cls != 0) {
                                results[ci].ll_site_det += int_cp[m].llr[cls];
                                results[ci].ll_total += int_cp[m].llr[cls];
                                if (cls <= 3) {
                                    ++results[ci].n_det_total;
                                    if (int_cp[m].pk >= 0) {
                                        ++results[ci].n_det_matched;
                                        results[ci].det_int_sum += int_cp[m].inten;
                                    }
                                }
                            }
                        }
                    }
                    if (nl_cp[m].valid) {
                        for (size_t ci = 0; ci < C; ++ci) {
                            int rt = r_tot[ci];
                            int cls = 0;
                            if (include_nl_h3po4 && rt >= 1 && m == rt - 1) {
                                cls = has_st[ci] ? 4 : 6;
                            } else if (m == rt) {
                                cls = 5;
                            }
                            if (cls != 0) {
                                results[ci].ll_site_det += nl_cp[m].llr[cls];
                                results[ci].ll_total += nl_cp[m].llr[cls];
                                if (cls == 4) {
                                    ++results[ci].n_det_total;
                                    if (nl_cp[m].pk >= 0) {
                                        ++results[ci].n_det_matched;
                                        results[ci].det_int_sum += nl_cp[m].inten;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return results;
}

} // namespace cupella
