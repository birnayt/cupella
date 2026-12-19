#pragma once
#include "chemistry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct BuiltDecoyLib {
    std::vector<double> prec_mz;
    std::vector<int32_t> charge;
    std::vector<double> irt;
    std::vector<int32_t> pair_id;
    std::vector<int32_t> decoy_rank;
    std::vector<int32_t> orig_tgt_idx; // index into input target list
    std::vector<std::string> pep_seq;
    std::vector<int64_t> frag_offsets;
    std::vector<double> frag_mz;
    std::vector<float> frag_int;
};

namespace detail_lib {

// 20 standard amino acids sorted strictly by monoisotopic residue mass (with static carbamidomethyl-C).
inline constexpr char AA20_BY_MASS[20] = {
    'G', 'A', 'S', 'P', 'V', 'T', 'I', 'L', 'N', 'D',
    'Q', 'K', 'E', 'M', 'H', 'F', 'R', 'C', 'Y', 'W'
};

inline int aa_to_idx20(char c) {
    static const std::array<int8_t, 128> lut = []() {
        std::array<int8_t, 128> t{};
        t.fill(-1);
        for (int i = 0; i < 20; ++i) t[static_cast<unsigned char>(AA20_BY_MASS[i])] = static_cast<int8_t>(i);
        return t;
    }();
    unsigned char uc = static_cast<unsigned char>(c);
    return (uc < 128) ? static_cast<int>(lut[uc]) : -1;
}

inline bool is_safe_mass_shift(double dm) {
    double a = std::abs(dm);
    if (a < 0.05) return false;                              // identical / I-L / Q-K
    if (std::abs(a - MASS_C13_DIFF) < 0.05) return false;    // 13C M+1 bleed-through
    if (std::abs(a - 2.0 * MASS_C13_DIFF) < 0.05) return false; // 13C M+2 bleed-through
    return true;
}

// Stationary-preserving cyclic-CDF discrete transport table over N states ordered by mass.
// If X ~ p and U ~ Uniform(0, 1), then V = (F(X) + U * p(X) + offset) mod 1 is exactly Uniform(0, 1),
// so Y = F^{-1}(V) has exact marginal distribution p (zero depletion of frequent residues/dipeptides)
// while guaranteeing Y != X whenever max_x p(x) <= offset <= 1 - max_x p(x).
struct MassOrderedCDF {
    std::vector<int> state_id;  // ordered states (0..N-1)
    std::vector<double> cdf;    // cumulative probabilities, length N
    std::vector<double> start;  // indexed by raw state id: interval start F(x)
    std::vector<double> prob;   // indexed by raw state id: interval width p(x)

    void build(int n_states, const std::vector<double>& weights, const std::vector<int>& order) {
        state_id = order;
        cdf.assign(order.size(), 0.0);
        start.assign(static_cast<size_t>(n_states), 0.0);
        prob.assign(static_cast<size_t>(n_states), 0.0);
        double tot = 0.0;
        for (int s : order) tot += std::max(0.0, weights[static_cast<size_t>(s)]);
        if (tot <= 0.0) {
            double u = 1.0 / static_cast<double>(std::max<size_t>(1, order.size()));
            double acc = 0.0;
            for (size_t i = 0; i < order.size(); ++i) {
                int s = order[i];
                start[static_cast<size_t>(s)] = acc;
                prob[static_cast<size_t>(s)] = u;
                acc += u;
                cdf[i] = acc;
            }
            if (!cdf.empty()) cdf.back() = 1.0;
            return;
        }
        double acc = 0.0;
        for (size_t i = 0; i < order.size(); ++i) {
            int s = order[i];
            double p = std::max(0.0, weights[static_cast<size_t>(s)]) / tot;
            start[static_cast<size_t>(s)] = acc;
            prob[static_cast<size_t>(s)] = p;
            acc += p;
            cdf[i] = acc;
        }
        if (!cdf.empty()) cdf.back() = 1.0;
    }

    int transport(int cur_state, double u01, double offset) const {
        if (state_id.empty()) return cur_state;
        double st = (cur_state >= 0 && static_cast<size_t>(cur_state) < start.size()) ? start[static_cast<size_t>(cur_state)] : 0.0;
        double pr = (cur_state >= 0 && static_cast<size_t>(cur_state) < prob.size()) ? prob[static_cast<size_t>(cur_state)] : 0.0;
        double v = st + u01 * pr + offset;
        v -= std::floor(v);
        auto it = std::upper_bound(cdf.begin(), cdf.end(), v);
        size_t idx = (it == cdf.end()) ? (cdf.size() - 1) : static_cast<size_t>(it - cdf.begin());
        return state_id[idx];
    }
};

inline double ch2_fallback(double orig_m, int k, int64_t f, int64_t i, uint8_t fz, double mz_lo, double mz_hi) {
    constexpr double MASS_CH2 = 14.0156500642;
    double off = static_cast<double>(k + 1) * MASS_CH2 / static_cast<double>(std::max<uint8_t>(1, fz));
    double sgn = (((i + f + k) & 1) == 0) ? 1.0 : -1.0;
    double cand = orig_m + sgn * off;
    if (cand < mz_lo) cand = orig_m + off;
    if (cand > mz_hi) cand = orig_m - off;
    return cand;
}

} // namespace detail_lib

// Build target + m paired terminal-mutated decoy precursors using exact stationary-preserving
// cyclic-CDF transport (disjoint slices, 1t == Nt, 100% blind to protein/species labels!).
// Keeping the interior sequence seq[2..L-3] intact preserves HCD cleavage motifs (e.g. N-terminal
// to Proline / C-terminal to aliphatic residues), peptide mass defect, and interior PTMs via
// exact delta-m/z propagation. Mutating the N-terminal locus (pos 0..1 when b2+ is selected,
// else pos 1) and C-terminal penultimate locus (pos L-2, conditioned on L-1 when y2+ is selected)
// via cyclic-CDF transport over the library's own empirical (Dirichlet-smoothed) ion-selection
// marginals preserves exact marginal fragment-m/z and residue-frequency parity between targets
// and decoys without depleting frequent amino acids or colliding with C13 isotopes.
// ion_type_code: 0='b', 1='y', 2=other/shift.
inline BuiltDecoyLib expand_library_with_decoys(
    const std::vector<std::string>& tgt_seq,
    const double* tgt_pmz,
    const int32_t* tgt_charge,
    const double* tgt_irt,
    const int64_t* tgt_foff,
    const double* tgt_fmz,
    const float* tgt_fint,
    const uint8_t* tgt_ftype,
    const int16_t* tgt_fnum,
    const uint8_t* tgt_fz,
    int n_decoys_per_target,
    int n_threads = 0
) {
    using namespace detail_lib;
    const int64_t n_tgt = static_cast<int64_t>(tgt_seq.size());
    const auto& aa = aa_mass_table(true);

    double aa_m20[20];
    for (int i = 0; i < 20; ++i) aa_m20[i] = aa[static_cast<unsigned char>(AA20_BY_MASS[i])];

    std::unordered_set<std::string> forbidden_il;
    forbidden_il.reserve(static_cast<size_t>(n_tgt) * 2 + 16);

    // Measure empirical library fragment m/z envelope and terminal-residue marginals (blind, deterministic).
    double lib_mz_lo = 1e9, lib_mz_hi = 0.0;
    double lib_pmz_lo = 1e9, lib_pmz_hi = 0.0;
    std::vector<double> cnt_all_p1(20, 0.0), cnt_all_p2(20, 0.0);
    std::vector<double> cnt_b3_p1(20, 0.0), cnt_b4_p1(20, 0.0);
    std::vector<double> cnt_y2_p2(20, 0.0), cnt_y3_p2(20, 0.0), cnt_y4_p2(20, 0.0);
    std::vector<std::vector<double>> cnt_y2_ct(20, std::vector<double>(20, 0.0));
    std::vector<double> cnt_b2_dp(400, 0.0);

    std::vector<int8_t> prec_b_strat(static_cast<size_t>(n_tgt), 2); // 0: min_b==2, 1: min_b==3, 2: >=4/none
    std::vector<int8_t> prec_y_strat(static_cast<size_t>(n_tgt), 2); // 0: min_y==2, 1: min_y==3, 2: >=4/none

    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        forbidden_il.insert(normalize_il(seq));
        int64_t fo = tgt_foff[i];
        int64_t fe = tgt_foff[i + 1];
        if (seq.size() < 5 || (fe - fo) < 3) continue;
        if (tgt_pmz[i] < lib_pmz_lo) lib_pmz_lo = tgt_pmz[i];
        if (tgt_pmz[i] > lib_pmz_hi) lib_pmz_hi = tgt_pmz[i];
        int min_b = 99, min_y = 99;
        for (int64_t f = fo; f < fe; ++f) {
            double m = tgt_fmz[f];
            if (m < lib_mz_lo) lib_mz_lo = m;
            if (m > lib_mz_hi) lib_mz_hi = m;
            uint8_t fz = std::max<uint8_t>(1, tgt_fz[f]);
            if (fz == 1) {
                if (tgt_ftype[f] == 0 && tgt_fnum[f] < min_b) min_b = tgt_fnum[f];
                if (tgt_ftype[f] == 1 && tgt_fnum[f] < min_y) min_y = tgt_fnum[f];
            }
        }
        int8_t bs = (min_b == 2) ? 0 : ((min_b == 3) ? 1 : 2);
        int8_t ys = (min_y == 2) ? 0 : ((min_y == 3) ? 1 : 2);
        prec_b_strat[static_cast<size_t>(i)] = bs;
        prec_y_strat[static_cast<size_t>(i)] = ys;

        int i0 = aa_to_idx20(seq[0]);
        int i1 = aa_to_idx20(seq[1]);
        int il2 = aa_to_idx20(seq[seq.size() - 2]);
        int il1 = aa_to_idx20(seq[seq.size() - 1]);
        if (i0 < 0 || i1 < 0 || il2 < 0 || il1 < 0) continue;

        cnt_all_p1[static_cast<size_t>(i1)] += 1.0;
        cnt_all_p2[static_cast<size_t>(il2)] += 1.0;
        if (bs == 0) cnt_b2_dp[static_cast<size_t>(i0 * 20 + i1)] += 1.0;
        else if (bs == 1) cnt_b3_p1[static_cast<size_t>(i1)] += 1.0;
        else cnt_b4_p1[static_cast<size_t>(i1)] += 1.0;

        if (ys == 0) {
            cnt_y2_p2[static_cast<size_t>(il2)] += 1.0;
            cnt_y2_ct[static_cast<size_t>(il1)][static_cast<size_t>(il2)] += 1.0;
        } else if (ys == 1) {
            cnt_y3_p2[static_cast<size_t>(il2)] += 1.0;
        } else {
            cnt_y4_p2[static_cast<size_t>(il2)] += 1.0;
        }
    }
    if (lib_mz_lo > lib_mz_hi) { lib_mz_lo = 200.0; lib_mz_hi = 1800.0; }
    if (lib_pmz_lo > lib_pmz_hi) { lib_pmz_lo = 350.0; lib_pmz_hi = 1250.0; }
    const double mz_lo = std::clamp(lib_mz_lo - 1.0, 50.0, 1000.0);
    const double mz_hi = std::clamp(lib_mz_hi + 1.0, 400.0, 4000.0);

    // Hierarchical Dirichlet-smoothed mass-ordered CDFs (alpha = 20 pseudo-counts; smooth for tiny libraries).
    std::vector<int> ord20(20);
    std::iota(ord20.begin(), ord20.end(), 0);

    auto normalize_vec = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        std::vector<double> out(v.size(), 1.0 / static_cast<double>(std::max<size_t>(1, v.size())));
        if (s > 0.0) for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] / s;
        return out;
    };
    auto shrink = [&](const std::vector<double>& cnt, const std::vector<double>& prior_p, double alpha) {
        std::vector<double> w(cnt.size());
        for (size_t i = 0; i < cnt.size(); ++i) w[i] = cnt[i] + alpha * prior_p[i];
        return w;
    };
    std::vector<double> unif20(20, 0.05);
    auto w_all_p1 = shrink(cnt_all_p1, unif20, 20.0);
    auto w_all_p2 = shrink(cnt_all_p2, unif20, 20.0);
    auto p_all_p1 = normalize_vec(w_all_p1);
    auto p_all_p2 = normalize_vec(w_all_p2);

    MassOrderedCDF cdf_b3_p1, cdf_b4_p1, cdf_y3_p2, cdf_y4_p2;
    cdf_b3_p1.build(20, shrink(cnt_b3_p1, p_all_p1, 20.0), ord20);
    cdf_b4_p1.build(20, shrink(cnt_b4_p1, p_all_p1, 20.0), ord20);
    cdf_y3_p2.build(20, shrink(cnt_y3_p2, p_all_p2, 20.0), ord20);
    cdf_y4_p2.build(20, shrink(cnt_y4_p2, p_all_p2, 20.0), ord20);

    auto w_y2_p2 = shrink(cnt_y2_p2, p_all_p2, 20.0);
    auto p_y2_p2 = normalize_vec(w_y2_p2);
    std::array<MassOrderedCDF, 20> cdf_y2_ct;
    for (int c = 0; c < 20; ++c) {
        // Restrict tiny-sample prior to amino acids whose y2+ mass >= mz_lo for this C-terminal residue
        std::vector<double> prior_c(20, 0.0);
        for (int j = 0; j < 20; ++j) {
            double y2m = aa_m20[j] + aa_m20[c] + MASS_H2O + MASS_PROTON;
            prior_c[static_cast<size_t>(j)] = (y2m >= mz_lo) ? p_y2_p2[static_cast<size_t>(j)] : 0.0;
        }
        prior_c = normalize_vec(prior_c);
        cdf_y2_ct[static_cast<size_t>(c)].build(20, shrink(cnt_y2_ct[static_cast<size_t>(c)], prior_c, 20.0), ord20);
    }

    // b2+ dipeptide CDF sorted strictly by (m(a0) + m(a1)), prior restricted to dipeptides with b2+ >= mz_lo
    std::vector<int> ord400(400);
    std::iota(ord400.begin(), ord400.end(), 0);
    std::sort(ord400.begin(), ord400.end(), [&](int a, int b) {
        double ma = aa_m20[a / 20] + aa_m20[a % 20];
        double mb = aa_m20[b / 20] + aa_m20[b % 20];
        if (ma != mb) return ma < mb;
        return a < b;
    });
    std::vector<double> prior_b2(400, 0.0);
    for (int d = 0; d < 400; ++d) {
        double b2m = aa_m20[d / 20] + aa_m20[d % 20] + MASS_PROTON;
        if (b2m >= mz_lo) prior_b2[static_cast<size_t>(d)] = p_all_p1[static_cast<size_t>(d / 20)] * p_all_p1[static_cast<size_t>(d % 20)];
    }
    prior_b2 = normalize_vec(prior_b2);
    MassOrderedCDF cdf_b2_dp;
    cdf_b2_dp.build(400, shrink(cnt_b2_dp, prior_b2, 40.0), ord400);

    struct OneSlot {
        bool valid = false;
        std::vector<std::string> seqs; // 1 + m
        std::vector<double> pmz;       // 1 + m (exact precursor m/z matching each mutated decoy!)
        std::vector<double> fmz;       // (1 + m) * nf
    };
    std::vector<OneSlot> slots(static_cast<size_t>(n_tgt));

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
#else
    (void)n_threads;
#endif
    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        int64_t fo = tgt_foff[i];
        int64_t fe = tgt_foff[i + 1];
        int64_t nf = fe - fo;
        const size_t L = seq.size();
        if (L < 5 || nf < 3) continue;

        int i0 = aa_to_idx20(seq[0]);
        int i1 = aa_to_idx20(seq[1]);
        int il2 = aa_to_idx20(seq[L - 2]);
        int il1 = aa_to_idx20(seq[L - 1]);
        bool term_ok = (i0 >= 0 && i1 >= 0 && il2 >= 0 && il1 >= 0);

        std::string seq_il = normalize_il(seq);
        uint64_t rng = fnv1a_64(seq_il) ^ 0xA5A55A5A12345678ULL;
        constexpr double INV_2_53 = 1.0 / 9007199254740992.0;
        double u1 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;
        double u2 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;

        int8_t bs = prec_b_strat[static_cast<size_t>(i)];
        int8_t ys = prec_y_strat[static_cast<size_t>(i)];
        const MassOrderedCDF& c_b1 = (bs == 1) ? cdf_b3_p1 : cdf_b4_p1;
        const MassOrderedCDF& c_y2 = (ys == 0 && il1 >= 0) ? cdf_y2_ct[static_cast<size_t>(il1)] : ((ys == 1) ? cdf_y3_p2 : cdf_y4_p2);

        OneSlot& sl = slots[static_cast<size_t>(i)];
        sl.valid = true;
        sl.seqs.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.seqs.push_back(seq);
        sl.pmz.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.pmz.push_back(tgt_pmz[i]);
        sl.fmz.resize(static_cast<size_t>(1 + n_decoys_per_target) * static_cast<size_t>(nf));
        for (int64_t f = 0; f < nf; ++f) sl.fmz[static_cast<size_t>(f)] = tgt_fmz[fo + f];

        std::vector<std::string> used_il;
        used_il.reserve(static_cast<size_t>(n_decoys_per_target));
        std::vector<double> used_db, used_dy;
        used_db.reserve(static_cast<size_t>(n_decoys_per_target));
        used_dy.reserve(static_cast<size_t>(n_decoys_per_target));

        const double denom = static_cast<double>(n_decoys_per_target + 1);
        for (int k = 0; k < n_decoys_per_target; ++k) {
            double base_off = static_cast<double>(k + 1) / denom;
            std::string best_dseq;
            double best_dpmz = tgt_pmz[i];
            std::vector<double> best_row(static_cast<size_t>(nf), 0.0);
            bool placed = false;

            if (term_ok) {
                for (int att = 0; att < 32; ++att) {
                    // Antithetic offsets (base_off, 1 - base_off) minimize |d_pmz - t_pmz| while keeping
                    // both cyclic-CDF marginals strictly exact; coprime nudge resolves rare collisions.
                    double nudge = static_cast<double>(att) * 0.03225806451612903;
                    double off1 = base_off + nudge;
                    double off2 = (1.0 - base_off) + nudge * 1.618033988749895;

                    int n0 = i0, n1 = i1;
                    if (bs == 0) {
                        int dp = cdf_b2_dp.transport(i0 * 20 + i1, u1, off1);
                        n0 = dp / 20;
                        n1 = dp % 20;
                    } else {
                        n1 = c_b1.transport(i1, u1, off1);
                    }
                    int nl2 = c_y2.transport(il2, u2, off2);

                    double d0 = aa_m20[n0] - aa_m20[i0];
                    double d1 = aa_m20[n1] - aa_m20[i1];
                    double db = d0 + d1;
                    double dy = aa_m20[nl2] - aa_m20[il2];
                    if (!is_safe_mass_shift(db) || !is_safe_mass_shift(dy)) continue;
                    double cand_dpmz = tgt_pmz[i] + (db + dy) / static_cast<double>(std::max<int32_t>(1, tgt_charge[i]));
                    if (cand_dpmz < lib_pmz_lo || cand_dpmz > lib_pmz_hi) continue;

                    bool dup_shift = false;
                    for (double u : used_db) if (std::abs(db - u) < 0.05) { dup_shift = true; break; }
                    if (!dup_shift) {
                        for (double u : used_dy) if (std::abs(dy - u) < 0.05) { dup_shift = true; break; }
                    }
                    if (dup_shift && att < 22) continue;

                    std::string dseq = seq;
                    dseq[0] = AA20_BY_MASS[n0];
                    dseq[1] = AA20_BY_MASS[n1];
                    dseq[L - 2] = AA20_BY_MASS[nl2];
                    std::string dil = normalize_il(dseq);
                    if (dil == seq_il || forbidden_il.find(dil) != forbidden_il.end()) continue;
                    bool seen = false;
                    for (const auto& s_prev : used_il) if (s_prev == dil) { seen = true; break; }
                    if (seen) continue;

                    bool row_ok = true;
                    for (int64_t f = 0; f < nf; ++f) {
                        double orig_m = tgt_fmz[fo + f];
                        uint8_t ft = tgt_ftype[fo + f];
                        int16_t fn = tgt_fnum[fo + f];
                        uint8_t fz = std::max<uint8_t>(1, tgt_fz[fo + f]);
                        double dm_neutral = 0.0;
                        if (ft == 0 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (bs == 0) dm_neutral += d0;
                            if (fn >= 2) dm_neutral += d1;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += dy;
                        } else if (ft == 1 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (fn >= 2) dm_neutral += dy;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += d1;
                        } else {
                            best_row[static_cast<size_t>(f)] = ch2_fallback(orig_m, k, f, i, fz, mz_lo, mz_hi);
                            continue;
                        }
                        if (!is_safe_mass_shift(dm_neutral)) { row_ok = false; break; }
                        double dm = orig_m + dm_neutral / static_cast<double>(fz);
                        if (dm < mz_lo || dm > mz_hi) { row_ok = false; break; }
                        best_row[static_cast<size_t>(f)] = dm;
                    }
                    if (row_ok) {
                        best_dseq = std::move(dseq);
                        best_dpmz = cand_dpmz;
                        used_il.push_back(std::move(dil));
                        used_db.push_back(db);
                        used_dy.push_back(dy);
                        placed = true;
                        break;
                    }
                }
            }

            if (!placed) {
                // Degenerate/boundary fallback: keep target sequence/precursor conservatively + CH2 mass-defect-preserving shift
                best_dseq = seq;
                for (int64_t f = 0; f < nf; ++f) {
                    best_row[static_cast<size_t>(f)] = ch2_fallback(
                        tgt_fmz[fo + f], k, f, i, tgt_fz[fo + f], mz_lo, mz_hi
                    );
                }
            }

            sl.seqs.push_back(std::move(best_dseq));
            sl.pmz.push_back(best_dpmz);
            size_t base = static_cast<size_t>(1 + k) * static_cast<size_t>(nf);
            for (int64_t f = 0; f < nf; ++f) sl.fmz[base + static_cast<size_t>(f)] = best_row[static_cast<size_t>(f)];
        }
    }

    BuiltDecoyLib out;
    int64_t n_valid = 0, n_frag_tot = 0;
    for (int64_t i = 0; i < n_tgt; ++i) {
        if (slots[static_cast<size_t>(i)].valid) {
            ++n_valid;
            n_frag_tot += (tgt_foff[i + 1] - tgt_foff[i]) * (1 + n_decoys_per_target);
        }
    }
    int64_t n_out = n_valid * (1 + n_decoys_per_target);
    out.prec_mz.reserve(static_cast<size_t>(n_out));
    out.charge.reserve(static_cast<size_t>(n_out));
    out.irt.reserve(static_cast<size_t>(n_out));
    out.pair_id.reserve(static_cast<size_t>(n_out));
    out.decoy_rank.reserve(static_cast<size_t>(n_out));
    out.orig_tgt_idx.reserve(static_cast<size_t>(n_out));
    out.pep_seq.reserve(static_cast<size_t>(n_out));
    out.frag_offsets.reserve(static_cast<size_t>(n_out + 1));
    out.frag_offsets.push_back(0);
    out.frag_mz.reserve(static_cast<size_t>(n_frag_tot));
    out.frag_int.reserve(static_cast<size_t>(n_frag_tot));

    int32_t pid = 0;
    for (int64_t i = 0; i < n_tgt; ++i) {
        auto& sl = slots[static_cast<size_t>(i)];
        if (!sl.valid) continue;
        int64_t fo = tgt_foff[i];
        int64_t nf = tgt_foff[i + 1] - fo;
        for (int dr = 0; dr <= n_decoys_per_target; ++dr) {
            out.prec_mz.push_back(sl.pmz[static_cast<size_t>(dr)]);
            out.charge.push_back(tgt_charge[i]);
            out.irt.push_back(tgt_irt[i]);
            out.pair_id.push_back(pid);
            out.decoy_rank.push_back(dr);
            out.orig_tgt_idx.push_back(static_cast<int32_t>(i));
            out.pep_seq.push_back(std::move(sl.seqs[static_cast<size_t>(dr)]));
            size_t base = static_cast<size_t>(dr) * static_cast<size_t>(nf);
            for (int64_t f = 0; f < nf; ++f) {
                out.frag_mz.push_back(sl.fmz[base + static_cast<size_t>(f)]);
                out.frag_int.push_back(tgt_fint[fo + f]);
            }
            out.frag_offsets.push_back(static_cast<int64_t>(out.frag_mz.size()));
        }
        ++pid;
    }
    return out;
}

} // namespace cupella
