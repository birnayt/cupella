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
    if (a < 0.05) return false;                                // identical / I-L / Q-K
    if (std::abs(a - MASS_C13_DIFF) < 0.05) return false;      // 13C M+1 bleed-through
    if (std::abs(a - 2.0 * MASS_C13_DIFF) < 0.05) return false; // 13C M+2 bleed-through
    return true;
}

// Stationary-preserving cyclic-CDF discrete transport table over 20 states ordered by mass.
// If X ~ p and U ~ Uniform(0, 1), then V = (F(X) + U * p(X) + offset) mod 1 is exactly Uniform(0, 1),
// so Y = F^{-1}(V) has exact marginal distribution p (zero depletion of frequent residues)
// while guaranteeing Y != X whenever max_x p(x) <= offset <= 1 - max_x p(x).
struct MassOrderedCDF20 {
    std::array<double, 20> cdf{};
    std::array<double, 20> start{};
    std::array<double, 20> prob{};

    void build(const std::array<double, 20>& weights) {
        double tot = 0.0;
        for (int i = 0; i < 20; ++i) tot += std::max(0.0, weights[static_cast<size_t>(i)]);
        double acc = 0.0;
        for (int i = 0; i < 20; ++i) {
            double p = (tot > 0.0) ? (std::max(0.0, weights[static_cast<size_t>(i)]) / tot) : 0.05;
            start[static_cast<size_t>(i)] = acc;
            prob[static_cast<size_t>(i)] = p;
            acc += p;
            cdf[static_cast<size_t>(i)] = acc;
        }
        cdf[19] = 1.0;
    }

    int transport(int cur_state, double u01, double offset) const {
        double st = (cur_state >= 0 && cur_state < 20) ? start[static_cast<size_t>(cur_state)] : 0.0;
        double pr = (cur_state >= 0 && cur_state < 20) ? prob[static_cast<size_t>(cur_state)] : 0.0;
        double v = st + u01 * pr + offset;
        v -= std::floor(v);
        auto it = std::upper_bound(cdf.begin(), cdf.end(), v);
        return (it == cdf.end()) ? 19 : static_cast<int>(it - cdf.begin());
    }
};

// Solve a small dense linear system A * x = b (N x N) via Gaussian elimination with partial pivoting.
template <int N>
inline bool solve_linear_dense(std::array<std::array<double, N + 1>, N>& aug, std::array<double, N>& x) {
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(aug[static_cast<size_t>(col)][static_cast<size_t>(col)]);
        for (int r = col + 1; r < N; ++r) {
            double v = std::abs(aug[static_cast<size_t>(r)][static_cast<size_t>(col)]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-12)) return false;
        if (piv != col) std::swap(aug[static_cast<size_t>(piv)], aug[static_cast<size_t>(col)]);
        const double inv_p = 1.0 / aug[static_cast<size_t>(col)][static_cast<size_t>(col)];
        for (int c = col; c <= N; ++c) aug[static_cast<size_t>(col)][static_cast<size_t>(c)] *= inv_p;
        for (int r = col + 1; r < N; ++r) {
            const double f = aug[static_cast<size_t>(r)][static_cast<size_t>(col)];
            if (f == 0.0) continue;
            for (int c = col; c <= N; ++c) {
                aug[static_cast<size_t>(r)][static_cast<size_t>(c)] -= f * aug[static_cast<size_t>(col)][static_cast<size_t>(c)];
            }
        }
    }
    for (int r = N - 1; r >= 0; --r) {
        double s = aug[static_cast<size_t>(r)][static_cast<size_t>(N)];
        for (int c = r + 1; c < N; ++c) s -= aug[static_cast<size_t>(r)][static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
        x[static_cast<size_t>(r)] = s;
    }
    return true;
}

// Fit a blind, length-aware 41-parameter Ridge model (20 AA counts + 20 AA counts/L + intercept)
// from library target sequences to library iRT (single-threaded for bit-identical 1t == Nt parity).
// Used solely to propagate the differential iRT shift across the two mutated terminal loci so that
// each decoy's (precursor_mz, iRT, fragment_mz) stays mutually consistent with its mutated sequence.
inline void fit_blind_aa_irt_weights(
    const std::vector<std::string>& tgt_seq,
    const double* tgt_irt,
    const int64_t* tgt_foff,
    double irt_lo,
    double irt_hi,
    std::array<double, 20>& w_irt,
    std::array<double, 20>& w_irt_invL
) {
    w_irt.fill(0.0);
    w_irt_invL.fill(0.0);
    if (!std::isfinite(irt_lo) || !std::isfinite(irt_hi) || (irt_hi - irt_lo) < 1e-6) return;

    const int64_t n_tgt = static_cast<int64_t>(tgt_seq.size());
    const int64_t step = std::max<int64_t>(1, n_tgt / 120000);
    std::array<std::array<double, 42>, 41> aug{};
    for (auto& row : aug) row.fill(0.0);

    int64_t n_fit = 0;
    std::array<double, 20> cnt{};
    std::array<int, 20> active{};
    for (int64_t i = 0; i < n_tgt; i += step) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        if (seq.size() < 5 || (tgt_foff[i + 1] - tgt_foff[i]) < 3) continue;
        const double y = tgt_irt[i];
        if (!std::isfinite(y)) continue;
        const double invL = 1.0 / static_cast<double>(seq.size());
        cnt.fill(0.0);
        int n_act = 0;
        for (char c : seq) {
            int j = aa_to_idx20(c);
            if (j < 0) continue;
            if (cnt[static_cast<size_t>(j)] == 0.0) active[static_cast<size_t>(n_act++)] = j;
            cnt[static_cast<size_t>(j)] += 1.0;
        }
        std::sort(active.begin(), active.begin() + n_act);
        for (int a = 0; a < n_act; ++a) {
            const int ja = active[static_cast<size_t>(a)];
            const double ca = cnt[static_cast<size_t>(ja)];
            const double caL = ca * invL;
            aug[static_cast<size_t>(ja)][40] += ca;
            aug[static_cast<size_t>(20 + ja)][40] += caL;
            aug[static_cast<size_t>(ja)][41] += ca * y;
            aug[static_cast<size_t>(20 + ja)][41] += caL * y;
            for (int b = a; b < n_act; ++b) {
                const int jb = active[static_cast<size_t>(b)];
                const double cb = cnt[static_cast<size_t>(jb)];
                const double cc = ca * cb;
                const double ccL = cc * invL;
                const double ccL2 = ccL * invL;
                aug[static_cast<size_t>(ja)][static_cast<size_t>(jb)] += cc;
                aug[static_cast<size_t>(ja)][static_cast<size_t>(20 + jb)] += ccL;
                if (ja != jb) {
                    aug[static_cast<size_t>(jb)][static_cast<size_t>(20 + ja)] += ccL;
                }
                aug[static_cast<size_t>(20 + ja)][static_cast<size_t>(20 + jb)] += ccL2;
            }
        }
        aug[40][40] += 1.0;
        aug[40][41] += y;
        ++n_fit;
    }
    if (n_fit < 50) return;

    // Symmetrize upper triangle into lower triangle and add scale-invariant Ridge penalty
    for (int r = 0; r < 41; ++r) {
        for (int c = r + 1; c < 41; ++c) {
            aug[static_cast<size_t>(c)][static_cast<size_t>(r)] = aug[static_cast<size_t>(r)][static_cast<size_t>(c)];
        }
    }
    const double lam = std::max(1.0, 1e-4 * static_cast<double>(n_fit));
    for (int j = 0; j < 40; ++j) aug[static_cast<size_t>(j)][static_cast<size_t>(j)] += lam;
    aug[40][40] += 1e-9;

    std::array<double, 41> sol{};
    if (!solve_linear_dense<41>(aug, sol)) return;
    for (int j = 0; j < 20; ++j) {
        if (!std::isfinite(sol[static_cast<size_t>(j)]) || !std::isfinite(sol[static_cast<size_t>(20 + j)])) {
            w_irt.fill(0.0);
            w_irt_invL.fill(0.0);
            return;
        }
        w_irt[static_cast<size_t>(j)] = sol[static_cast<size_t>(j)];
        w_irt_invL[static_cast<size_t>(j)] = sol[static_cast<size_t>(20 + j)];
    }
}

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
// mass-ordered cyclic-CDF transport at positions 1 and L-2 (disjoint slices, 1t == Nt, 100% blind
// to protein/species labels). Keeping pos 0, interior seq[2..L-3], and pos L-1 intact shifts every
// b2..b_{L-1} and y2..y_{L-1} ion while preserving N-terminal identity, tryptic C-terminus,
// HCD cleavage motifs, and peptide mass defect via exact delta-m/z propagation.
// Each decoy's precursor m/z matches its mutated sequence and its iRT is shifted by the blind
// length-aware differential AA-composition model so (precursor_mz, iRT, fragment_mz) stays jointly
// consistent across targets and decoys.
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

    // Measure empirical library m/z, iRT, and terminal-residue marginals at pos 1 and pos L-2.
    // Smooth with a uniform Dirichlet prior (alpha = 200 total, 10 per AA) for tiny libraries.
    double lib_mz_lo = 1e9, lib_mz_hi = 0.0;
    double lib_pmz_lo = 1e9, lib_pmz_hi = 0.0;
    double lib_irt_lo = 1e9, lib_irt_hi = -1e9;
    std::array<double, 20> cnt_p1{}, cnt_p2{};
    cnt_p1.fill(10.0);
    cnt_p2.fill(10.0);

    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        forbidden_il.insert(normalize_il(seq));
        int64_t fo = tgt_foff[i];
        int64_t fe = tgt_foff[i + 1];
        if (seq.size() < 5 || (fe - fo) < 3) continue;
        if (tgt_pmz[i] < lib_pmz_lo) lib_pmz_lo = tgt_pmz[i];
        if (tgt_pmz[i] > lib_pmz_hi) lib_pmz_hi = tgt_pmz[i];
        if (std::isfinite(tgt_irt[i])) {
            if (tgt_irt[i] < lib_irt_lo) lib_irt_lo = tgt_irt[i];
            if (tgt_irt[i] > lib_irt_hi) lib_irt_hi = tgt_irt[i];
        }
        for (int64_t f = fo; f < fe; ++f) {
            double m = tgt_fmz[f];
            if (m < lib_mz_lo) lib_mz_lo = m;
            if (m > lib_mz_hi) lib_mz_hi = m;
        }
        int i1 = aa_to_idx20(seq[1]);
        int il2 = aa_to_idx20(seq[seq.size() - 2]);
        if (i1 >= 0) cnt_p1[static_cast<size_t>(i1)] += 1.0;
        if (il2 >= 0) cnt_p2[static_cast<size_t>(il2)] += 1.0;
    }
    if (lib_mz_lo > lib_mz_hi) { lib_mz_lo = 200.0; lib_mz_hi = 1800.0; }
    if (lib_pmz_lo > lib_pmz_hi) { lib_pmz_lo = 350.0; lib_pmz_hi = 1250.0; }
    if (lib_irt_lo > lib_irt_hi) { lib_irt_lo = 0.0; lib_irt_hi = 0.0; }
    const double mz_lo = std::clamp(lib_mz_lo - 1.0, 50.0, 1000.0);
    const double mz_hi = std::clamp(lib_mz_hi + 1.0, 400.0, 4000.0);

    MassOrderedCDF20 cdf_p1, cdf_p2;
    cdf_p1.build(cnt_p1);
    cdf_p2.build(cnt_p2);

    std::array<double, 20> w_irt{}, w_irt_invL{};
    fit_blind_aa_irt_weights(tgt_seq, tgt_irt, tgt_foff, lib_irt_lo, lib_irt_hi, w_irt, w_irt_invL);

    struct OneSlot {
        bool valid = false;
        std::vector<std::string> seqs; // 1 + m
        std::vector<double> pmz;       // 1 + m (exact precursor m/z matching each mutated decoy)
        std::vector<double> irt;       // 1 + m (differentially adjusted iRT matching each mutated decoy)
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

        const int i1 = aa_to_idx20(seq[1]);
        const int il2 = aa_to_idx20(seq[L - 2]);
        const bool term_ok = (i1 >= 0 && il2 >= 0);
        const double invL = 1.0 / static_cast<double>(L);

        std::string seq_il = normalize_il(seq);
        uint64_t rng = fnv1a_64(seq_il) ^ 0xA5A55A5A12345678ULL;
        constexpr double INV_2_53 = 1.0 / 9007199254740992.0;
        const double u1 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;
        const double u2 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;

        OneSlot& sl = slots[static_cast<size_t>(i)];
        sl.valid = true;
        sl.seqs.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.seqs.push_back(seq);
        sl.pmz.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.pmz.push_back(tgt_pmz[i]);
        sl.irt.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.irt.push_back(tgt_irt[i]);
        sl.fmz.resize(static_cast<size_t>(1 + n_decoys_per_target) * static_cast<size_t>(nf));
        for (int64_t f = 0; f < nf; ++f) sl.fmz[static_cast<size_t>(f)] = tgt_fmz[fo + f];

        std::vector<std::string> used_il;
        used_il.reserve(static_cast<size_t>(n_decoys_per_target));
        std::vector<double> used_db, used_dy;
        used_db.reserve(static_cast<size_t>(n_decoys_per_target));
        used_dy.reserve(static_cast<size_t>(n_decoys_per_target));

        const double denom = static_cast<double>(n_decoys_per_target + 1);
        for (int k = 0; k < n_decoys_per_target; ++k) {
            const double base_off = static_cast<double>(k + 1) / denom;
            std::string best_dseq;
            double best_dpmz = tgt_pmz[i];
            double best_dirt = tgt_irt[i];
            std::vector<double> best_row(static_cast<size_t>(nf), 0.0);
            bool placed = false;

            if (term_ok) {
                for (int att = 0; att < 40; ++att) {
                    // Antithetic offsets (base_off, 1 - base_off) minimize |d_pmz - t_pmz| while keeping
                    // both cyclic-CDF marginals strictly exact; coprime nudge resolves rare collisions.
                    const double nudge = static_cast<double>(att) * 0.03225806451612903;
                    const double off1 = base_off + nudge;
                    const double off2 = (1.0 - base_off) + nudge * 1.618033988749895;

                    const int n1 = cdf_p1.transport(i1, u1, off1);
                    const int nl2 = cdf_p2.transport(il2, u2, off2);

                    const double db = aa_m20[n1] - aa_m20[i1];
                    const double dy = aa_m20[nl2] - aa_m20[il2];
                    if (!is_safe_mass_shift(db) || !is_safe_mass_shift(dy)) continue;
                    const double cand_dpmz = tgt_pmz[i] + (db + dy) / static_cast<double>(std::max<int32_t>(1, tgt_charge[i]));
                    if (cand_dpmz < lib_pmz_lo || cand_dpmz > lib_pmz_hi) continue;

                    bool dup_shift = false;
                    for (double u : used_db) if (std::abs(db - u) < 0.05) { dup_shift = true; break; }
                    if (!dup_shift) {
                        for (double u : used_dy) if (std::abs(dy - u) < 0.05) { dup_shift = true; break; }
                    }
                    if (dup_shift && att < 24) continue;

                    std::string dseq = seq;
                    dseq[1] = AA20_BY_MASS[n1];
                    dseq[L - 2] = AA20_BY_MASS[nl2];
                    std::string dil = normalize_il(dseq);
                    if (dil == seq_il || forbidden_il.find(dil) != forbidden_il.end()) continue;
                    bool seen = false;
                    for (const auto& s_prev : used_il) if (s_prev == dil) { seen = true; break; }
                    if (seen) continue;

                    bool row_ok = true;
                    for (int64_t f = 0; f < nf; ++f) {
                        const double orig_m = tgt_fmz[fo + f];
                        const uint8_t ft = tgt_ftype[fo + f];
                        const int16_t fn = tgt_fnum[fo + f];
                        const uint8_t fz = std::max<uint8_t>(1, tgt_fz[fo + f]);
                        double dm_neutral = 0.0;
                        if (ft == 0 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (fn >= 2) dm_neutral += db;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += dy;
                        } else if (ft == 1 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (fn >= 2) dm_neutral += dy;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += db;
                        } else {
                            best_row[static_cast<size_t>(f)] = ch2_fallback(orig_m, k, f, i, fz, mz_lo, mz_hi);
                            continue;
                        }
                        if (!is_safe_mass_shift(dm_neutral)) { row_ok = false; break; }
                        const double dm = orig_m + dm_neutral / static_cast<double>(fz);
                        if (dm < mz_lo || dm > mz_hi) { row_ok = false; break; }
                        best_row[static_cast<size_t>(f)] = dm;
                    }
                    if (row_ok) {
                        const double d_irt =
                            ((w_irt[static_cast<size_t>(n1)] - w_irt[static_cast<size_t>(i1)]) +
                             (w_irt_invL[static_cast<size_t>(n1)] - w_irt_invL[static_cast<size_t>(i1)]) * invL) +
                            ((w_irt[static_cast<size_t>(nl2)] - w_irt[static_cast<size_t>(il2)]) +
                             (w_irt_invL[static_cast<size_t>(nl2)] - w_irt_invL[static_cast<size_t>(il2)]) * invL);
                        best_dseq = std::move(dseq);
                        best_dpmz = cand_dpmz;
                        best_dirt = std::isfinite(tgt_irt[i])
                            ? std::clamp(tgt_irt[i] + d_irt, lib_irt_lo, lib_irt_hi)
                            : tgt_irt[i];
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
            sl.irt.push_back(best_dirt);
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
            out.irt.push_back(sl.irt[static_cast<size_t>(dr)]);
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
