#pragma once
#include <unordered_map>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <cstring>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

inline constexpr double MASS_PROTON   = 1.007276466621;
inline constexpr double MASS_H2O      = 18.01056468403;
inline constexpr double MASS_NH3      = 17.02654910153;
inline constexpr double MASS_C13_DIFF = 1.00335483507;
inline constexpr double MASS_OX_M     = 15.99491461957;
inline constexpr double MASS_PHOSPHO  = 79.96633089;
inline constexpr double MASS_H3PO4    = 97.97689557;
inline constexpr double MASS_HPO3     = 79.96633089;
inline constexpr double MASS_CARBAM   = 57.02146372057;
inline constexpr double MASS_ACETYL   = 42.0105646837;

// Monoisotopic residue masses (with static carbamidomethyl-C = +57.021464)
inline const std::array<double, 128>& aa_mass_table(bool static_carbam_c = true) {
    static const std::array<double, 128> tbl_c = []() {
        std::array<double, 128> t{};
        t.fill(-1.0);
        t['G'] = 57.02146372057;
        t['A'] = 71.03711378471;
        t['S'] = 87.03202840427;
        t['P'] = 97.05276384885;
        t['V'] = 99.06841391299;
        t['T'] = 101.04767846841;
        t['C'] = 103.00918478471 + MASS_CARBAM;
        t['I'] = 113.08406397713;
        t['L'] = 113.08406397713;
        t['N'] = 114.04292744114;
        t['D'] = 115.02694302383;
        t['Q'] = 128.05857750528;
        t['K'] = 128.09496301400;
        t['E'] = 129.04259308797;
        t['M'] = 131.04048491299;
        t['H'] = 137.05891185750;
        t['F'] = 147.06841391299;
        t['R'] = 156.10111102360;
        t['Y'] = 163.06332853255;
        t['W'] = 186.07931294986;
        return t;
    }();
    static const std::array<double, 128> tbl_nc = [&]() {
        auto t = tbl_c;
        t['C'] = 103.00918478471;
        return t;
    }();
    return static_carbam_c ? tbl_c : tbl_nc;
}

inline std::string normalize_il(std::string_view s) {
    std::string out(s);
    for (char& c : out) if (c == 'I') c = 'L';
    return out;
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t fnv1a_64(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Generate m distinct, I/L-collision-free decoys for a tryptic peptide.
// Preserves terminal K/R (if present), length, amino-acid composition, and exact neutral mass.
// Uses deterministic pseudo-reverse (k=0) and seeded Fisher-Yates interior shuffles (k>=1).
inline std::vector<std::string> generate_paired_decoys(
    const std::string& seq,
    int m,
    const std::unordered_set<std::string>& forbidden_il
) {
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(std::max(m, 0)));
    const size_t n = seq.size();
    if (n < 3 || m <= 0) return out;
    bool keep_cterm = (seq.back() == 'K' || seq.back() == 'R');
    size_t end = keep_cterm ? (n - 1) : n;
    std::string seq_il = normalize_il(seq);
    std::unordered_set<std::string> local_seen;
    local_seen.insert(seq_il);

    uint64_t seed = fnv1a_64(seq_il) ^ 0xA5A55A5A12345678ULL;
    for (int k = 0; k < m; ++k) {
        std::string cand = seq;
        bool placed = false;
        for (int attempt = 0; attempt < 32; ++attempt) {
            cand = seq;
            // Independent deterministic Fisher-Yates interior shuffle of [0, end)
            // (eliminates reverse-peptide complementary b/y anti-correlation & matches foreign-species null)
            for (size_t i = end - 1; i > 0; --i) {
                size_t j = static_cast<size_t>(splitmix64(seed) % (i + 1));
                std::swap(cand[i], cand[j]);
            }
            std::string cil = normalize_il(cand);
            if (local_seen.find(cil) == local_seen.end() && forbidden_il.find(cil) == forbidden_il.end()) {
                local_seen.insert(std::move(cil));
                out.push_back(std::move(cand));
                placed = true;
                break;
            }
        }
        if (!placed) {
            // Degenerate homopolymer: mark empty so caller skips pair cleanly (preserves exact symmetry!)
            out.emplace_back();
        }
    }
    return out;
}

// Senko et al. (1995) averagine C4.9384 H7.7583 N1.3577 O1.4773 S0.0417 (avg mass 111.1254 Da)
// Poisson/binomial approximation for normalized [M0, M+1, M+2] relative intensities
inline std::array<double, 3> averagine_envelope3(double neutral_mass) {
    double units = std::max(0.0, neutral_mass) / 111.1254;
    double lam = units * (4.9384 * 0.010815 + 1.3577 * 0.00368 + 7.7583 * 0.000115 + 0.0417 * 0.0076);
    double p0 = std::exp(-lam);
    double p1 = p0 * lam;
    double p2 = p0 * (0.5 * lam * lam + units * (1.4773 * 0.00205 + 0.0417 * 0.0429));
    double norm = std::sqrt(p0 * p0 + p1 * p1 + p2 * p2);
    if (norm <= 0.0) return {1.0, 0.0, 0.0};
    return {p0 / norm, p1 / norm, p2 / norm};
}

// Modification encoding per peptidoform: mod_pos[i] in [0, len-1], mod_mass[i] in Da
// For fast DDA/PTM enumeration, pack up to 2 variable mods per peptide (pos1, mass_code1, pos2, mass_code2).
struct Peptidoform {
    int32_t seq_idx = 0;        // index into sequences vector
    int32_t pair_id = 0;        // target-decoy group id (target and its m decoys share pair_id!)
    int32_t decoy_rank = 0;     // 0 = target, 1..m = decoy index
    int32_t orig_pep_id = 0;    // index into unique I/L-normalized target peptide
    int8_t  mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0}; // 0=none, 1=Ox(M), 2=Phospho(STY), 3=pAla(A)
    uint8_t n_mods = 0;
    uint8_t missed = 0;
    double  neutral_mass = 0.0;
};

inline double mod_type_mass(uint8_t code) {
    switch (code) {
        case 1: return MASS_OX_M;
        case 2: return MASS_PHOSPHO;
        case 3: return MASS_PHOSPHO;
        default: return 0.0;
    }
}

inline double compute_neutral_mass(
    const std::string& seq,
    const std::array<double, 128>& aa,
    uint8_t n_mods = 0,
    const uint8_t* mod_type = nullptr
) {
    double m = MASS_H2O;
    for (unsigned char c : seq) {
        double rm = (c < 128) ? aa[c] : -1.0;
        if (rm < 0.0) return -1.0;
        m += rm;
    }
    for (uint8_t i = 0; i < n_mods; ++i) m += mod_type_mass(mod_type[i]);
    return m;
}

// Compute analytical hydrophobicity iRT proxy (Kyte-Doolittle + length + basicity, dimensionless)
inline double analytical_irt(const std::string& seq) {
    static const std::array<double, 128> kd = []() {
        std::array<double, 128> t{};
        t['I'] = 4.5; t['V'] = 4.2; t['L'] = 3.8; t['F'] = 2.8; t['C'] = 2.5;
        t['M'] = 1.9; t['A'] = 1.8; t['G'] = -0.4; t['T'] = -0.7; t['S'] = -0.8;
        t['W'] = -0.9; t['Y'] = -1.3; t['P'] = -1.6; t['H'] = -3.2; t['E'] = -3.5;
        t['Q'] = -3.5; t['D'] = -3.5; t['N'] = -3.5; t['K'] = -3.9; t['R'] = -4.5;
        return t;
    }();
    // SSRCalc-like retention coefficients (Krokhin 2006 / retention scale for RP-C18)
    static const std::array<double, 128> rc = []() {
        std::array<double, 128> t{};
        t['W'] = 11.0; t['F'] = 10.5; t['L'] = 9.6; t['I'] = 8.4; t['M'] = 5.8;
        t['V'] = 5.0; t['Y'] = 4.0; t['A'] = 0.8; t['T'] = 0.4; t['P'] = 0.2;
        t['E'] = 0.0; t['D'] = -0.5; t['C'] = -0.8; t['S'] = -0.8; t['Q'] = -0.9;
        t['G'] = -0.9; t['N'] = -1.2; t['R'] = -1.3; t['H'] = -1.3; t['K'] = -1.9;
        return t;
    }();
    (void)kd;
    const size_t n = seq.size();
    if (n == 0) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(seq[i]);
        double w = (c < 128) ? rc[c] : 0.0;
        if (i == 0) w *= 0.42;
        else if (i == 1) w *= 0.22;
        else if (i == 2) w *= 0.05;
        s += w;
    }
    double kl = 1.0 - 0.027 * std::max(0.0, static_cast<double>(n) - 10.0)
              + 0.014 * std::max(0.0, 10.0 - static_cast<double>(n));
    return (s + 0.0) * std::max(0.25, kl);
}

struct DigestDB {
    std::vector<std::string> sequences;      // all target + decoy sequences (raw, I/L preserved)
    std::vector<Peptidoform> peptidoforms;   // sorted strictly by neutral_mass, then tie-broken deterministically
    std::vector<double> sorted_masses;       // parallel array for binary search
    std::vector<std::string> protein_names;  // sorted canonical
    // Mapping orig_pep_id -> protein indices (CSR)
    std::vector<int64_t> pep_prot_offsets;
    std::vector<int32_t> pep_prot_ids;
    std::vector<std::string> target_peps_il;
    int32_t n_pairs = 0;
    int32_t n_decoys_per_target = 1;
};

namespace detail {

inline void normalize_il_buf(const char* src, size_t len, char* dst) {
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        dst[i] = (c == 'I') ? 'L' : c;
    }
}

inline uint64_t fnv1a_il(const char* src, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i] == 'I' ? 'L' : src[i]);
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool equal_il(const char* a, const char* b, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        char ca = (a[i] == 'I') ? 'L' : a[i];
        char cb = (b[i] == 'I') ? 'L' : b[i];
        if (ca != cb) return false;
    }
    return true;
}

inline int cmp_il(const char* a, size_t la, const char* b, size_t lb) {
    size_t lm = la < lb ? la : lb;
    for (size_t i = 0; i < lm; ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i] == 'I' ? 'L' : a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i] == 'I' ? 'L' : b[i]);
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (la != lb) return la < lb ? -1 : 1;
    return 0;
}

// Compact read-only open-addressing hash set for I/L-normalized target strings
struct FlatILSet {
    std::vector<uint64_t> hashes;
    std::vector<int32_t> indices; // -1 = empty
    size_t mask = 0;
    const std::vector<std::string>* strings = nullptr;

    void build(const std::vector<std::string>& strs) {
        strings = &strs;
        size_t cap = 16;
        while (cap < strs.size() * 2 + 8) cap <<= 1;
        mask = cap - 1;
        hashes.assign(cap, 0ULL);
        indices.assign(cap, -1);
        for (int32_t i = 0; i < static_cast<int32_t>(strs.size()); ++i) {
            const std::string& s = strs[static_cast<size_t>(i)];
            uint64_t h = fnv1a_64(s);
            size_t slot = static_cast<size_t>(h ^ (h >> 32)) & mask;
            while (indices[slot] != -1) {
                if (hashes[slot] == h && strs[static_cast<size_t>(indices[slot])] == s) break;
                slot = (slot + 1) & mask;
            }
            if (indices[slot] == -1) {
                hashes[slot] = h;
                indices[slot] = i;
            }
        }
    }

    inline bool contains_il(const char* s, size_t len, uint64_t h) const {
        if (indices.empty()) return false;
        size_t slot = static_cast<size_t>(h ^ (h >> 32)) & mask;
        while (indices[slot] != -1) {
            if (hashes[slot] == h) {
                const std::string& ref = (*strings)[static_cast<size_t>(indices[slot])];
                if (ref.size() == len && std::memcmp(ref.data(), s, len) == 0) return true;
            }
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

// Exact same deterministic RNG sequence & result as generate_paired_decoys, zero heap churn
inline bool generate_paired_decoys_fast(
    const std::string& seq,
    int m,
    const FlatILSet& forbidden,
    std::string* out_decoys
) {
    const size_t n = seq.size();
    if (n < 3 || m <= 0) return false;
    bool keep_cterm = (seq.back() == 'K' || seq.back() == 'R');
    size_t end = keep_cterm ? (n - 1) : n;

    char seq_il_buf[128];
    char cand_buf[128];
    char cand_il_buf[128];
    std::string seq_il_heap, cand_heap, cand_il_heap;
    char* seq_il = seq_il_buf;
    char* cand = cand_buf;
    char* cand_il = cand_il_buf;
    if (n > 128) {
        seq_il_heap.resize(n); seq_il = seq_il_heap.data();
        cand_heap.resize(n); cand = cand_heap.data();
        cand_il_heap.resize(n); cand_il = cand_il_heap.data();
    }
    normalize_il_buf(seq.data(), n, seq_il);
    uint64_t seq_h = fnv1a_64(std::string_view(seq_il, n));
    uint64_t seed = seq_h ^ 0xA5A55A5A12345678ULL;

    // Small local seen list (typically m <= 3)
    uint64_t local_h[8];
    std::vector<uint64_t> local_h_vec;
    std::vector<std::string> local_s;
    local_s.reserve(static_cast<size_t>(m + 1));
    local_h[0] = seq_h;
    local_s.emplace_back(seq_il, n);
    if (m + 1 > 8) {
        local_h_vec.reserve(static_cast<size_t>(m + 1));
        local_h_vec.push_back(seq_h);
    }

    for (int k = 0; k < m; ++k) {
        bool placed = false;
        for (int attempt = 0; attempt < 32; ++attempt) {
            std::memcpy(cand, seq.data(), n);
            for (size_t i = end - 1; i > 0; --i) {
                size_t j = static_cast<size_t>(splitmix64(seed) % (i + 1));
                std::swap(cand[i], cand[j]);
            }
            normalize_il_buf(cand, n, cand_il);
            uint64_t ch = fnv1a_64(std::string_view(cand_il, n));
            bool dup = false;
            const size_t nloc = local_s.size();
            for (size_t t = 0; t < nloc; ++t) {
                uint64_t lh = (m + 1 <= 8) ? local_h[t] : local_h_vec[t];
                if (lh == ch && std::memcmp(local_s[t].data(), cand_il, n) == 0) {
                    dup = true;
                    break;
                }
            }
            if (!dup && !forbidden.contains_il(cand_il, n, ch)) {
                if (m + 1 <= 8) local_h[nloc] = ch;
                else local_h_vec.push_back(ch);
                local_s.emplace_back(cand_il, n);
                out_decoys[k].assign(cand, n);
                placed = true;
                break;
            }
        }
        if (!placed) return false;
    }
    return true;
}

} // namespace detail

inline DigestDB build_digest_db(
    const std::vector<std::string>& prot_names,
    const std::vector<std::string>& prot_seqs,
    int min_len,
    int max_len,
    int max_missed,
    int n_decoys_per_target,
    bool var_ox_m,
    bool var_phospho_sty,
    bool var_pala,
    int max_var_mods,
    bool static_carbam_c,
    bool tryptic_digest,
    int n_threads = 0
) {
    const auto& aa = aa_mass_table(static_carbam_c);
    DigestDB db;
    db.n_decoys_per_target = n_decoys_per_target;

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
#else
    (void)n_threads;
    int nt = 1;
#endif

    // Canonicalize protein order by name so FASTA row permutation is 100% invariant!
    std::vector<size_t> order(prot_names.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return prot_names[a] < prot_names[b] || (prot_names[a] == prot_names[b] && prot_seqs[a] < prot_seqs[b]);
    });
    db.protein_names.reserve(order.size());
    for (size_t idx : order) db.protein_names.push_back(prot_names[idx]);

    // Step 1: Parallel tryptic digestion partitioned into 64 hash shards (zero lock contention, exact dedup!)
    constexpr int N_SHARDS = 64;
    struct RawOcc {
        uint64_t hash;
        int32_t pid;
        uint32_t off;
        uint16_t len;
        uint8_t missed;
    };
    std::vector<std::vector<std::vector<RawOcc>>> tl_shards(static_cast<size_t>(nt), std::vector<std::vector<RawOcc>>(N_SHARDS));
    const int32_t n_prots = static_cast<int32_t>(order.size());

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        auto& my_shards = tl_shards[static_cast<size_t>(tid)];
        std::vector<size_t> cuts;
        cuts.reserve(256);
        int mm = tryptic_digest ? max_missed : 0;

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64)
#endif
        for (int32_t pid = 0; pid < n_prots; ++pid) {
            const std::string& seq = prot_seqs[order[static_cast<size_t>(pid)]];
            const size_t n = seq.size();
            if (n < static_cast<size_t>(min_len)) continue;
            cuts.clear();
            if (tryptic_digest) {
                cuts.push_back(0);
                for (size_t i = 0; i + 1 < n; ++i) {
                    char c = seq[i];
                    if ((c == 'K' || c == 'R') && seq[i + 1] != 'P') cuts.push_back(i + 1);
                }
                cuts.push_back(n);
            } else {
                cuts.push_back(0);
                cuts.push_back(n);
            }
            auto add_occ = [&](size_t s0, size_t s1, uint8_t mc) {
                size_t len = s1 - s0;
                if (len < static_cast<size_t>(min_len) || len > static_cast<size_t>(max_len) || len > 65535) return;
                for (size_t k = s0; k < s1; ++k) {
                    unsigned char c = static_cast<unsigned char>(seq[k]);
                    if (c >= 128 || aa[c] < 0.0) return;
                }
                uint64_t h = detail::fnv1a_il(seq.data() + s0, len);
                size_t sh = static_cast<size_t>((h >> 24) & (N_SHARDS - 1));
                my_shards[sh].push_back(RawOcc{h, pid, static_cast<uint32_t>(s0), static_cast<uint16_t>(len), mc});
            };
            for (size_t i = 0; i + 1 < cuts.size(); ++i) {
                for (int mc = 0; mc <= mm; ++mc) {
                    if (i + 1 + static_cast<size_t>(mc) >= cuts.size()) break;
                    add_occ(cuts[i], cuts[i + 1 + static_cast<size_t>(mc)], static_cast<uint8_t>(mc));
                    if (i == 0 && tryptic_digest && seq[0] == 'M' && cuts[i + 1 + static_cast<size_t>(mc)] > 1) {
                        add_occ(1, cuts[i + 1 + static_cast<size_t>(mc)], static_cast<uint8_t>(mc));
                    }
                }
            }
            if (tryptic_digest && n <= static_cast<size_t>(max_len)) {
                uint8_t n_int = static_cast<uint8_t>(std::min<size_t>(254, cuts.size() >= 2 ? cuts.size() - 2 : 0));
                add_occ(0, n, n_int);
            }
        }
    }

    // Step 2: Parallel per-shard deduplication (deterministic canonical raw_seq, min missed, sorted unique pids)
    struct PepAcc {
        std::string raw_seq;
        std::string il_seq;
        uint8_t missed = 255;
        std::vector<int32_t> prots;
    };
    std::vector<std::vector<PepAcc>> shard_accs(N_SHARDS);

#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
    for (int sh = 0; sh < N_SHARDS; ++sh) {
        size_t tot = 0;
        for (int t = 0; t < nt; ++t) tot += tl_shards[static_cast<size_t>(t)][static_cast<size_t>(sh)].size();
        if (tot == 0) continue;
        std::vector<RawOcc> occs;
        occs.reserve(tot);
        for (int t = 0; t < nt; ++t) {
            auto& v = tl_shards[static_cast<size_t>(t)][static_cast<size_t>(sh)];
            occs.insert(occs.end(), v.begin(), v.end());
            v.clear();
            v.shrink_to_fit();
        }
        std::sort(occs.begin(), occs.end(), [&](const RawOcc& a, const RawOcc& b) {
            if (a.hash != b.hash) return a.hash < b.hash;
            const std::string& sa = prot_seqs[order[static_cast<size_t>(a.pid)]];
            const std::string& sb = prot_seqs[order[static_cast<size_t>(b.pid)]];
            int c = detail::cmp_il(sa.data() + a.off, a.len, sb.data() + b.off, b.len);
            if (c != 0) return c < 0;
            if (a.pid != b.pid) return a.pid < b.pid;
            return a.missed < b.missed;
        });
        auto& out = shard_accs[static_cast<size_t>(sh)];
        out.reserve(occs.size() / 2 + 1);
        size_t i = 0;
        while (i < occs.size()) {
            const RawOcc& first = occs[i];
            const std::string& sf = prot_seqs[order[static_cast<size_t>(first.pid)]];
            std::string_view svf(sf.data() + first.off, first.len);
            PepAcc pa;
            pa.raw_seq.assign(svf);
            pa.il_seq = normalize_il(svf);
            pa.missed = first.missed;
            pa.prots.push_back(first.pid);
            size_t j = i + 1;
            while (j < occs.size() && occs[j].hash == first.hash && occs[j].len == first.len) {
                const std::string& sj = prot_seqs[order[static_cast<size_t>(occs[j].pid)]];
                if (!detail::equal_il(sf.data() + first.off, sj.data() + occs[j].off, first.len)) break;
                std::string_view svj(sj.data() + occs[j].off, occs[j].len);
                if (occs[j].missed < pa.missed) pa.missed = occs[j].missed;
                if (svj < pa.raw_seq) pa.raw_seq.assign(svj);
                if (pa.prots.back() != occs[j].pid) pa.prots.push_back(occs[j].pid);
                ++j;
            }
            out.push_back(std::move(pa));
            i = j;
        }
    }

    // Flatten and canonically sort unique peptides by precomputed il_seq (parallel 20-bucket on first AA)
    std::vector<PepAcc> accs;
    size_t n_uniq = 0;
    for (int sh = 0; sh < N_SHARDS; ++sh) n_uniq += shard_accs[static_cast<size_t>(sh)].size();
    accs.reserve(n_uniq);
    for (int sh = 0; sh < N_SHARDS; ++sh) {
        for (auto& pa : shard_accs[static_cast<size_t>(sh)]) accs.push_back(std::move(pa));
        shard_accs[static_cast<size_t>(sh)].clear();
        shard_accs[static_cast<size_t>(sh)].shrink_to_fit();
    }

    // Bucket by first byte (0..127) for fast parallel lexicographical sort
    std::vector<std::vector<int32_t>> alpha_b(128);
    for (int32_t i = 0; i < static_cast<int32_t>(accs.size()); ++i) {
        unsigned char c = accs[static_cast<size_t>(i)].il_seq.empty() ? 0 : static_cast<unsigned char>(accs[static_cast<size_t>(i)].il_seq[0]);
        if (c >= 128) c = 127;
        alpha_b[c].push_back(i);
    }
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
    for (int c = 0; c < 128; ++c) {
        auto& v = alpha_b[static_cast<size_t>(c)];
        if (v.size() > 1) {
            std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
                return accs[static_cast<size_t>(a)].il_seq < accs[static_cast<size_t>(b)].il_seq;
            });
        }
    }
    std::vector<int32_t> pord;
    pord.reserve(n_uniq);
    for (int c = 0; c < 128; ++c) {
        pord.insert(pord.end(), alpha_b[static_cast<size_t>(c)].begin(), alpha_b[static_cast<size_t>(c)].end());
    }

    db.target_peps_il.reserve(n_uniq);
    db.pep_prot_offsets.reserve(n_uniq + 1);
    db.pep_prot_offsets.push_back(0);
    for (int32_t old_id : pord) {
        auto& pa = accs[static_cast<size_t>(old_id)];
        db.target_peps_il.push_back(std::move(pa.il_seq));
        for (int32_t pr : pa.prots) db.pep_prot_ids.push_back(pr);
        db.pep_prot_offsets.push_back(static_cast<int64_t>(db.pep_prot_ids.size()));
    }

    detail::FlatILSet forbidden_il;
    forbidden_il.build(db.target_peps_il);

    // Step 3: Parallel paired-decoy generation + exact deterministic prefix-sum layout
    const int32_t n_u = static_cast<int32_t>(n_uniq);
    const bool has_var = (max_var_mods > 0 && (var_ox_m || var_phospho_sty || var_pala));
    const size_t stride_d = static_cast<size_t>(std::max(0, n_decoys_per_target));
    std::vector<std::string> all_decoys(static_cast<size_t>(n_u) * stride_d);
    std::vector<uint8_t> pair_ok(static_cast<size_t>(n_u), 0);
    std::vector<uint32_t> pf_counts(static_cast<size_t>(n_u), 0);

    auto count_forms = [&](const std::string& s) -> uint32_t {
        double base_m = compute_neutral_mass(s, aa);
        if (base_m < 400.0 || base_m > 6000.0) return 0;
        uint32_t cnt = 1;
        if (!has_var) return cnt;
        uint8_t stype[120];
        size_t ns = 0;
        for (size_t i = 0; i < s.size() && i < 120; ++i) {
            char c = s[i];
            if (var_ox_m && c == 'M') stype[ns++] = 1;
            if (var_phospho_sty && (c == 'S' || c == 'T' || c == 'Y')) stype[ns++] = 2;
            if (var_pala && c == 'A') stype[ns++] = 3;
        }
        for (size_t i = 0; i < ns; ++i) {
            if (base_m + mod_type_mass(stype[i]) <= 6000.0) ++cnt;
        }
        if (max_var_mods >= 2 && ns <= 12) {
            for (size_t i = 0; i < ns; ++i) {
                double m1 = base_m + mod_type_mass(stype[i]);
                for (size_t j = i + 1; j < ns; ++j) {
                    if (m1 + mod_type_mass(stype[j]) <= 6000.0) ++cnt;
                }
            }
        }
        return cnt;
    };

#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1024)
#endif
    for (int32_t new_id = 0; new_id < n_u; ++new_id) {
        const auto& pa = accs[static_cast<size_t>(pord[static_cast<size_t>(new_id)])];
        bool ok = false;
        if (n_decoys_per_target == 0) {
            ok = true;
        } else {
            ok = detail::generate_paired_decoys_fast(
                pa.raw_seq, n_decoys_per_target, forbidden_il,
                all_decoys.data() + static_cast<size_t>(new_id) * stride_d
            );
        }
        if (ok) {
            pair_ok[static_cast<size_t>(new_id)] = 1;
            uint32_t cf = count_forms(pa.raw_seq);
            for (int k = 0; k < n_decoys_per_target; ++k) {
                cf += count_forms(all_decoys[static_cast<size_t>(new_id) * stride_d + static_cast<size_t>(k)]);
            }
            pf_counts[static_cast<size_t>(new_id)] = cf;
        }
    }

    std::vector<int32_t> pair_ids(static_cast<size_t>(n_u), -1);
    std::vector<size_t> pf_offs(static_cast<size_t>(n_u) + 1, 0);
    int32_t cur_pair = 0;
    size_t cur_pf = 0;
    for (int32_t new_id = 0; new_id < n_u; ++new_id) {
        pf_offs[static_cast<size_t>(new_id)] = cur_pf;
        if (pair_ok[static_cast<size_t>(new_id)]) {
            pair_ids[static_cast<size_t>(new_id)] = cur_pair++;
            cur_pf += pf_counts[static_cast<size_t>(new_id)];
        }
    }
    pf_offs[static_cast<size_t>(n_u)] = cur_pf;
    db.n_pairs = cur_pair;
    const size_t group_sz = static_cast<size_t>(1 + n_decoys_per_target);
    db.sequences.resize(static_cast<size_t>(cur_pair) * group_sz);
    db.peptidoforms.resize(cur_pf);

    auto emit_into = [&](int32_t seq_idx, const std::string& s, int32_t pair_id, int32_t decoy_rank,
                         int32_t orig_pep_id, uint8_t missed, size_t& wp) {
        double base_m = compute_neutral_mass(s, aa);
        if (base_m < 400.0 || base_m > 6000.0) return;
        Peptidoform pf{};
        pf.seq_idx = seq_idx;
        pf.pair_id = pair_id;
        pf.decoy_rank = decoy_rank;
        pf.orig_pep_id = orig_pep_id;
        pf.n_mods = 0;
        pf.missed = missed;
        pf.neutral_mass = base_m;
        db.peptidoforms[wp++] = pf;
        if (!has_var) return;
        int8_t spos[120];
        uint8_t stype[120];
        size_t ns = 0;
        for (size_t i = 0; i < s.size() && i < 120; ++i) {
            char c = s[i];
            if (var_ox_m && c == 'M') { spos[ns] = static_cast<int8_t>(i); stype[ns] = 1; ++ns; }
            if (var_phospho_sty && (c == 'S' || c == 'T' || c == 'Y')) { spos[ns] = static_cast<int8_t>(i); stype[ns] = 2; ++ns; }
            if (var_pala && c == 'A') { spos[ns] = static_cast<int8_t>(i); stype[ns] = 3; ++ns; }
        }
        for (size_t i = 0; i < ns; ++i) {
            Peptidoform p1 = pf;
            p1.n_mods = 1;
            p1.mod_pos[0] = spos[i];
            p1.mod_type[0] = stype[i];
            p1.neutral_mass = base_m + mod_type_mass(stype[i]);
            if (p1.neutral_mass <= 6000.0) db.peptidoforms[wp++] = p1;
        }
        if (max_var_mods >= 2 && ns <= 12) {
            for (size_t i = 0; i < ns; ++i) {
                for (size_t j = i + 1; j < ns; ++j) {
                    Peptidoform p2 = pf;
                    p2.n_mods = 2;
                    p2.mod_pos[0] = spos[i];
                    p2.mod_type[0] = stype[i];
                    p2.mod_pos[1] = spos[j];
                    p2.mod_type[1] = stype[j];
                    p2.neutral_mass = base_m + mod_type_mass(stype[i]) + mod_type_mass(stype[j]);
                    if (p2.neutral_mass <= 6000.0) db.peptidoforms[wp++] = p2;
                }
            }
        }
    };

#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int32_t new_id = 0; new_id < n_u; ++new_id) {
        if (!pair_ok[static_cast<size_t>(new_id)]) continue;
        int32_t pid = pair_ids[static_cast<size_t>(new_id)];
        auto& pa = accs[static_cast<size_t>(pord[static_cast<size_t>(new_id)])];
        size_t sbase = static_cast<size_t>(pid) * group_sz;
        size_t wp = pf_offs[static_cast<size_t>(new_id)];
        db.sequences[sbase] = pa.raw_seq;
        emit_into(static_cast<int32_t>(sbase), db.sequences[sbase], pid, 0, new_id, pa.missed, wp);
        for (int k = 0; k < n_decoys_per_target; ++k) {
            size_t ds = sbase + 1 + static_cast<size_t>(k);
            db.sequences[ds] = std::move(all_decoys[static_cast<size_t>(new_id) * stride_d + static_cast<size_t>(k)]);
            emit_into(static_cast<int32_t>(ds), db.sequences[ds], pid, k + 1, new_id, pa.missed, wp);
        }
    }

    // Step 4: Parallel bucket sort of peptidoforms by neutral_mass (exact deterministic order)
    auto pf_cmp = [](const Peptidoform& a, const Peptidoform& b) {
        if (a.neutral_mass != b.neutral_mass) return a.neutral_mass < b.neutral_mass;
        if (a.pair_id != b.pair_id) return a.pair_id < b.pair_id;
        if (a.decoy_rank != b.decoy_rank) return a.decoy_rank < b.decoy_rank;
        if (a.n_mods != b.n_mods) return a.n_mods < b.n_mods;
        if (a.mod_pos[0] != b.mod_pos[0]) return a.mod_pos[0] < b.mod_pos[0];
        if (a.mod_pos[1] != b.mod_pos[1]) return a.mod_pos[1] < b.mod_pos[1];
        return a.mod_type[0] < b.mod_type[0];
    };
    constexpr int N_MB = 512;
    auto mass_bin = [](double m) -> int {
        int b = static_cast<int>((m - 400.0) * (static_cast<double>(N_MB) / 5601.0));
        if (b < 0) return 0;
        if (b >= N_MB) return N_MB - 1;
        return b;
    };
    if (cur_pf > 65536 && nt > 1) {
        std::vector<size_t> bcnt(N_MB, 0);
        for (size_t i = 0; i < cur_pf; ++i) ++bcnt[static_cast<size_t>(mass_bin(db.peptidoforms[i].neutral_mass))];
        std::vector<size_t> boff(N_MB + 1, 0);
        for (int b = 0; b < N_MB; ++b) boff[static_cast<size_t>(b + 1)] = boff[static_cast<size_t>(b)] + bcnt[static_cast<size_t>(b)];
        std::vector<size_t> bpos = boff;
        std::vector<Peptidoform> sorted_pf(cur_pf);
        for (size_t i = 0; i < cur_pf; ++i) {
            int b = mass_bin(db.peptidoforms[i].neutral_mass);
            sorted_pf[bpos[static_cast<size_t>(b)]++] = db.peptidoforms[i];
        }
        db.peptidoforms.swap(sorted_pf);
        sorted_pf.clear();
        sorted_pf.shrink_to_fit();
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
#endif
        for (int b = 0; b < N_MB; ++b) {
            size_t lo = boff[static_cast<size_t>(b)];
            size_t hi = boff[static_cast<size_t>(b + 1)];
            if (hi - lo > 1) {
                std::sort(db.peptidoforms.begin() + static_cast<std::ptrdiff_t>(lo),
                          db.peptidoforms.begin() + static_cast<std::ptrdiff_t>(hi), pf_cmp);
            }
        }
    } else {
        std::sort(db.peptidoforms.begin(), db.peptidoforms.end(), pf_cmp);
    }

    db.sorted_masses.resize(cur_pf);
    for (size_t i = 0; i < cur_pf; ++i) db.sorted_masses[i] = db.peptidoforms[i].neutral_mass;
    return db;
}


// Compute 257 sequence-only retention-time features per peptide (row-major float64):
//   [0..20)    AA counts
//   [20..40)   AA counts / sqrt(L)
//   [40..60)   AA counts / log(L + 2)
//   [60..80)   AA fractions (count / L)
//   [80..200)  N-term (0,1,2) and C-term (-3,-2,-1) one-hot (6 * 20)
//   [200..205) 5-bin positional Krokhin hydrophobicity sum
//   [205..241) 6x6 hydrophobicity-class dipeptide counts
//   [241..257) 16 global length, hydrophobicity, and amphipathic helical-moment terms
inline void featurize_peptides_rt_seq(const std::vector<std::string>& seqs, double* out) {
    static const std::array<int8_t, 128> lut = []() {
        std::array<int8_t, 128> t{};
        t.fill(-1);
        const char* ord = "ACDEFGHIKLMNPQRSTVWY";
        for (int i = 0; i < 20; ++i) t[static_cast<unsigned char>(ord[i])] = static_cast<int8_t>(i);
        return t;
    }();
    static constexpr double rc_vec[20] = {
        0.8, -0.8, -0.5, 0.0, 10.5, -0.9, -1.3, 8.4, -1.9, 9.6,
        5.8, -1.2, 0.2, -0.9, -1.3, -0.8, 0.4, 5.0, 11.0, 4.0
    };
    static constexpr double kd_vec[20] = {
        1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
        1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3
    };
    // 6 hydrophobicity classes: 0=VLIM, 1=FWY, 2=AGPST, 3=NQC, 4=DE, 5=KRH
    static constexpr int8_t hcls[20] = {
        2, 3, 4, 4, 1, 2, 5, 0, 5, 0,
        0, 3, 2, 3, 5, 2, 2, 0, 1, 1
    };
    static constexpr int FEAT_DIM = 257;
    static constexpr double ANG_STEP = 100.0 * 3.14159265358979323846 / 180.0;
    const size_t n = seqs.size();
    std::memset(out, 0, n * FEAT_DIM * sizeof(double));
    int8_t arr_buf[128];
    std::vector<int8_t> arr_heap;
    for (size_t i = 0; i < n; ++i) {
        const std::string& s = seqs[i];
        const size_t L = s.size();
        if (L == 0) continue;
        int8_t* arr = arr_buf;
        if (L > 128) { arr_heap.resize(L); arr = arr_heap.data(); }
        size_t m = 0;
        for (size_t j = 0; j < L; ++j) {
            unsigned char c = static_cast<unsigned char>(s[j]);
            if (c < 128 && lut[c] >= 0) arr[m++] = lut[c];
        }
        if (m == 0) continue;
        double* row = out + i * FEAT_DIM;
        double cnt[20] = {};
        double s_rc = 0.0, s_kd = 0.0, s_pos = 0.0, s_neg = 0.0;
        double c_sum = 0.0, sn_sum = 0.0, b_sum = 0.0, adj_rc = 0.0;
        double prev_rc = 0.0;
        for (size_t j = 0; j < m; ++j) {
            int a = arr[j];
            cnt[a] += 1.0;
            double r = rc_vec[a];
            s_rc += r;
            s_kd += kd_vec[a];
            if (r > 0.0) s_pos += r;
            else if (r < 0.0) s_neg += r;
            double ang = static_cast<double>(j) * ANG_STEP;
            c_sum += r * std::cos(ang);
            sn_sum += r * std::sin(ang);
            b_sum += ((j & 1) == 0) ? r : -r;
            if (j > 0) {
                adj_rc += prev_rc * r;
                row[205 + hcls[arr[j - 1]] * 6 + hcls[a]] += 1.0;
            }
            prev_rc = r;
        }
        double dm = static_cast<double>(m);
        double sq_m = std::sqrt(dm);
        double lg_m = std::log(dm + 2.0);
        double inv_L = 1.0 / dm;
        double inv_sq = 1.0 / sq_m;
        double inv_lg = 1.0 / lg_m;
        for (int a = 0; a < 20; ++a) {
            double v = cnt[a];
            row[a] = v;
            row[20 + a] = v * inv_sq;
            row[40 + a] = v * inv_lg;
            row[60 + a] = v * inv_L;
        }
        row[80 + arr[0]] = 1.0;
        row[100 + arr[std::min<size_t>(1, m - 1)]] = 1.0;
        row[120 + arr[std::min<size_t>(2, m - 1)]] = 1.0;
        row[140 + arr[(m >= 3) ? (m - 3) : 0]] = 1.0;
        row[160 + arr[(m >= 2) ? (m - 2) : 0]] = 1.0;
        row[180 + arr[m - 1]] = 1.0;
        for (int b = 0; b < 5; ++b) {
            size_t j0 = (static_cast<size_t>(b) * m) / 5;
            size_t j1 = std::max(j0 + 1, (static_cast<size_t>(b + 1) * m) / 5);
            double ps = 0.0;
            for (size_t j = j0; j < j1; ++j) ps += rc_vec[arr[j]];
            row[200 + b] = ps;
        }
        double hm_a = std::hypot(c_sum, sn_sum);
        row[241] = dm;
        row[242] = std::log(dm);
        row[243] = sq_m;
        row[244] = inv_L;
        row[245] = s_rc;
        row[246] = s_kd;
        row[247] = s_rc * inv_sq;
        row[248] = s_rc * inv_lg;
        row[249] = std::log1p(std::max(0.0, s_rc));
        row[250] = s_pos;
        row[251] = s_neg;
        row[252] = hm_a;
        row[253] = hm_a * inv_sq;
        row[254] = std::abs(b_sum);
        row[255] = adj_rc;
        row[256] = adj_rc * inv_L;
    }
}

} // namespace cupella
