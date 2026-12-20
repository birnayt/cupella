#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "mzml_reader.hpp"
#include "chemistry.hpp"
#include "dda_core.hpp"
#include "dia_core.hpp"
#include "ptm_core.hpp"
#include "lib_core.hpp"
#include <cstring>

namespace py = pybind11;
using namespace cupella;

template <typename T>
static py::array_t<T> vec_to_np(const std::vector<T>& v) {
    py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) {
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
    }
    return arr;
}

static py::dict run_to_dict(const SpectraRun& r) {
    py::dict d;
    d["n_spectra"] = r.n_spectra;
    d["offsets"] = vec_to_np(r.offsets);
    d["mz"] = vec_to_np(r.mz);
    d["intensity"] = vec_to_np(r.intensity);
    d["scan_num"] = vec_to_np(r.scan_num);
    d["ms_level"] = vec_to_np(r.ms_level);
    d["rt_min"] = vec_to_np(r.rt_min);
    d["precursor_mz"] = vec_to_np(r.precursor_mz);
    d["iso_target"] = vec_to_np(r.iso_target);
    d["iso_lower"] = vec_to_np(r.iso_lower);
    d["iso_upper"] = vec_to_np(r.iso_upper);
    d["precursor_charge"] = vec_to_np(r.precursor_charge);
    return d;
}

static SpectraRun build_run_from_arrays(
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> offsets,
    py::array_t<double, py::array::c_style | py::array::forcecast> mz,
    py::array_t<float, py::array::c_style | py::array::forcecast> intensity,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> scan_num,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> ms_level,
    py::array_t<float, py::array::c_style | py::array::forcecast> rt_min,
    py::array_t<double, py::array::c_style | py::array::forcecast> precursor_mz,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_lower,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_upper,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> precursor_charge
) {
    SpectraRun r;
    r.n_spectra = static_cast<int64_t>(ms_level.size());
    if (offsets.size() != r.n_spectra + 1) throw std::runtime_error("offsets length must equal n_spectra + 1");
    r.offsets.assign(offsets.data(), offsets.data() + offsets.size());
    r.mz.assign(mz.data(), mz.data() + mz.size());
    r.intensity.assign(intensity.data(), intensity.data() + intensity.size());
    r.scan_num.assign(scan_num.data(), scan_num.data() + scan_num.size());
    r.ms_level.assign(ms_level.data(), ms_level.data() + ms_level.size());
    r.rt_min.assign(rt_min.data(), rt_min.data() + rt_min.size());
    r.precursor_mz.assign(precursor_mz.data(), precursor_mz.data() + precursor_mz.size());
    r.iso_target.assign(r.n_spectra, 0.0);
    r.iso_lower.assign(iso_lower.data(), iso_lower.data() + iso_lower.size());
    r.iso_upper.assign(iso_upper.data(), iso_upper.data() + iso_upper.size());
    r.precursor_charge.assign(precursor_charge.data(), precursor_charge.data() + precursor_charge.size());
    return r;
}

static py::dict hits_to_dict(const std::vector<PsmHit>& hits) {
    const size_t n = hits.size();
    py::array_t<int32_t> spec_idx(n), scan_num(n), pf_idx(n), pair_id(n), decoy_rank(n), orig_pep_id(n), seq_idx(n);
    py::array_t<int8_t> mod_pos0(n), mod_pos1(n), charge(n), iso_err(n);
    py::array_t<uint8_t> mod_type0(n), mod_type1(n), n_mods(n), missed(n), rank(n);
    py::array_t<float> rt_min(n);
    py::array_t<double> exp_mz(n), calc_mass(n), pre_ppm(n), pre_da(n);
    py::array_t<double> hyperscore(n), poisson_ll(n), xcorr(n), xcorr_z(n), delta_xcorr(n), nl_xcorr(n), comb_score(n), delta_next(n), delta_poisson(n);
    py::array_t<double> matched_int_frac(n), sqrt_cosine(n), series_cont(n), max_run(n);
    py::array_t<double> n_b(n), n_y(n), n_b2(n), n_y2(n), n_theo(n), frag_rms_err(n), frag_mass_ll(n), frag_med_ppm(n), frag_med_da(n), frag_mad_ppm(n), frag_mad_da(n);
    py::array_t<double> ms1_iso_cos(n), ms1_ppm(n), ms1_log_int(n), ms1_apex_dt(n);
    py::array_t<double> spec_cand_count(n), spec_score_mean(n), spec_score_std(n), spec_score_max2(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        spec_idx.mutable_at(i) = h.spec_idx;
        scan_num.mutable_at(i) = h.scan_num;
        pf_idx.mutable_at(i) = h.pf_idx;
        pair_id.mutable_at(i) = h.pair_id;
        decoy_rank.mutable_at(i) = h.decoy_rank;
        orig_pep_id.mutable_at(i) = h.orig_pep_id;
        seq_idx.mutable_at(i) = h.seq_idx;
        mod_pos0.mutable_at(i) = h.mod_pos[0];
        mod_pos1.mutable_at(i) = h.mod_pos[1];
        mod_type0.mutable_at(i) = h.mod_type[0];
        mod_type1.mutable_at(i) = h.mod_type[1];
        n_mods.mutable_at(i) = h.n_mods;
        missed.mutable_at(i) = h.missed;
        charge.mutable_at(i) = h.charge;
        iso_err.mutable_at(i) = h.isotope_err;
        rank.mutable_at(i) = h.rank;
        rt_min.mutable_at(i) = h.rt_min;
        exp_mz.mutable_at(i) = h.exp_mz;
        calc_mass.mutable_at(i) = h.calc_mass;
        pre_ppm.mutable_at(i) = h.pre_ppm;
        pre_da.mutable_at(i) = h.pre_da;
        hyperscore.mutable_at(i) = h.hyperscore;
        poisson_ll.mutable_at(i) = h.poisson_ll;
        xcorr.mutable_at(i) = h.xcorr;
        xcorr_z.mutable_at(i) = h.xcorr_z;
        delta_xcorr.mutable_at(i) = h.delta_xcorr;
        nl_xcorr.mutable_at(i) = h.nl_xcorr;
        comb_score.mutable_at(i) = h.comb_score;
        delta_next.mutable_at(i) = h.delta_next;
        delta_poisson.mutable_at(i) = h.delta_poisson;
        matched_int_frac.mutable_at(i) = h.matched_int_frac;
        sqrt_cosine.mutable_at(i) = h.sqrt_cosine;
        series_cont.mutable_at(i) = h.series_cont;
        max_run.mutable_at(i) = h.max_run;
        n_b.mutable_at(i) = h.n_b;
        n_y.mutable_at(i) = h.n_y;
        n_b2.mutable_at(i) = h.n_b2;
        n_y2.mutable_at(i) = h.n_y2;
        n_theo.mutable_at(i) = h.n_theo;
        frag_rms_err.mutable_at(i) = h.frag_rms_err;
        frag_mass_ll.mutable_at(i) = h.frag_mass_ll;
        frag_med_ppm.mutable_at(i) = h.frag_med_ppm;
        frag_mad_ppm.mutable_at(i) = h.frag_mad_ppm;
        frag_med_da.mutable_at(i) = h.frag_med_da;
        frag_mad_da.mutable_at(i) = h.frag_mad_da;
        ms1_iso_cos.mutable_at(i) = h.ms1_iso_cos;
        ms1_ppm.mutable_at(i) = h.ms1_ppm;
        ms1_log_int.mutable_at(i) = h.ms1_log_int;
        ms1_apex_dt.mutable_at(i) = h.ms1_apex_dt;
        spec_cand_count.mutable_at(i) = h.spec_cand_count;
        spec_score_mean.mutable_at(i) = h.spec_score_mean;
        spec_score_std.mutable_at(i) = h.spec_score_std;
        spec_score_max2.mutable_at(i) = h.spec_score_max2;
    }
    py::dict d;
    d["spec_idx"] = spec_idx; d["scan_num"] = scan_num; d["pf_idx"] = pf_idx;
    d["pair_id"] = pair_id; d["decoy_rank"] = decoy_rank; d["orig_pep_id"] = orig_pep_id;
    d["seq_idx"] = seq_idx; d["mod_pos0"] = mod_pos0; d["mod_pos1"] = mod_pos1;
    d["mod_type0"] = mod_type0; d["mod_type1"] = mod_type1; d["n_mods"] = n_mods;
    d["missed"] = missed; d["charge"] = charge; d["isotope_err"] = iso_err;
    d["rank"] = rank; d["rt_min"] = rt_min; d["exp_mz"] = exp_mz; d["calc_mass"] = calc_mass;
    d["pre_ppm"] = pre_ppm; d["pre_da"] = pre_da; d["hyperscore"] = hyperscore;
    d["poisson_ll"] = poisson_ll; d["xcorr"] = xcorr; d["xcorr_z"] = xcorr_z;
    d["delta_xcorr"] = delta_xcorr; d["nl_xcorr"] = nl_xcorr; d["comb_score"] = comb_score;
    d["delta_next"] = delta_next; d["delta_poisson"] = delta_poisson;
    d["matched_int_frac"] = matched_int_frac; d["sqrt_cosine"] = sqrt_cosine;
    d["series_cont"] = series_cont; d["max_run"] = max_run;
    d["n_b"] = n_b; d["n_y"] = n_y; d["n_b2"] = n_b2; d["n_y2"] = n_y2; d["n_theo"] = n_theo;
    d["frag_rms_err"] = frag_rms_err; d["frag_mass_ll"] = frag_mass_ll;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm; d["frag_med_da"] = frag_med_da; d["frag_mad_da"] = frag_mad_da;
    d["ms1_iso_cos"] = ms1_iso_cos; d["ms1_ppm"] = ms1_ppm; d["ms1_log_int"] = ms1_log_int; d["ms1_apex_dt"] = ms1_apex_dt;
    d["spec_cand_count"] = spec_cand_count; d["spec_score_mean"] = spec_score_mean;
    d["spec_score_std"] = spec_score_std; d["spec_score_max2"] = spec_score_max2;
    return d;
}

static py::dict dia_hits_to_dict(const std::vector<DiaPeakHit>& hits) {
    const size_t n = hits.size();
    const py::ssize_t sn = static_cast<py::ssize_t>(n);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    auto mkd = [&]() { return py::array_t<double>(sn); };
    auto lib_cos = mkd(), lib_nsa = mkd(), lib_cos_demux = mkd(), lib_cos_lin_demux = mkd();
    auto lib_cos_log_demux = mkd(), lib_pearson_demux = mkd(), lib_cos_no_top1 = mkd();
    auto lib_cos_clipped = mkd(), lib_spearman = mkd(), lib_cos_coel = mkd();
    auto n_frag_matched = mkd(), n_frag_demux = mkd(), n_frag_apex_both = mkd(), frac_frag_demux = mkd();
    auto matched_lib_frac_raw = mkd(), matched_lib_frac_demux = mkd(), n_top3_demux = mkd(), top_frag_rank_match = mkd();
    auto stag_area_ratio = mkd(), stag_med_ratio = mkd(), stag_spec_cos = mkd();
    auto stag_log_ratio_mad = mkd(), stag_trace_corr = mkd(), stag_demux_frac = mkd();
    auto coelute_med = mkd(), coelute_mean = mkd(), coel_p_wmean = mkd(), coel_p_med = mkd();
    auto coel_p_top3 = mkd(), coel_p_raw_wmean = mkd(), coel_gauss_corr = mkd(), coel_peak_sym = mkd();
    auto apex_snr = mkd(), frag_bg_snr = mkd(), delta_apex_sm = mkd();
    auto poisson_ll = mkd(), idf_ll_raw = mkd(), idf_ll_demux = mkd(), idf_ll_w = mkd();
    auto frag_rms_err = mkd(), frag_w_abs_ppm = mkd(), frag_med_ppm = mkd(), frag_mad_ppm = mkd(), frag_ppm_trace_std = mkd();
    auto ms1_iso_cos = mkd(), ms1_ms2_coelute = mkd(), ms1_iso_coelute = mkd(), ms1_m1_frac = mkd();
    auto ms1_ppm = mkd(), ms1_area = mkd(), ms1_bg_snr = mkd(), xic_area = mkd(), rank_score = mkd();
    auto xby_n_hit = mkd(), xby_frac = mkd(), xby_n_both = mkd(), xby_idf_ll = mkd(), xby_hyperscore = mkd(), xby_series_cont = mkd();
    auto xby_coel_p = mkd(), xby_gauss_corr = mkd(), xby_ppm_rms = mkd(), xby_int_frac = mkd();
    auto lib_int_frac = mkd(), lib_log_ratio_mad = mkd(), frag_rt_disp = mkd(), ms1_ms2_rt_diff = mkd(), ms1_ms2_area_ratio = mkd();
    auto nnls_frac = mkd(), nnls_cos = mkd(), nnls_interf_frac = mkd(), nnls_r2_gain = mkd(), nnls_n_comp = mkd();
    py::array_t<double> frag_areas({sn, py::ssize_t(12)});

    int32_t* p_pi = prec_idx.mutable_data(); int32_t* p_pr = peak_rank.mutable_data(); int32_t* p_as = apex_scan_idx.mutable_data();
    float* p_rt = rt_apex.mutable_data(); float* p_fw = fwhm_scans.mutable_data();
    uint8_t* p_is = is_staggered.mutable_data();
    double* p_fa = frag_areas.mutable_data();

#define P(name) double* p_##name = name.mutable_data()
    P(lib_cos); P(lib_nsa); P(lib_cos_demux); P(lib_cos_lin_demux);
    P(lib_cos_log_demux); P(lib_pearson_demux); P(lib_cos_no_top1);
    P(lib_cos_clipped); P(lib_spearman); P(lib_cos_coel);
    P(n_frag_matched); P(n_frag_demux); P(n_frag_apex_both); P(frac_frag_demux);
    P(matched_lib_frac_raw); P(matched_lib_frac_demux); P(n_top3_demux); P(top_frag_rank_match);
    P(stag_area_ratio); P(stag_med_ratio); P(stag_spec_cos);
    P(stag_log_ratio_mad); P(stag_trace_corr); P(stag_demux_frac);
    P(coelute_med); P(coelute_mean); P(coel_p_wmean); P(coel_p_med);
    P(coel_p_top3); P(coel_p_raw_wmean); P(coel_gauss_corr); P(coel_peak_sym);
    P(apex_snr); P(frag_bg_snr); P(delta_apex_sm);
    P(poisson_ll); P(idf_ll_raw); P(idf_ll_demux); P(idf_ll_w);
    P(frag_rms_err); P(frag_w_abs_ppm); P(frag_med_ppm); P(frag_mad_ppm); P(frag_ppm_trace_std);
    P(ms1_iso_cos); P(ms1_ms2_coelute); P(ms1_iso_coelute); P(ms1_m1_frac);
    P(ms1_ppm); P(ms1_area); P(ms1_bg_snr); P(xic_area); P(rank_score);
    P(xby_n_hit); P(xby_frac); P(xby_n_both); P(xby_idf_ll); P(xby_hyperscore); P(xby_series_cont);
    P(xby_coel_p); P(xby_gauss_corr); P(xby_ppm_rms); P(xby_int_frac);
    P(lib_int_frac); P(lib_log_ratio_mad); P(frag_rt_disp); P(ms1_ms2_rt_diff); P(ms1_ms2_area_ratio);
    P(nnls_frac); P(nnls_cos); P(nnls_interf_frac); P(nnls_r2_gain); P(nnls_n_comp);
#undef P

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        p_pi[i] = h.prec_idx; p_pr[i] = h.peak_rank; p_as[i] = h.apex_scan_idx;
        p_rt[i] = h.rt_apex; p_fw[i] = h.fwhm_scans; p_is[i] = h.is_staggered;
#define C(name) p_##name[i] = h.name
        C(lib_cos); C(lib_nsa); C(lib_cos_demux); C(lib_cos_lin_demux);
        C(lib_cos_log_demux); C(lib_pearson_demux); C(lib_cos_no_top1);
        C(lib_cos_clipped); C(lib_spearman); C(lib_cos_coel);
        C(n_frag_matched); C(n_frag_demux); C(n_frag_apex_both); C(frac_frag_demux);
        C(matched_lib_frac_raw); C(matched_lib_frac_demux); C(n_top3_demux); C(top_frag_rank_match);
        C(stag_area_ratio); C(stag_med_ratio); C(stag_spec_cos);
        C(stag_log_ratio_mad); C(stag_trace_corr); C(stag_demux_frac);
        C(coelute_med); C(coelute_mean); C(coel_p_wmean); C(coel_p_med);
        C(coel_p_top3); C(coel_p_raw_wmean); C(coel_gauss_corr); C(coel_peak_sym);
        C(apex_snr); C(frag_bg_snr); C(delta_apex_sm);
        C(poisson_ll); C(idf_ll_raw); C(idf_ll_demux); C(idf_ll_w);
        C(frag_rms_err); C(frag_w_abs_ppm); C(frag_med_ppm); C(frag_mad_ppm); C(frag_ppm_trace_std);
        C(ms1_iso_cos); C(ms1_ms2_coelute); C(ms1_iso_coelute); C(ms1_m1_frac);
        C(ms1_ppm); C(ms1_area); C(ms1_bg_snr); C(xic_area); C(rank_score);
        C(xby_n_hit); C(xby_frac); C(xby_n_both); C(xby_idf_ll); C(xby_hyperscore); C(xby_series_cont);
        C(xby_coel_p); C(xby_gauss_corr); C(xby_ppm_rms); C(xby_int_frac);
        C(lib_int_frac); C(lib_log_ratio_mad); C(frag_rt_disp); C(ms1_ms2_rt_diff); C(ms1_ms2_area_ratio);
        C(nnls_frac); C(nnls_cos); C(nnls_interf_frac); C(nnls_r2_gain); C(nnls_n_comp);
#undef C
        for (int fi = 0; fi < 12; ++fi) p_fa[i * 12 + fi] = static_cast<double>(h.frag_areas[fi]);
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
#define S(name) d[#name] = name
    S(lib_cos); S(lib_nsa); S(lib_cos_demux); S(lib_cos_lin_demux);
    S(lib_cos_log_demux); S(lib_pearson_demux); S(lib_cos_no_top1);
    S(lib_cos_clipped); S(lib_spearman); S(lib_cos_coel);
    S(n_frag_matched); S(n_frag_demux); S(n_frag_apex_both); S(frac_frag_demux);
    S(matched_lib_frac_raw); S(matched_lib_frac_demux); S(n_top3_demux); S(top_frag_rank_match);
    S(stag_area_ratio); S(stag_med_ratio); S(stag_spec_cos);
    S(stag_log_ratio_mad); S(stag_trace_corr); S(stag_demux_frac);
    S(coelute_med); S(coelute_mean); S(coel_p_wmean); S(coel_p_med);
    S(coel_p_top3); S(coel_p_raw_wmean); S(coel_gauss_corr); S(coel_peak_sym);
    S(apex_snr); S(frag_bg_snr); S(delta_apex_sm);
    S(poisson_ll); S(idf_ll_raw); S(idf_ll_demux); S(idf_ll_w);
    S(frag_rms_err); S(frag_w_abs_ppm); S(frag_med_ppm); S(frag_mad_ppm); S(frag_ppm_trace_std);
    S(ms1_iso_cos); S(ms1_ms2_coelute); S(ms1_iso_coelute); S(ms1_m1_frac);
    S(ms1_ppm); S(ms1_area); S(ms1_bg_snr); S(xic_area); S(rank_score);
    S(xby_n_hit); S(xby_frac); S(xby_n_both); S(xby_idf_ll); S(xby_hyperscore); S(xby_series_cont);
    S(xby_coel_p); S(xby_gauss_corr); S(xby_ppm_rms); S(xby_int_frac);
    S(lib_int_frac); S(lib_log_ratio_mad); S(frag_rt_disp); S(ms1_ms2_rt_diff); S(ms1_ms2_area_ratio);
    S(nnls_frac); S(nnls_cos); S(nnls_interf_frac); S(nnls_r2_gain); S(nnls_n_comp);
#undef S
    d["frag_areas"] = frag_areas;
    return d;
}

static const char* kDiaPackedFeatNames[] = {
    "lib_cos", "lib_nsa", "lib_cos_demux", "lib_cos_lin_demux",
    "lib_cos_log_demux", "lib_pearson_demux", "lib_cos_no_top1",
    "lib_cos_clipped", "lib_spearman", "lib_cos_coel",
    "n_frag_matched", "n_frag_demux", "n_frag_apex_both", "frac_frag_demux",
    "matched_lib_frac_raw", "matched_lib_frac_demux", "n_top3_demux", "top_frag_rank_match",
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
    "coelute_med", "coelute_mean", "coel_p_wmean", "coel_p_med",
    "coel_p_top3", "coel_p_raw_wmean", "coel_gauss_corr", "coel_peak_sym",
    "apex_snr", "frag_bg_snr", "delta_apex_sm",
    "poisson_ll", "idf_ll_raw", "idf_ll_demux", "idf_ll_w",
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm", "frag_norm_mad_ppm", "frag_ppm_trace_std",
    "ms1_iso_cos", "ms1_ms2_coelute", "ms1_iso_coelute", "ms1_m1_frac",
    "abs_ms1_z", "ms1_bg_snr", "log_xic_area", "log_ms1_area",
    "xby_n_hit", "xby_frac", "xby_n_both", "xby_idf_ll", "xby_hyperscore", "xby_series_cont",
    "xby_coel_p", "xby_gauss_corr", "xby_ppm_rms", "xby_int_frac",
    "lib_int_frac", "lib_log_ratio_mad", "frag_rt_disp", "ms1_ms2_rt_diff", "ms1_ms2_area_ratio",
    "nnls_frac", "nnls_cos", "nnls_interf_frac", "nnls_r2_gain", "nnls_n_comp",
    "all_lib_cos_demux", "all_lib_cos_lin_demux", "all_lib_cos_log_demux",
    "all_n_matched", "all_n_demux", "all_matched_lib_frac_demux",
    "all_idf_dem", "all_idf_w", "all_coel_p_wmean", "all_frag_bg_snr", "all_w_abs_ppm",
    "sec_n_demux", "sec_n_both", "sec_idf_dem", "sec_idf_w", "sec_coel_p", "sec_w_abs_ppm",
    "ms1_ppm_trace_std", "ms1_iso_m1_err", "ms1_m0_frac_scans", "ms1_m1_frac_scans", "coel_apex_spec_cos",
    "comp_n_unshared", "comp_frac_unshared", "comp_n_shared_stronger", "comp_score_gap",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac"
};
static constexpr py::ssize_t kDiaPackedNFeat = 101;

static py::dict dia_hits_to_packed_dict(const std::vector<DiaPeakHit>& hits, double ms2_tol_ppm, double ms1_sig_ppm) {
    const size_t n = hits.size();
    const py::ssize_t sn = static_cast<py::ssize_t>(n);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    py::array_t<double> rank_score(sn);
    py::array_t<float> frag_med_ppm(sn), frag_mad_ppm(sn), ms1_ppm(sn), ms1_area(sn), xic_area(sn);
    py::array_t<float> frag_areas({sn, py::ssize_t(12)});
    py::array_t<float> X_base({sn, kDiaPackedNFeat});

    int32_t* p_pi = prec_idx.mutable_data();
    int32_t* p_pr = peak_rank.mutable_data();
    int32_t* p_as = apex_scan_idx.mutable_data();
    float* p_rt = rt_apex.mutable_data();
    float* p_fw = fwhm_scans.mutable_data();
    uint8_t* p_is = is_staggered.mutable_data();
    double* p_rs = rank_score.mutable_data();
    float* p_fmp = frag_med_ppm.mutable_data();
    float* p_fma = frag_mad_ppm.mutable_data();
    float* p_mp = ms1_ppm.mutable_data();
    float* p_ma = ms1_area.mutable_data();
    float* p_xa = xic_area.mutable_data();
    float* p_fa = frag_areas.mutable_data();
    float* p_X = X_base.mutable_data();
    const double inv_ms2 = 1.0 / std::max(1.0, ms2_tol_ppm);
    const double inv_ms1 = 1.0 / std::max(1.0, ms1_sig_ppm);
    auto sf = [](double v) noexcept -> float {
        return std::isfinite(v) ? static_cast<float>(v) : 0.0f;
    };

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        p_pi[i] = h.prec_idx; p_pr[i] = h.peak_rank; p_as[i] = h.apex_scan_idx;
        p_rt[i] = h.rt_apex; p_fw[i] = h.fwhm_scans; p_is[i] = h.is_staggered;
        p_rs[i] = std::isfinite(h.rank_score) ? h.rank_score : 0.0;
        p_fmp[i] = sf(h.frag_med_ppm); p_fma[i] = sf(h.frag_mad_ppm);
        p_mp[i] = sf(h.ms1_ppm); p_ma[i] = sf(h.ms1_area); p_xa[i] = sf(h.xic_area);
        std::memcpy(p_fa + i * 12, h.frag_areas, 12 * sizeof(float));
        float* row = p_X + i * static_cast<size_t>(kDiaPackedNFeat);
        int c = 0;
        row[c++] = sf(h.lib_cos); row[c++] = sf(h.lib_nsa); row[c++] = sf(h.lib_cos_demux); row[c++] = sf(h.lib_cos_lin_demux);
        row[c++] = sf(h.lib_cos_log_demux); row[c++] = sf(h.lib_pearson_demux); row[c++] = sf(h.lib_cos_no_top1);
        row[c++] = sf(h.lib_cos_clipped); row[c++] = sf(h.lib_spearman); row[c++] = sf(h.lib_cos_coel);
        row[c++] = sf(h.n_frag_matched); row[c++] = sf(h.n_frag_demux); row[c++] = sf(h.n_frag_apex_both); row[c++] = sf(h.frac_frag_demux);
        row[c++] = sf(h.matched_lib_frac_raw); row[c++] = sf(h.matched_lib_frac_demux); row[c++] = sf(h.n_top3_demux); row[c++] = sf(h.top_frag_rank_match);
        row[c++] = sf(h.stag_area_ratio); row[c++] = sf(h.stag_med_ratio); row[c++] = sf(h.stag_spec_cos);
        row[c++] = sf(h.stag_log_ratio_mad); row[c++] = sf(h.stag_trace_corr); row[c++] = sf(h.stag_demux_frac);
        row[c++] = sf(h.coelute_med); row[c++] = sf(h.coelute_mean); row[c++] = sf(h.coel_p_wmean); row[c++] = sf(h.coel_p_med);
        row[c++] = sf(h.coel_p_top3); row[c++] = sf(h.coel_p_raw_wmean); row[c++] = sf(h.coel_gauss_corr); row[c++] = sf(h.coel_peak_sym);
        row[c++] = sf(h.apex_snr); row[c++] = sf(h.frag_bg_snr); row[c++] = sf(h.delta_apex_sm);
        row[c++] = sf(h.poisson_ll); row[c++] = sf(h.idf_ll_raw); row[c++] = sf(h.idf_ll_demux); row[c++] = sf(h.idf_ll_w);
        row[c++] = sf(h.frag_rms_err); row[c++] = sf(h.frag_w_abs_ppm);
        row[c++] = sf(std::abs(h.frag_med_ppm) * inv_ms2); row[c++] = sf(h.frag_mad_ppm * inv_ms2); row[c++] = sf(h.frag_ppm_trace_std);
        row[c++] = sf(h.ms1_iso_cos); row[c++] = sf(h.ms1_ms2_coelute); row[c++] = sf(h.ms1_iso_coelute); row[c++] = sf(h.ms1_m1_frac);
        row[c++] = sf((h.ms1_area > 0.0) ? (std::abs(h.ms1_ppm) * inv_ms1) : 3.0);
        row[c++] = sf(h.ms1_bg_snr); row[c++] = sf(std::log1p(std::max(0.0, h.xic_area))); row[c++] = sf(std::log1p(std::max(0.0, h.ms1_area)));
        row[c++] = sf(h.xby_n_hit); row[c++] = sf(h.xby_frac); row[c++] = sf(h.xby_n_both); row[c++] = sf(h.xby_idf_ll);
        row[c++] = sf(h.xby_hyperscore); row[c++] = sf(h.xby_series_cont); row[c++] = sf(h.xby_coel_p); row[c++] = sf(h.xby_gauss_corr);
        row[c++] = sf(h.xby_ppm_rms); row[c++] = sf(h.xby_int_frac);
        row[c++] = sf(h.lib_int_frac); row[c++] = sf(h.lib_log_ratio_mad); row[c++] = sf(h.frag_rt_disp);
        row[c++] = sf(h.ms1_ms2_rt_diff); row[c++] = sf(h.ms1_ms2_area_ratio);
        row[c++] = sf(h.nnls_frac); row[c++] = sf(h.nnls_cos); row[c++] = sf(h.nnls_interf_frac); row[c++] = sf(h.nnls_r2_gain); row[c++] = sf(h.nnls_n_comp);
        row[c++] = sf(h.all_lib_cos_demux); row[c++] = sf(h.all_lib_cos_lin_demux); row[c++] = sf(h.all_lib_cos_log_demux);
        row[c++] = sf(h.all_n_matched); row[c++] = sf(h.all_n_demux); row[c++] = sf(h.all_matched_lib_frac_demux);
        row[c++] = sf(h.all_idf_dem); row[c++] = sf(h.all_idf_w); row[c++] = sf(h.all_coel_p_wmean); row[c++] = sf(h.all_frag_bg_snr); row[c++] = sf(h.all_w_abs_ppm);
        row[c++] = sf(h.sec_n_demux); row[c++] = sf(h.sec_n_both); row[c++] = sf(h.sec_idf_dem); row[c++] = sf(h.sec_idf_w); row[c++] = sf(h.sec_coel_p); row[c++] = sf(h.sec_w_abs_ppm);
        row[c++] = sf(h.ms1_ppm_trace_std); row[c++] = sf(h.ms1_iso_m1_err); row[c++] = sf(h.ms1_m0_frac_scans); row[c++] = sf(h.ms1_m1_frac_scans); row[c++] = sf(h.coel_apex_spec_cos);
        row[c++] = sf(h.comp_n_unshared); row[c++] = sf(h.comp_frac_unshared); row[c++] = sf(h.comp_n_shared_stronger); row[c++] = sf(h.comp_score_gap);
        row[c++] = sf(h.frag_mass_ll); row[c++] = sf(h.all_frag_mass_ll); row[c++] = sf(h.frag_tight_frac);
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
    d["rank_score"] = rank_score;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm;
    d["ms1_ppm"] = ms1_ppm; d["ms1_area"] = ms1_area; d["xic_area"] = xic_area;
    d["frag_areas"] = frag_areas;
    d["X_base"] = X_base;
    return d;
}

PYBIND11_MODULE(_cupella_ext, m) {
    m.doc() = "CUPELLA C++20 core extension (OpenMP-optional, deterministic)";

    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    });

    py::class_<SpectraRun>(m, "SpectraRun")
        .def_readonly("n_spectra", &SpectraRun::n_spectra)
        .def("n_peaks", [](const SpectraRun& r) { return static_cast<int64_t>(r.mz.size()); })
        .def("to_dict", &run_to_dict)
        .def("metadata", [](const SpectraRun& r) {
            py::dict d;
            d["n_spectra"] = r.n_spectra;
            d["n_peaks"] = static_cast<int64_t>(r.mz.size());
            d["offsets"] = vec_to_np(r.offsets);
            d["scan_num"] = vec_to_np(r.scan_num);
            d["ms_level"] = vec_to_np(r.ms_level);
            d["rt_min"] = vec_to_np(r.rt_min);
            d["precursor_mz"] = vec_to_np(r.precursor_mz);
            d["iso_target"] = vec_to_np(r.iso_target);
            d["iso_lower"] = vec_to_np(r.iso_lower);
            d["iso_upper"] = vec_to_np(r.iso_upper);
            d["precursor_charge"] = vec_to_np(r.precursor_charge);
            return d;
        })
        .def("spectrum_peaks", [](const SpectraRun& r, int64_t idx) {
            if (idx < 0 || idx >= r.n_spectra) throw std::out_of_range("spectrum index out of range");
            int64_t lo = r.offsets[static_cast<size_t>(idx)];
            int64_t hi = r.offsets[static_cast<size_t>(idx + 1)];
            size_t n = static_cast<size_t>(hi - lo);
            py::array_t<double> amz(n);
            py::array_t<float> ai(n);
            if (n > 0) {
                std::memcpy(amz.mutable_data(), r.mz.data() + lo, n * sizeof(double));
                std::memcpy(ai.mutable_data(), r.intensity.data() + lo, n * sizeof(float));
            }
            return py::make_tuple(amz, ai);
        });

    m.def("read_mzml", &read_mzml, py::arg("path"), py::arg("n_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("read_mgf", &read_mgf, py::arg("path"),
          py::call_guard<py::gil_scoped_release>());
    m.def("from_arrays", &build_run_from_arrays);

    py::class_<DigestDB>(m, "DigestDB")
        .def_readonly("n_pairs", &DigestDB::n_pairs)
        .def_readonly("n_decoys_per_target", &DigestDB::n_decoys_per_target)
        .def_readonly("protein_names", &DigestDB::protein_names)
        .def_readonly("target_peps_il", &DigestDB::target_peps_il)
        .def("n_sequences", [](const DigestDB& db) { return static_cast<int64_t>(db.sequences.size()); })
        .def("n_peptidoforms", [](const DigestDB& db) { return static_cast<int64_t>(db.peptidoforms.size()); })
        .def("get_sequences", [](const DigestDB& db, const std::vector<int32_t>& ids) {
            std::vector<std::string> out;
            out.reserve(ids.size());
            for (int32_t id : ids) out.push_back(db.sequences.at(static_cast<size_t>(id)));
            return out;
        })
        .def("all_sequences", [](const DigestDB& db) { return db.sequences; })
        .def("pep_prot_csr", [](const DigestDB& db) {
            return py::make_tuple(vec_to_np(db.pep_prot_offsets), vec_to_np(db.pep_prot_ids));
        })
        .def("sorted_masses", [](const DigestDB& db) { return vec_to_np(db.sorted_masses); })
        .def("peptidoform_summary", [](const DigestDB& db) {
            size_t n = db.peptidoforms.size();
            py::array_t<int32_t> sidx(n), pid(n), dr(n), op(n);
            py::array_t<double> nm(n);
            py::array_t<uint8_t> nmc(n);
            for (size_t i = 0; i < n; ++i) {
                sidx.mutable_at(i) = db.peptidoforms[i].seq_idx;
                pid.mutable_at(i) = db.peptidoforms[i].pair_id;
                dr.mutable_at(i) = db.peptidoforms[i].decoy_rank;
                op.mutable_at(i) = db.peptidoforms[i].orig_pep_id;
                nm.mutable_at(i) = db.peptidoforms[i].neutral_mass;
                nmc.mutable_at(i) = db.peptidoforms[i].missed;
            }
            return py::make_tuple(sidx, pid, dr, op, nm, nmc);
        });

    m.def("build_digest_db", &build_digest_db,
          py::arg("prot_names"), py::arg("prot_seqs"),
          py::arg("min_len"), py::arg("max_len"), py::arg("max_missed"),
          py::arg("n_decoys_per_target"),
          py::arg("var_ox_m"), py::arg("var_phospho_sty"), py::arg("var_pala"),
          py::arg("max_var_mods"), py::arg("static_carbam_c"), py::arg("tryptic_digest"),
          py::arg("n_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("analytical_irt", &analytical_irt);
    m.def("featurize_peptides_rt", [](const std::vector<std::string>& seqs) {
        py::ssize_t n = static_cast<py::ssize_t>(seqs.size());
        py::array_t<double> arr({n, py::ssize_t(257)});
        if (n > 0) {
            double* ptr = arr.mutable_data();
            py::gil_scoped_release rel;
            featurize_peptides_rt_seq(seqs, ptr);
        }
        return arr;
    });
    m.def("averagine_envelope3", &averagine_envelope3);

    m.def("search_dda", [](
        const SpectraRun& run, const DigestDB& db,
        double pre_tol_ppm, double pre_shift_ppm,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        int min_iso_err, int max_iso_err,
        int min_charge, int max_charge,
        int top_k_per_spec, bool static_carbam_c, bool include_phospho_nl, int n_threads,
        double pre_sigma_ppm, double frag_sigma_ppm, double frag_sigma_da,
        std::array<double, 4> iso_log_prior, int max_spectra, bool compute_ms1
    ) {
        std::vector<PsmHit> hits;
        {
            py::gil_scoped_release rel;
            hits = search_dda(run, db, pre_tol_ppm, pre_shift_ppm, frag_tol_ppm, frag_tol_da,
                              frag_shift_ppm, frag_shift_da, min_iso_err, max_iso_err,
                              min_charge, max_charge, top_k_per_spec, static_carbam_c,
                              include_phospho_nl, n_threads,
                              pre_sigma_ppm, frag_sigma_ppm, frag_sigma_da,
                              iso_log_prior, max_spectra, compute_ms1);
        }
        return hits_to_dict(hits);
    },
    py::arg("run"), py::arg("db"),
    py::arg("pre_tol_ppm"), py::arg("pre_shift_ppm"),
    py::arg("frag_tol_ppm"), py::arg("frag_tol_da"),
    py::arg("frag_shift_ppm"), py::arg("frag_shift_da"),
    py::arg("min_iso_err"), py::arg("max_iso_err"),
    py::arg("min_charge"), py::arg("max_charge"),
    py::arg("top_k_per_spec"), py::arg("static_carbam_c"), py::arg("include_phospho_nl"),
    py::arg("n_threads") = 0,
    py::arg("pre_sigma_ppm") = 0.0, py::arg("frag_sigma_ppm") = 0.0, py::arg("frag_sigma_da") = 0.0,
    py::arg("iso_log_prior") = std::array<double, 4>{0.0, 0.0, 0.0, 0.0},
    py::arg("max_spectra") = 0, py::arg("compute_ms1") = true);

    m.def("score_dia_window", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> win_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_global_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> frag_offsets,
        py::array_t<double, py::array::c_style | py::array::forcecast> frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads
    ) {
        std::vector<DiaPeakHit> hits;
        {
            py::gil_scoped_release rel;
            hits = score_dia_window(
                run,
                win_scans.data(), static_cast<int64_t>(win_scans.size()),
                ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()),
                static_cast<int64_t>(prec_mz.size()),
                prec_global_idx.data(), prec_mz.data(), prec_charge.data(),
                rt_lo.data(), rt_hi.data(),
                frag_offsets.data(), frag_mz.data(), frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads
            );
        }
        return dia_hits_to_dict(hits);
    }, py::arg("run"), py::arg("win_scans"), py::arg("ms1_scans"),
       py::arg("prec_global_idx"), py::arg("prec_mz"), py::arg("prec_charge"),
       py::arg("rt_lo"), py::arg("rt_hi"),
       py::arg("frag_offsets"), py::arg("frag_mz"), py::arg("frag_int"),
       py::arg("ms2_tol_ppm"), py::arg("ms2_shift_ppm"),
       py::arg("ms1_tol_ppm"), py::arg("ms1_shift_ppm"),
       py::arg("sigma_scans"), py::arg("top_p"), py::arg("n_threads") = 0);

    py::class_<MzInvertedIndex>(m, "DiaMs1Index")
        .def_readonly("n_scans", &MzInvertedIndex::n_scans);

    m.def("build_ms1_index", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans
    ) {
        py::gil_scoped_release rel;
        return build_ms1_inverted_index(run, ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()));
    });

    m.def("score_dia_window_indexed", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> win_scans,
        py::array_t<int8_t, py::array::c_style | py::array::forcecast> win_parity,
        const MzInvertedIndex& ms1_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_global_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> frag_offsets,
        py::array_t<double, py::array::c_style | py::array::forcecast> frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads, double raw_pick_mix,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_pair_id,
        py::bytes seq_buf,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> seq_off,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> use_xby,
        bool run_nnls,
        py::array_t<float, py::array::c_style | py::array::forcecast> prec_pred_rt,
        double rt_sigma,
        int min_frag_hits,
        double ms1_sig_ppm,
        bool pack_matrix,
        double ms2_sig_ppm
    ) {
        const int64_t np = static_cast<int64_t>(prec_mz.size());
        const int8_t* wp = (win_parity.size() == win_scans.size()) ? win_parity.data() : nullptr;
        const int32_t* ppid = (prec_pair_id.size() == np) ? prec_pair_id.data() : nullptr;
        const float* pprt = (prec_pred_rt.size() == np) ? prec_pred_rt.data() : nullptr;
        char* sbuf_raw = nullptr; py::ssize_t sbuf_len = 0;
        PYBIND11_BYTES_AS_STRING_AND_SIZE(seq_buf.ptr(), &sbuf_raw, &sbuf_len);
        const char* sbuf = (seq_off.size() > 1 && sbuf_len > 0) ? sbuf_raw : nullptr;
        const int32_t* soff = (sbuf != nullptr) ? seq_off.data() : nullptr;
        const uint8_t* ux = (use_xby.size() == np && sbuf != nullptr) ? use_xby.data() : nullptr;
        std::vector<DiaPeakHit> hits;
        {
            py::gil_scoped_release rel;
            hits = score_dia_window_indexed(
                run,
                win_scans.data(), static_cast<int64_t>(win_scans.size()),
                wp, ms1_idx, np,
                prec_global_idx.data(), prec_mz.data(), prec_charge.data(),
                rt_lo.data(), rt_hi.data(),
                frag_offsets.data(), frag_mz.data(), frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads, raw_pick_mix,
                ppid, sbuf, soff, ux, run_nnls, pprt, rt_sigma, min_frag_hits, ms2_sig_ppm
            );
        }
        return pack_matrix ? dia_hits_to_packed_dict(hits, ms2_tol_ppm, ms1_sig_ppm) : dia_hits_to_dict(hits);
    }, py::arg("run"), py::arg("win_scans"), py::arg("win_parity"), py::arg("ms1_idx"),
       py::arg("prec_global_idx"), py::arg("prec_mz"), py::arg("prec_charge"),
       py::arg("rt_lo"), py::arg("rt_hi"), py::arg("frag_offsets"),
       py::arg("frag_mz"), py::arg("frag_int"),
       py::arg("ms2_tol_ppm"), py::arg("ms2_shift_ppm"),
       py::arg("ms1_tol_ppm"), py::arg("ms1_shift_ppm"),
       py::arg("sigma_scans"), py::arg("top_p"), py::arg("n_threads") = 0,
       py::arg("raw_pick_mix") = 0.25,
       py::arg("prec_pair_id") = py::array_t<int32_t>(),
       py::arg("seq_buf") = py::bytes(),
       py::arg("seq_off") = py::array_t<int32_t>(),
       py::arg("use_xby") = py::array_t<uint8_t>(),
       py::arg("run_nnls") = true,
       py::arg("prec_pred_rt") = py::array_t<float>(),
       py::arg("rt_sigma") = 0.0,
       py::arg("min_frag_hits") = 3,
       py::arg("ms1_sig_ppm") = 5.0,
       py::arg("pack_matrix") = false,
       py::arg("ms2_sig_ppm") = 2.0);

    m.def("dia_packed_feature_names", []() {
        py::list out;
        for (py::ssize_t i = 0; i < kDiaPackedNFeat; ++i) out.append(std::string(kDiaPackedFeatNames[i]));
        return out;
    });

    m.def("fit_l2_logistic_irls_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        double lam,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta0,
        int max_iter, int n_threads, double neg_weight
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        const double* t0 = (theta0.size() == d_b + d_d + 1) ? theta0.data() : nullptr;
        IrlsResult res;
        {
            py::gil_scoped_release rel;
            res = fit_l2_logistic_irls_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                y.data(), mu.data(), inv_sd.data(), lam, t0, max_iter, n_threads, neg_weight
            );
        }
        return py::make_tuple(vec_to_np(res.theta), res.converged, res.n_iter);
    }, py::arg("X_base"), py::arg("X_dyn"), py::arg("idx"), py::arg("y"),
       py::arg("mu"), py::arg("inv_sd"), py::arg("lam"), py::arg("theta0"),
       py::arg("max_iter"), py::arg("n_threads"), py::arg("neg_weight") = 1.0);

    m.def("score_linear_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta,
        int n_threads
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_linear_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                mu.data(), inv_sd.data(), theta.data(), n_threads
            );
        }
        return vec_to_np(out);
    });

    m.def("fit_resmlp_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tr_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_tr,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> va_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_va,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta_lin,
        int hidden, double neg_weight, double lr, double weight_decay,
        int max_epochs, int patience, uint64_t seed, int n_threads
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        ResMlpResult res;
        {
            py::gil_scoped_release rel;
            res = fit_resmlp_indexed(
                X_base.data(), d_b, xd, d_d,
                tr_idx.data(), static_cast<int64_t>(tr_idx.size()), y_tr.data(),
                va_idx.data(), static_cast<int64_t>(va_idx.size()), y_va.data(),
                mu.data(), inv_sd.data(), theta_lin.data(),
                hidden, neg_weight, lr, weight_decay, max_epochs, patience, seed, n_threads
            );
        }
        return py::make_tuple(vec_to_np(res.params), res.base_val_loss, res.best_val_loss, res.best_epoch);
    });

    m.def("score_resmlp_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        py::array_t<double, py::array::c_style | py::array::forcecast> params,
        int hidden, int n_threads
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_resmlp_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                mu.data(), inv_sd.data(), params.data(), hidden, n_threads
            );
        }
        return vec_to_np(out);
    });

    m.def("compute_pair_rt_features", [](
        const std::vector<std::string>& seqs,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> irt
    ) {
        std::vector<double> flat;
        {
            py::gil_scoped_release rel;
            flat = compute_pair_rt_features(seqs, charge.data(), irt.data());
        }
        py::array_t<double> arr({static_cast<py::ssize_t>(seqs.size()), py::ssize_t(26)});
        if (!flat.empty()) std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(double));
        return arr;
    });

    m.def("score_ptm_isomers", [](
        const SpectraRun& run, int32_t spec_idx, const std::string& seq,
        const std::vector<int32_t>& candidate_sites, int k_mods, double mod_mass,
        bool include_nl_h3po4, int precursor_charge,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        bool static_carbam_c,
        const std::vector<int32_t>& fixed_var_pos,
        const std::vector<double>& fixed_var_mass
    ) {
        auto res = score_ptm_isomers(run, spec_idx, seq, candidate_sites, k_mods, mod_mass,
                                     include_nl_h3po4, precursor_charge, frag_tol_ppm, frag_tol_da,
                                     frag_shift_ppm, frag_shift_da, static_carbam_c,
                                     fixed_var_pos, fixed_var_mass);
        py::list out;
        for (const auto& r : res) {
            py::dict d;
            d["sites"] = r.sites;
            d["ll_total"] = r.ll_total;
            d["ll_site_det"] = r.ll_site_det;
            d["n_det_matched"] = r.n_det_matched;
            d["n_det_total"] = r.n_det_total;
            d["det_int_sum"] = r.det_int_sum;
            out.append(d);
        }
        return out;
    });

    py::class_<PtmFragModel>(m, "PtmFragModel")
        .def(py::init<>())
        .def("to_dict", [](const PtmFragModel& fm) {
            py::dict d;
            d["pi"] = std::vector<double>(fm.pi, fm.pi + 8);
            d["mu"] = std::vector<double>(fm.mu, fm.mu + 8);
            d["sd"] = std::vector<double>(fm.sd, fm.sd + 8);
            return d;
        });

    m.def("estimate_ptm_frag_model", &estimate_ptm_frag_model);

    m.def("score_ptm_isomers_bayes", [](
        const SpectraRun& run, int32_t spec_idx, const std::string& seq,
        const std::vector<int32_t>& candidate_sites, int k_mods, double mod_mass,
        bool include_nl_h3po4, int precursor_charge,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        bool static_carbam_c,
        const std::vector<int32_t>& fixed_var_pos,
        const std::vector<double>& fixed_var_mass,
        const PtmFragModel& model
    ) {
        auto res = score_ptm_isomers_bayes(run, spec_idx, seq, candidate_sites, k_mods, mod_mass,
                                           include_nl_h3po4, precursor_charge, frag_tol_ppm, frag_tol_da,
                                           frag_shift_ppm, frag_shift_da, static_carbam_c,
                                           fixed_var_pos, fixed_var_mass, model);
        py::list out;
        for (const auto& r : res) {
            py::dict d;
            d["sites"] = r.sites;
            d["ll_total"] = r.ll_total;
            d["ll_site_det"] = r.ll_site_det;
            d["n_det_matched"] = r.n_det_matched;
            d["n_det_total"] = r.n_det_total;
            d["det_int_sum"] = r.det_int_sum;
            out.append(d);
        }
        return out;
    });


    m.def("expand_library_with_decoys", [](
        const std::vector<std::string>& tgt_seq,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_pmz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tgt_charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_irt,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> tgt_foff,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_fmz,
        py::array_t<float, py::array::c_style | py::array::forcecast> tgt_fint,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_ftype,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> tgt_fnum,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_fz,
        int n_decoys_per_target, int n_threads
    ) {
        BuiltDecoyLib res;
        {
            py::gil_scoped_release rel;
            res = expand_library_with_decoys(
                tgt_seq, tgt_pmz.data(), tgt_charge.data(), tgt_irt.data(),
                tgt_foff.data(), tgt_fmz.data(), tgt_fint.data(),
                tgt_ftype.data(), tgt_fnum.data(), tgt_fz.data(),
                n_decoys_per_target, n_threads
            );
        }
        py::dict d;
        d["prec_mz"] = vec_to_np(res.prec_mz);
        d["charge"] = vec_to_np(res.charge);
        d["irt"] = vec_to_np(res.irt);
        d["pair_id"] = vec_to_np(res.pair_id);
        d["decoy_rank"] = vec_to_np(res.decoy_rank);
        d["orig_tgt_idx"] = vec_to_np(res.orig_tgt_idx);
        d["pep_seq"] = res.pep_seq;
        d["frag_offsets"] = vec_to_np(res.frag_offsets);
        d["frag_mz"] = vec_to_np(res.frag_mz);
        d["frag_int"] = vec_to_np(res.frag_int);
        return d;
    });


    m.def("compete_dia_fragments", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> pair_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> decoy_rank,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> run_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> strip_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_apex,
        py::array_t<double, py::array::c_style | py::array::forcecast> frag_areas,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> foff_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> fmz_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_ms2_tol_ppm,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_rt_tol_min,
        double sc_cut, double floor_sc, double max_sc, int min_unclaimed, int n_threads
    ) {
        if (frag_areas.ndim() != 2) throw std::runtime_error("frag_areas must be 2D");
        int64_t n = scores.size();
        int n_cols = static_cast<int>(frag_areas.shape(1));
        int n_runs = static_cast<int>(run_ms2_tol_ppm.size());
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = compete_dia_fragments_cpp(
                scores.data(), prec_idx.data(), pair_id.data(), decoy_rank.data(),
                run_idx.data(), strip_idx.data(), rt_apex.data(), frag_areas.data(),
                n, n_cols, foff_lib.data(), fmz_lib.data(),
                run_ms2_tol_ppm.data(), run_rt_tol_min.data(), n_runs,
                sc_cut, floor_sc, max_sc, min_unclaimed, n_threads
            );
        }
        return vec_to_np(out);
    });

    m.def("nnls", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> A,
        py::array_t<double, py::array::c_style | py::array::forcecast> b
    ) {
        if (A.ndim() != 2 || b.ndim() != 1) throw std::runtime_error("A must be 2D and b 1D");
        int m_rows = static_cast<int>(A.shape(0));
        int n_cols = static_cast<int>(A.shape(1));
        if (b.shape(0) != m_rows) throw std::runtime_error("A/b row count mismatch");
        std::vector<double> x;
        bool conv = false;
        int n_iter = 0;
        nnls_lawson_hanson(A.data(), m_rows, n_cols, b.data(), x, conv, n_iter);
        return py::make_tuple(vec_to_np(x), conv, n_iter);
    });
}
