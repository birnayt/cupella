"""Regression tests for RT-order invariance of MS1 scans in DDA and DIA."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import twin


def _write_mzml(path: Path, spectra: list[dict]) -> None:
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml">',
        '  <run id="r1">',
        f'    <spectrumList count="{len(spectra)}">',
    ]
    for idx, sp in enumerate(spectra):
        mz_arr = np.asarray(sp["mz"], dtype=np.float64)
        int_arr = np.asarray(sp["intensity"], dtype=np.float32)
        mz_b64 = base64.b64encode(mz_arr.tobytes()).decode("ascii")
        int_b64 = base64.b64encode(int_arr.tobytes()).decode("ascii")
        ms_level = int(sp["ms_level"])
        rt_min = float(sp["rt_min"])
        lines.append(f'      <spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{mz_arr.size}">')
        lines.append(f'        <cvParam accession="MS:1000511" name="ms level" value="{ms_level}"/>')
        lines.append('        <scanList count="1"><scan>')
        lines.append(
            f'          <cvParam accession="MS:1000016" name="scan start time" value="{rt_min:.6f}" '
            f'unitAccession="UO:0000031" unitName="minute"/>'
        )
        lines.append('        </scan></scanList>')
        if ms_level == 2:
            pmz = float(sp["precursor_mz"])
            iso_t = float(sp.get("iso_target", pmz))
            iso_lo = float(sp.get("iso_lo", 0.0))
            iso_hi = float(sp.get("iso_hi", 0.0))
            z = int(sp.get("charge", 2))
            lines.append('        <precursorList count="1"><precursor>')
            lines.append('          <isolationWindow>')
            lines.append(f'            <cvParam accession="MS:1000827" value="{iso_t:.6f}"/>')
            lines.append(f'            <cvParam accession="MS:1000828" value="{iso_lo:.6f}"/>')
            lines.append(f'            <cvParam accession="MS:1000829" value="{iso_hi:.6f}"/>')
            lines.append('          </isolationWindow>')
            lines.append('          <selectedIonList count="1"><selectedIon>')
            lines.append(f'            <cvParam accession="MS:1000744" value="{pmz:.6f}"/>')
            lines.append(f'            <cvParam accession="MS:1000041" value="{z}"/>')
            lines.append('          </selectedIon></selectedIonList>')
            lines.append('        </precursor></precursorList>')
        lines.append('        <binaryDataArrayList count="2">')
        lines.append('          <binaryDataArray>')
        lines.append('            <cvParam accession="MS:1000514" name="m/z array"/>')
        lines.append('            <cvParam accession="MS:1000523" name="64-bit float"/>')
        lines.append('            <cvParam accession="MS:1000576" name="no compression"/>')
        lines.append(f'            <binary>{mz_b64}</binary>')
        lines.append('          </binaryDataArray>')
        lines.append('          <binaryDataArray>')
        lines.append('            <cvParam accession="MS:1000515" name="intensity array"/>')
        lines.append('            <cvParam accession="MS:1000521" name="32-bit float"/>')
        lines.append('            <cvParam accession="MS:1000576" name="no compression"/>')
        lines.append(f'            <binary>{int_b64}</binary>')
        lines.append('          </binaryDataArray>')
        lines.append('        </binaryDataArrayList>')
        lines.append('      </spectrum>')
    lines.extend(['    </spectrumList>', '  </run>', '</mzML>'])
    path.write_text("\n".join(lines), encoding="utf-8")


def test_dda_ms1_xic_invariant_to_ms1_scan_order(tmp_path: Path) -> None:
    """Reversing MS1 scan order in mzML must produce identical DDA MS1 envelope and intensity."""
    seq = "ELVISLIVESK"
    pm = twin.MASS_H2O + sum(twin.AA[c] for c in seq)
    pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
    step = 1.0033548378 / 2.0

    frags = []
    pref = 0.0
    for j, c in enumerate(seq):
        pref += twin.AA[c]
        if 1 <= j < len(seq) - 1:
            frags.append((pref + twin.MASS_PROTON, 5000.0))
            frags.append((pm - pref + twin.MASS_PROTON, 8000.0))
    frags.sort()
    frag_mz = [m for m, _ in frags]
    frag_in = [v for _, v in frags]

    ms1_specs = []
    for k, rt in enumerate(np.linspace(1.0, 3.0, 21)):
        amp = float(1e6 * np.exp(-0.5 * ((rt - 2.0) / 0.15) ** 2))
        ms1_specs.append({
            "ms_level": 1,
            "rt_min": float(rt),
            "mz": [pmz, pmz + step, pmz + 2.0 * step],
            "intensity": [amp, 0.55 * amp, 0.15 * amp],
        })
    ms2_spec = {
        "ms_level": 2,
        "rt_min": 2.0,
        "precursor_mz": pmz,
        "charge": 2,
        "mz": frag_mz,
        "intensity": frag_in,
    }

    p_fwd = tmp_path / "fwd.mzML"
    p_rev = tmp_path / "rev.mzML"
    _write_mzml(p_fwd, ms1_specs + [ms2_spec])
    _write_mzml(p_rev, list(reversed(ms1_specs)) + [ms2_spec])

    db = ext.build_digest_db(["P1"], [seq], 7, 30, 0, 1, False, False, False, 0, True, True, 1)
    h_fwd = ext.search_dda(
        ext.read_mzml(str(p_fwd), 1), db, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 1, 4, 2, True, False, 1
    )
    h_rev = ext.search_dda(
        ext.read_mzml(str(p_rev), 1), db, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 1, 4, 2, True, False, 1
    )

    assert len(h_fwd["ms1_log_int"]) > 0 and len(h_rev["ms1_log_int"]) == len(h_fwd["ms1_log_int"])
    np.testing.assert_allclose(h_fwd["ms1_log_int"], h_rev["ms1_log_int"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(h_fwd["ms1_iso_cos"], h_rev["ms1_iso_cos"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(h_fwd["ms1_ppm"], h_rev["ms1_ppm"], rtol=0.0, atol=1e-6)


def test_dia_ms1_area_invariant_to_ms1_scan_order(tmp_path: Path) -> None:
    """Reversing MS1 scan order must produce identical DIA MS1 XIC area and correlation."""
    pmz = 550.25
    step = 1.0033548378 / 2.0
    fmz = np.array([300.1, 400.2, 500.3, 600.4, 700.5, 800.6], dtype=np.float64)
    fint = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32)

    rts = np.linspace(10.0, 12.0, 21)
    ms1_specs = []
    ms2_specs = []
    for rt in rts:
        amp = float(5e5 * np.exp(-0.5 * ((rt - 11.0) / 0.15) ** 2)) + 100.0
        ms1_specs.append({
            "ms_level": 1,
            "rt_min": float(rt),
            "mz": [pmz, pmz + step, pmz + 2.0 * step],
            "intensity": [amp, 0.55 * amp, 0.15 * amp],
        })
        ms2_specs.append({
            "ms_level": 2,
            "rt_min": float(rt),
            "precursor_mz": 550.0,
            "iso_target": 550.0,
            "iso_lo": 15.0,
            "iso_hi": 15.0,
            "mz": fmz.tolist(),
            "intensity": (fint * amp * 0.2).tolist(),
        })

    p_fwd = tmp_path / "dia_fwd.mzML"
    p_rev = tmp_path / "dia_rev.mzML"
    _write_mzml(p_fwd, ms1_specs + ms2_specs)
    _write_mzml(p_rev, list(reversed(ms1_specs)) + ms2_specs)

    def _run_dia(p: Path):
        run = ext.read_mzml(str(p), 1)
        meta = run.metadata()
        ms_lvl = np.asarray(meta["ms_level"])
        ms1_s = np.flatnonzero(ms_lvl == 1).astype(np.int32)
        ms2_s = np.flatnonzero(ms_lvl == 2).astype(np.int32)
        return ext.score_dia_window(
            run,
            ms2_s,
            ms1_s,
            np.array([0], dtype=np.int32),
            np.array([pmz], dtype=np.float64),
            np.array([2], dtype=np.int32),
            np.array([10.0], dtype=np.float32),
            np.array([12.0], dtype=np.float32),
            np.array([0, 6], dtype=np.int64),
            fmz,
            fint,
            20.0,
            0.0,
            15.0,
            0.0,
            1.5,
            1,
            1,
        )

    out_fwd = _run_dia(p_fwd)
    out_rev = _run_dia(p_rev)
    assert len(out_fwd["ms1_area"]) > 0 and len(out_rev["ms1_area"]) == len(out_fwd["ms1_area"])
    assert float(out_fwd["ms1_area"][0]) > 0.0
    np.testing.assert_allclose(out_fwd["ms1_area"], out_rev["ms1_area"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_fwd["ms1_bg_snr"], out_rev["ms1_bg_snr"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_fwd["ms1_ppm"], out_rev["ms1_ppm"], rtol=1e-6, atol=1e-6)

    # Also test seeded random permutation with interleaved MS1/MS2 scans
    rng = np.random.default_rng(12345)
    interleaved = []
    perm = rng.permutation(len(ms1_specs)).tolist()
    for i, pi in enumerate(perm):
        interleaved.append(ms1_specs[pi])
        interleaved.append(ms2_specs[i])
    p_shuf = tmp_path / "dia_shuf.mzML"
    _write_mzml(p_shuf, interleaved)
    out_shuf = _run_dia(p_shuf)
    np.testing.assert_allclose(out_fwd["ms1_area"], out_shuf["ms1_area"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_fwd["ms1_bg_snr"], out_shuf["ms1_bg_snr"], rtol=1e-6, atol=1e-6)

    # Bounds check on out-of-range MS1 scan index
    run_fwd = ext.read_mzml(str(p_fwd), 1)
    with pytest.raises(IndexError):
        ext.build_ms1_index(run_fwd, np.array([-1], dtype=np.int32))
    with pytest.raises(IndexError):
        ext.build_ms1_index(run_fwd, np.array([99999], dtype=np.int32))
