"""Regression tests for mzML/MGF I/O contracts (zero spectra, float32 bounds, hex tokens)."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import cli


def _write_f64_mzml(path: Path, mzs: list[float], ints: list[float]) -> None:
    mz_b64 = base64.b64encode(np.asarray(mzs, dtype=np.float64).tobytes()).decode("ascii")
    int_b64 = base64.b64encode(np.asarray(ints, dtype=np.float64).tobytes()).decode("ascii")
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml"><run id="r1"><spectrumList count="1">\n'
        f'<spectrum index="0" id="scan=1" defaultArrayLength="{len(mzs)}">\n'
        '<cvParam accession="MS:1000511" value="2"/>\n'
        '<scanList count="1"><scan><cvParam accession="MS:1000016" value="1.0" unitAccession="UO:0000031"/></scan></scanList>\n'
        '<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>'
        '<cvParam accession="MS:1000744" value="500.0"/><cvParam accession="MS:1000041" value="2"/>'
        '</selectedIon></selectedIonList></precursor></precursorList>\n'
        '<binaryDataArrayList count="2">\n'
        f'<binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/>'
        f'<cvParam accession="MS:1000576"/><binary>{mz_b64}</binary></binaryDataArray>\n'
        f'<binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/>'
        f'<cvParam accession="MS:1000576"/><binary>{int_b64}</binary></binaryDataArray>\n'
        '</binaryDataArrayList></spectrum></spectrumList></run></mzML>\n'
    )
    path.write_text(xml, encoding="utf-8")


def test_zero_spectra_mzml_rejected_with_exit_2(tmp_path: Path) -> None:
    """Zero-spectra mzML must raise in read_mzml and exit 2 in CLI (matching CLAIM.md)."""
    mzml = tmp_path / "empty.mzML"
    mzml.write_text(
        '<?xml version="1.0"?><mzML><run id="r"><spectrumList count="0"></spectrumList></run></mzML>',
        encoding="utf-8",
    )
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero spectra"):
        ext.read_mzml(str(mzml), 1)
    assert cli.main(["search", str(mzml), "--fasta", str(fa), "--out", str(tmp_path / "out")]) == 2


def test_mzml_float64_intensity_overflow_and_underflow_filtered(tmp_path: Path) -> None:
    """64-bit mzML intensities overflowing (>FLT_MAX) or underflowing to 0 in float32 must be filtered."""
    mzml = tmp_path / "f64_extreme.mzML"
    _write_f64_mzml(mzml, [100.0, 200.0, 300.0, 400.0], [1e40, 1e-50, 500.0, np.inf])
    run = ext.read_mzml(str(mzml), 1)
    assert run.n_spectra == 1
    mzs, ints = run.spectrum_peaks(0)
    np.testing.assert_allclose(mzs, [300.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ints, [500.0], rtol=0.0, atol=1e-6)


def test_mgf_rejects_float32_intensity_overflow_and_drops_underflow(tmp_path: Path) -> None:
    """MGF must reject intensities exceeding FLT_MAX and skip sub-float32 underflows."""
    bad = tmp_path / "ovf.mgf"
    bad.write_text(
        "BEGIN IONS\nTITLE=ovf\nPEPMASS=500.0 100\nCHARGE=2+\n200.0 1e40\nEND IONS\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        ext.read_mgf(str(bad))

    und = tmp_path / "und.mgf"
    und.write_text(
        "BEGIN IONS\nTITLE=und\nPEPMASS=500.0 100\nCHARGE=2+\n200.0 1e-50\n300.0 100.0\nEND IONS\n",
        encoding="utf-8",
    )
    run = ext.read_mgf(str(und))
    mzs, ints = run.spectrum_peaks(0)
    np.testing.assert_allclose(mzs, [300.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ints, [100.0], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    "body",
    [
        "PEPMASS=+0x1F4 100\n200.0 100.0\n",
        "PEPMASS=500.0 0x64\n200.0 100.0\n",
        "PEPMASS=500.0 100\n0x1F4 100.0\n",
        "PEPMASS=500.0 100\n200.0 0x64\n",
    ],
)
def test_mgf_rejects_hex_literals_in_pepmass_and_peaks(tmp_path: Path, body: str) -> None:
    """Hex float literals must be rejected across PEPMASS (m/z, intensity) and peak lines."""
    mgf = tmp_path / "hex.mgf"
    mgf.write_text(f"BEGIN IONS\nTITLE=hex\n{body}END IONS\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="[Hh]ex"):
        ext.read_mgf(str(mgf))
