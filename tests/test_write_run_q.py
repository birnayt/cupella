"""Regression tests ensuring CupellaResult.write() retains run_precursor_q-passing DIA rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cupella import engine


def _make_result(psms: pd.DataFrame, *, mode: str = "dia", fdr_target: float = 0.01) -> engine.CupellaResult:
    return engine.CupellaResult(
        mode=mode,
        psms=psms,
        peptides=pd.DataFrame({"sequence": ["PEPA", "PEPD"], "is_target": [True, False], "peptide_q": [0.005, 0.30]}),
        proteins=pd.DataFrame({"protein_group": ["P1"], "is_target": [True], "protein_q": [0.005]}),
        ptm_sites=pd.DataFrame(columns=["sequence"]),
        protein_matrix=pd.DataFrame({"r1": [10.0]}, index=pd.Index(["P1"], name="protein_group")),
        precursor_counts=pd.DataFrame({"r1": [1]}, index=pd.Index(["P1"], name="protein_group")),
        run_metadata=pd.DataFrame({"mode": [mode]}, index=pd.Index(["r1"], name="run_id")),
        diagnostics={"fdr_target": fdr_target},
    )


def test_write_default_retains_run_precursor_q_hits(tmp_path: Path) -> None:
    """Compact DIA psms.tsv keeps rows passing run_precursor_q <= eff_max_q even if precursor_q > eff_max_q."""
    psms = pd.DataFrame({
        "run_id": ["r1", "r2", "r3", "r4", "r5"],
        "sequence": ["PEPA", "PEPA", "PEPB", "PEPC", "PEPD"],
        "is_target": [True, True, False, True, False],
        "precursor_q": [0.005, 0.005, 0.08, 0.08, 0.30],
        "run_precursor_q": [0.005, 0.80, 0.005, 0.005, 0.40],
        "protein_q": [0.005, 0.005, 0.02, 0.01, 0.80],
        "proteins": ["P1", "P1", "DECOY_1|P1", "P2", "DECOY_1|P3"],
    })
    res = _make_result(psms)
    out_def = tmp_path / "compact"
    res.write(out_def)
    written = pd.read_csv(out_def / "psms.tsv", sep="\t")
    assert set(written["sequence"].tolist()) == {"PEPA", "PEPB", "PEPC"}
    assert len(written) == 4
    assert res.diagnostics["output_max_q"] == 0.05
    assert res.diagnostics["n_psms_written"] == 4
    assert res.diagnostics["n_psms_total"] == 5

    # write_all=True still writes every row unchanged.
    out_all = tmp_path / "all"
    res.write(out_all, write_all=True)
    assert len(pd.read_csv(out_all / "psms.tsv", sep="\t")) == 5

    # Filtering with NaN in precursor_q retains run_precursor_q hits; NaN in run_precursor_q retains precursor_q hits.
    psms_nan = psms.copy()
    psms_nan.loc[1, "run_precursor_q"] = np.nan
    psms_nan.loc[3, "precursor_q"] = np.nan
    out_nan = tmp_path / "compact_nan"
    _make_result(psms_nan).write(out_nan)
    written_nan = pd.read_csv(out_nan / "psms.tsv", sep="\t")
    assert len(written_nan) == 4
    assert "PEPC" in set(written_nan["sequence"].tolist())
    assert "PEPD" not in set(written_nan["sequence"].tolist())

    # String/object dtype in run_precursor_q coerces safely.
    psms_obj = psms.copy()
    psms_obj["run_precursor_q"] = pd.Series(["0.005", "bad", "0.005", "0.005", "0.40"], dtype=object)
    out_obj = tmp_path / "compact_obj"
    _make_result(psms_obj).write(out_obj)
    assert len(pd.read_csv(out_obj / "psms.tsv", sep="\t")) == 4


def test_write_default_single_run_and_dda_unchanged(tmp_path: Path) -> None:
    """When run_precursor_q == precursor_q (R=1 DIA) or in DDA mode, row selection is unchanged."""
    psms_dia = pd.DataFrame({
        "run_id": ["r1"] * 3,
        "sequence": ["A", "B", "C"],
        "is_target": [True, False, True],
        "precursor_q": [0.004, 0.04, 0.12],
        "run_precursor_q": [0.004, 0.04, 0.12],
    })
    out_dia = tmp_path / "dia_r1"
    _make_result(psms_dia, mode="dia").write(out_dia)
    assert set(pd.read_csv(out_dia / "psms.tsv", sep="\t")["sequence"].tolist()) == {"A", "B"}

    psms_dda = pd.DataFrame({
        "run_id": ["r1"] * 2,
        "sequence": ["X", "Y"],
        "is_target": [True, False],
        "spectrum_q": [0.01, 0.20],
        "run_precursor_q": [0.01, 0.01],
    })
    out_dda = tmp_path / "dda"
    _make_result(psms_dda, mode="dda").write(out_dda)
    assert set(pd.read_csv(out_dda / "psms.tsv", sep="\t")["sequence"].tolist()) == {"X"}
