"""Tests for v0.3.1 optional decoy_seed, derived anchor-tail RT window, and API stability."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

import cupella
from cupella import engine, library


def test_version_and_search_signature() -> None:
    assert cupella.__version__ == "0.3.1"
    params = list(inspect.signature(cupella.search).parameters.keys())
    assert len(params) == 8, f"Expected 8-arg cupella.search API, got {params}"


def test_decoy_seed_changes_decoys_not_targets(tmp_path: Path) -> None:
    tsv = tmp_path / "mini.tsv"
    rows = [
        "PrecursorMz\tPrecursorCharge\tModifiedPeptideSequence\tPeptideSequence\tNormalizedRetentionTime\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge",
    ]
    aas = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(123)
    seqs = ["".join(rng.choice(list(aas), size=9)) + ("K" if i % 2 == 0 else "R") for i in range(60)]
    for i, s in enumerate(seqs):
        pmz = 400.0 + i * 11.5
        for fn in (2, 3, 4, 5, 6):
            fmz = 120.0 if (i == 0 and fn == 2) else (1900.0 if (i == 0 and fn == 6) else 400.0 + fn * 140.0 + (i % 7) * 13.0)
            rows.append(f"{pmz}\t2\t{s}\t{s}\t{i * 1.5}\tP{i}\t{fmz}\t{1000.0 / fn}\ty\t{fn}\t1")
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    l_def = library.load_tsv_library(tsv, 3, 12, 1)
    l_0 = library.load_tsv_library(tsv, 3, 12, 1, decoy_seed=0)
    l_1 = library.load_tsv_library(tsv, 3, 12, 1, decoy_seed=0x123456789ABCDEF0)

    assert l_def.pep_seq == l_0.pep_seq
    assert np.array_equal(l_def.frag_mz, l_0.frag_mz)
    t0 = [s for s, dr in zip(l_0.pep_seq, l_0.decoy_rank) if dr == 0]
    t1 = [s for s, dr in zip(l_1.pep_seq, l_1.decoy_rank) if dr == 0]
    assert t0 == t1
    d0 = [s for s, dr in zip(l_0.pep_seq, l_0.decoy_rank) if dr > 0]
    d1 = [s for s, dr in zip(l_1.pep_seq, l_1.decoy_rank) if dr > 0]
    assert d0 != d1


def test_derived_anchor_tail_rt_window() -> None:
    rng = np.random.default_rng(7)
    irt = np.linspace(0.0, 100.0, 400)
    rt = 10.0 + 0.8 * irt + rng.normal(0.0, 0.2, size=400)
    rt[::80] += 6.0
    mod = engine._fit_dia_rt_model(irt, rt, 0.0, 100.0, None)
    assert mod.valid
    assert mod.tail_half_min > 5.0 * mod.sigma_rt
    lo, hi = mod.window_pairs(np.array([50.0]), None, n_sigma=5.0)
    assert float(hi[0] - lo[0]) >= 2.0 * mod.tail_half_min - 1e-4
