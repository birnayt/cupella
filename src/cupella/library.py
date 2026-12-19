"""FASTA and spectral library loading with collision-free paired decoy generation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


AA_MASS = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427,
    "P": 97.05276384885, "V": 99.06841391299, "T": 101.04767846841,
    "C": 103.00918478471 + 57.02146372057, "I": 113.08406397713,
    "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383,
    "Q": 128.05857750528, "K": 128.09496301400, "E": 129.04259308797,
    "M": 131.04048491299, "H": 137.05891185750, "F": 147.06841391299,
    "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
}
MASS_H2O = 18.01056468403
MASS_PROTON = 1.007276466621
MASS_OX = 15.99491461957
MASS_PHOS = 79.96633089


def read_fasta(path: str | Path) -> tuple[list[str], list[str]]:
    """Read protein FASTA into (names, uppercase_sequences)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"FASTA file not found: {p}")
    names: list[str] = []
    seqs: list[str] = []
    cur_name: str | None = None
    buf: list[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_name is not None:
                    names.append(cur_name)
                    seqs.append("".join(buf).upper())
                hdr = ln[1:].strip()
                cur_name = hdr.split()[0] if hdr else f"prot_{len(names)}"
                buf = []
            else:
                buf.append(ln)
    if cur_name is not None:
        names.append(cur_name)
        seqs.append("".join(buf).upper())
    if not names:
        raise ValueError(f"FASTA file contains zero sequences: {p}")
    return names, seqs


def strip_mod_seq(mod_seq: str) -> str:
    return re.sub(r"\[[^\]]*\]|\([^)]*\)", "", mod_seq).replace("_", "")


def _mutate_decoy_seq(seq: str, k: int) -> str:
    """Deterministic KR-preserving residue permutation (reverse/swap/shuffle) for decoy library."""
    if len(seq) < 4:
        return seq[::-1]
    keep_c = seq[-1] in ("K", "R")
    core = list(seq[:-1] if keep_c else seq)
    digest = hashlib.sha256(f"{seq.replace('I','L')}#{k}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    rng.shuffle(core)
    return "".join(core) + (seq[-1] if keep_c else "")


def theoretical_by_mz(seq: str, charge: int, ion_type: str, ion_num: int, ion_z: int = 1,
                      mod_offsets: dict[int, float] | None = None) -> float:
    L = len(seq)
    if ion_num <= 0 or ion_num >= L:
        return -1.0
    m = 0.0
    if ion_type == "b":
        for i in range(ion_num):
            rm = AA_MASS.get(seq[i])
            if rm is None:
                return -1.0
            m += rm
            if mod_offsets and i in mod_offsets:
                m += mod_offsets[i]
        return (m + ion_z * MASS_PROTON) / ion_z
    else:
        for i in range(L - ion_num, L):
            rm = AA_MASS.get(seq[i])
            if rm is None:
                return -1.0
            m += rm
            if mod_offsets and i in mod_offsets:
                m += mod_offsets[i]
        return (m + MASS_H2O + ion_z * MASS_PROTON) / ion_z


@dataclass
class SpectralLibrary:
    """Compact CSR spectral library holding targets and m paired decoys (exact parity)."""
    n_prec: int
    n_decoys_per_target: int
    precursor_mz: np.ndarray     # (n_prec,) float64
    charge: np.ndarray           # (n_prec,) int32
    irt: np.ndarray              # (n_prec,) float64
    pair_id: np.ndarray          # (n_prec,) int32
    decoy_rank: np.ndarray       # (n_prec,) int32 (0=target, 1..m=decoy)
    pep_seq: list[str]           # stripped sequence
    mod_seq: list[str]
    proteins: list[str]
    frag_offsets: np.ndarray     # (n_prec+1,) int64
    frag_mz: np.ndarray          # (n_frag,) float64
    frag_int: np.ndarray         # (n_frag,) float32


def _read_tsv_columns(path: Path, usecols: list[str]) -> tuple[dict[str, np.ndarray], int]:
    """Read only required TSV columns into numpy arrays (pyarrow when available, else pandas)."""
    unique_cols = list(dict.fromkeys(usecols))
    try:
        import pyarrow.csv as pacsv  # type: ignore

        tbl = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(use_threads=True),
            parse_options=pacsv.ParseOptions(delimiter="\t"),
            convert_options=pacsv.ConvertOptions(include_columns=unique_cols),
        )
        n = tbl.num_rows
        return {c: tbl[c].to_numpy(zero_copy_only=False) for c in unique_cols}, n
    except ImportError:
        df = pd.read_csv(path, sep="\t", usecols=unique_cols, low_memory=False)
        return {c: df[c].to_numpy() for c in unique_cols}, len(df)


def load_tsv_library(
    path: str | Path,
    n_decoys_per_target: int = 3,
    max_frags_per_prec: int = 12,
    n_threads: int = 0,
) -> SpectralLibrary:
    """Fast deterministic loader for DIA-NN / OpenSWATH / AlphaDIA TSV spectral libraries."""
    from . import _cupella_ext as ext

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Spectral library not found: {p}")
    header_cols = pd.read_csv(p, sep="\t", nrows=0).columns.tolist()
    col_map = {c.lower(): c for c in header_cols}

    def pick(*opts: str) -> str:
        for o in opts:
            if o.lower() in col_map:
                return col_map[o.lower()]
        raise ValueError(f"Spectral library missing required column (tried {opts}; got {header_cols})")

    c_pmz = pick("PrecursorMz", "precursor_mz")
    c_fmz = pick("ProductMz", "FragmentMz", "product_mz", "fragment_mz")
    c_fint = pick("LibraryIntensity", "RelativeIntensity", "library_intensity", "fragment_intensity")
    c_z = pick("PrecursorCharge", "precursor_charge", "charge")
    c_mseq = pick("ModifiedPeptideSequence", "ModifiedPeptide", "Modified.Sequence", "modified_sequence", "PeptideSequence", "sequence")
    c_strip = col_map.get("strippedpeptide") or col_map.get("peptidesequence")
    c_irt = next((col_map[o] for o in ("normalizedretentiontime", "tr_recalibrated", "irt", "rt") if o in col_map), None)
    c_prot = next((col_map[o] for o in ("proteinid", "proteinname", "protein.ids", "uniprotid", "proteins", "protein") if o in col_map), None)
    c_decoy = next((col_map[o] for o in ("decoy",) if o in col_map), None)
    c_ftype = next((col_map[o] for o in ("fragmenttype", "fragmentiontype", "fragment_type") if o in col_map), None)
    c_fnum = next((col_map[o] for o in ("fragmentseriesnumber", "fragmentnumber", "fragment_number") if o in col_map), None)
    c_fz = next((col_map[o] for o in ("fragmentcharge", "fragment_charge") if o in col_map), None)

    need_cols = [c_pmz, c_fmz, c_fint, c_z, c_mseq]
    for opt_c in (c_strip, c_irt, c_prot, c_decoy, c_ftype, c_fnum, c_fz):
        if opt_c is not None:
            need_cols.append(opt_c)

    cols, n_rows = _read_tsv_columns(p, need_cols)
    if n_rows == 0 or max_frags_per_prec <= 0:
        return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                               np.array([], np.int32), np.array([], np.int32), [], [], [],
                               np.array([0], np.int64), np.array([]), np.array([], np.float32))

    if c_decoy is not None:
        dec_arr = np.asarray(cols[c_decoy])
        keep_t = dec_arr == 0
        if not bool(keep_t.all()):
            cols = {k: v[keep_t] for k, v in cols.items()}
            n_rows = int(keep_t.sum())
            if n_rows == 0:
                return SpectralLibrary(0, n_decoys_per_target, np.array([]), np.array([], np.int32), np.array([]),
                                       np.array([], np.int32), np.array([], np.int32), [], [], [],
                                       np.array([0], np.int64), np.array([]), np.array([], np.float32))

    mseq_raw = cols[c_mseq]
    if mseq_raw.dtype.kind not in ("O", "U", "S"):
        mseq_raw = mseq_raw.astype(str)
    z_raw = np.asarray(cols[c_z], dtype=np.int32)
    fmz_raw = np.asarray(cols[c_fmz], dtype=np.float64)
    fint_raw = np.maximum(0.0, np.asarray(cols[c_fint], dtype=np.float32))
    # Preserve raw intensity sign/value for exact tie ordering (matches previous pandas sort on c_fint)
    fint_sort = np.asarray(cols[c_fint], dtype=np.float64)

    # Fast path when transitions of each (mod_seq, charge) are already stored contiguously (standard TSVs)
    if n_rows > 1:
        same_adj = (mseq_raw[1:] == mseq_raw[:-1]) & (z_raw[1:] == z_raw[:-1])
        run_starts = np.empty(int((~same_adj).sum()) + 1, dtype=np.int64)
        run_starts[0] = 0
        run_starts[1:] = np.flatnonzero(~same_adj) + 1
    else:
        same_adj = np.empty(0, dtype=bool)
        run_starts = np.array([0], dtype=np.int64)

    n_runs = run_starts.size
    run_mseq_l = [str(v) for v in mseq_raw[run_starts].tolist()]
    run_z_l = z_raw[run_starts].tolist()
    run_keys = [f"{ms}_{zv}" for ms, zv in zip(run_mseq_l, run_z_l)]
    is_contiguous = (len(set(run_keys)) == n_runs)

    if is_contiguous:
        run_ends = np.empty(n_runs, dtype=np.int64)
        run_ends[:-1] = run_starts[1:]
        run_ends[-1] = n_rows
        run_lens = run_ends - run_starts
        already_ordered = (n_rows <= 1) or bool(np.all(
            (fint_sort[:-1][same_adj] > fint_sort[1:][same_adj])
            | ((fint_sort[:-1][same_adj] == fint_sort[1:][same_adj]) & (fmz_raw[:-1][same_adj] <= fmz_raw[1:][same_adj]))
        ))
        if already_ordered:
            # Slice top max_frags_per_prec directly in O(n_rows)
            keep_lens = np.minimum(run_lens, int(max_frags_per_prec))
            if bool((keep_lens == run_lens).all()):
                # Every group fits within max_frags_per_prec
                g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
                if g_ord == list(range(n_runs)):
                    keep_idx = None
                    starts = run_starts
                    foff = np.empty(n_runs + 1, dtype=np.int64)
                    foff[0] = 0
                    np.cumsum(keep_lens, out=foff[1:])
                    tgt_mseq = run_mseq_l
                else:
                    g_ord_a = np.asarray(g_ord, dtype=np.int64)
                    kl_s = keep_lens[g_ord_a]
                    foff = np.empty(n_runs + 1, dtype=np.int64)
                    foff[0] = 0
                    np.cumsum(kl_s, out=foff[1:])
                    tot_k = int(foff[-1])
                    keep_idx = np.repeat(run_starts[g_ord_a], kl_s) + (np.arange(tot_k, dtype=np.int64) - np.repeat(foff[:-1], kl_s))
                    starts = run_starts[g_ord_a]
                    tgt_mseq = [run_mseq_l[i] for i in g_ord]
            else:
                g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
                g_ord_a = np.asarray(g_ord, dtype=np.int64)
                kl_s = keep_lens[g_ord_a]
                foff = np.empty(n_runs + 1, dtype=np.int64)
                foff[0] = 0
                np.cumsum(kl_s, out=foff[1:])
                tot_k = int(foff[-1])
                keep_idx = np.repeat(run_starts[g_ord_a], kl_s) + (np.arange(tot_k, dtype=np.int64) - np.repeat(foff[:-1], kl_s))
                starts = run_starts[g_ord_a]
                tgt_mseq = [run_mseq_l[i] for i in g_ord]
        else:
            gid = np.repeat(np.arange(n_runs, dtype=np.int64), run_lens)
            g_ord = sorted(range(n_runs), key=run_keys.__getitem__)
            old_to_new = np.empty(n_runs, dtype=np.int64)
            old_to_new[np.asarray(g_ord, dtype=np.int64)] = np.arange(n_runs, dtype=np.int64)
            gid_s = old_to_new[gid]
            ord_r = np.lexsort((fmz_raw, -fint_sort, gid_s))
            lens_s = run_lens[np.asarray(g_ord, dtype=np.int64)]
            off_s = np.empty(n_runs + 1, dtype=np.int64)
            off_s[0] = 0
            np.cumsum(lens_s, out=off_s[1:])
            pos_in_g = np.arange(n_rows, dtype=np.int64) - np.repeat(off_s[:-1], lens_s)
            keep_idx = ord_r[pos_in_g < max_frags_per_prec]
            kl_s = np.minimum(lens_s, int(max_frags_per_prec))
            foff = np.empty(n_runs + 1, dtype=np.int64)
            foff[0] = 0
            np.cumsum(kl_s, out=foff[1:])
            starts = keep_idx[foff[:-1]]
            tgt_mseq = [run_mseq_l[i] for i in g_ord]
    else:
        # General fallback for arbitrarily shuffled/interleaved TSV rows
        keys_s = pd.Series(mseq_raw).astype(str) + "_" + pd.Series(z_raw).astype(str)
        codes, uniques = pd.factorize(keys_s, sort=True)
        ord_r = np.lexsort((fmz_raw, -fint_sort, codes.astype(np.int64)))
        n_grp = len(uniques)
        lens_s = np.bincount(codes, minlength=n_grp).astype(np.int64)
        off_s = np.empty(n_grp + 1, dtype=np.int64)
        off_s[0] = 0
        np.cumsum(lens_s, out=off_s[1:])
        pos_in_g = np.arange(n_rows, dtype=np.int64) - np.repeat(off_s[:-1], lens_s)
        keep_idx = ord_r[pos_in_g < max_frags_per_prec]
        kl_s = np.minimum(lens_s, int(max_frags_per_prec))
        foff = np.empty(n_grp + 1, dtype=np.int64)
        foff[0] = 0
        np.cumsum(kl_s, out=foff[1:])
        starts = keep_idx[foff[:-1]]
        tgt_mseq = [str(v) for v in mseq_raw[starts].tolist()]

    n_tgt = starts.size
    if c_strip is not None:
        tgt_seq = [str(v) for v in cols[c_strip][starts].tolist()]
    else:
        tgt_seq = [strip_mod_seq(ms) for ms in tgt_mseq]
    tgt_pmz = np.asarray(cols[c_pmz][starts], dtype=np.float64)
    tgt_z = z_raw[starts].astype(np.int32, copy=False)
    tgt_irt = np.asarray(cols[c_irt][starts], dtype=np.float64) if c_irt is not None else np.zeros(n_tgt, dtype=np.float64)
    tgt_prot = [str(v) for v in cols[c_prot][starts].tolist()] if c_prot is not None else ["UNKNOWN"] * n_tgt

    fmz = fmz_raw if keep_idx is None else np.ascontiguousarray(fmz_raw[keep_idx], dtype=np.float64)
    fint = fint_raw if keep_idx is None else np.ascontiguousarray(fint_raw[keep_idx], dtype=np.float32)
    n_f = fmz.size
    if c_ftype is not None:
        ft_src = cols[c_ftype] if keep_idx is None else cols[c_ftype][keep_idx]
        # Fast path for single-char 'b'/'y' strings (avoids .str allocation on 15M rows)
        is_b = (ft_src == "b") | (ft_src == "B")
        is_y = (ft_src == "y") | (ft_src == "Y")
        if bool((is_b | is_y).all()):
            ftype = np.where(is_b, 0, 1).astype(np.uint8)
        else:
            ft_s = pd.Series(ft_src).astype(str).str.lower().str[0].to_numpy()
            ftype = np.where(ft_s == "b", 0, np.where(ft_s == "y", 1, 2)).astype(np.uint8)
    else:
        ftype = np.full(n_f, 2, dtype=np.uint8)
    if c_fnum is not None:
        fn_src = cols[c_fnum] if keep_idx is None else cols[c_fnum][keep_idx]
        fnum = np.ascontiguousarray(fn_src, dtype=np.int16)
    else:
        fnum = np.zeros(n_f, dtype=np.int16)
    if c_fz is not None:
        fz_src = cols[c_fz] if keep_idx is None else cols[c_fz][keep_idx]
        fz = np.maximum(1, np.asarray(fz_src, dtype=np.int32)).astype(np.uint8)
    else:
        fz = np.ones(n_f, dtype=np.uint8)

    # Filter out sequences with non-standard AA cleanly (C++ also checks, keep aligned)
    out = ext.expand_library_with_decoys(
        tgt_seq, tgt_pmz, tgt_z, tgt_irt, foff, fmz, fint, ftype, fnum, fz,
        int(n_decoys_per_target), int(n_threads),
    )
    oidx = out["orig_tgt_idx"].tolist()
    dr_l = out["decoy_rank"].tolist()
    pseq_l = out["pep_seq"]
    mseq_l = [tgt_mseq[oi] if dr == 0 else f"DECOY_{dr}_{s}" for oi, dr, s in zip(oidx, dr_l, pseq_l)]
    prot_l = [tgt_prot[oi] if dr == 0 else f"DECOY_{dr}|{tgt_prot[oi]}" for oi, dr in zip(oidx, dr_l)]

    return SpectralLibrary(
        n_prec=len(pseq_l),
        n_decoys_per_target=int(n_decoys_per_target),
        precursor_mz=out["prec_mz"],
        charge=out["charge"],
        irt=out["irt"],
        pair_id=out["pair_id"],
        decoy_rank=out["decoy_rank"],
        pep_seq=pseq_l,
        mod_seq=mseq_l,
        proteins=prot_l,
        frag_offsets=out["frag_offsets"],
        frag_mz=out["frag_mz"],
        frag_int=out["frag_int"],
    )


def build_library_from_dda_results(
    ext: Any,
    run: Any,
    psms_df: pd.DataFrame,
    out_tsv: str | Path,
    fdr_cut: float = 0.01,
    max_frags: int = 8,
) -> Path:
    """Build a real empirical DIA-NN/OpenSWATH-format TSV spectral library from confident DDA PSMs."""
    sub = psms_df[(psms_df["is_target"]) & (psms_df["spectrum_q"] <= fdr_cut)].copy()
    sub = sub.sort_values("score", ascending=False).drop_duplicates(["sequence", "charge"])
    rows = []
    for _, r in sub.iterrows():
        seq = str(r["sequence"])
        z = int(r["charge"])
        sidx = int(r["spec_idx"])
        rt = float(r["rt_min"])
        pmz = (float(r["calc_mass"]) + z * MASS_PROTON) / z
        mz, inten = run.spectrum_peaks(sidx)
        if mz.size == 0:
            continue
        frags = []
        L = len(seq)
        for ft in ("y", "b"):
            for fn in range(2, L):
                for fz in (1, 2) if z >= 3 else (1,):
                    tmz = theoretical_by_mz(seq, z, ft, fn, fz)
                    if tmz < 150.0 or tmz > 2000.0:
                        continue
                    tol = max(0.01, tmz * 20e-6)
                    idx = int(np.searchsorted(mz, tmz - tol))
                    best_i = 0.0
                    while idx < mz.size and mz[idx] <= tmz + tol:
                        if inten[idx] > best_i:
                            best_i = float(inten[idx])
                        idx += 1
                    if best_i > 0.0:
                        frags.append((best_i, tmz, ft, fn, fz))
        if len(frags) < 3:
            continue
        frags.sort(reverse=True)
        frags = frags[:max_frags]
        top_i = frags[0][0]
        for bi, tmz, ft, fn, fz in frags:
            rows.append({
                "PrecursorMz": round(pmz, 6),
                "ProductMz": round(tmz, 6),
                "LibraryIntensity": round(bi / top_i, 6),
                "NormalizedRetentionTime": round(rt, 4),
                "PrecursorCharge": z,
                "ModifiedPeptideSequence": seq,
                "ProteinId": str(r["proteins"]),
                "FragmentType": ft,
                "FragmentSeriesNumber": fn,
                "FragmentCharge": fz,
                "Decoy": 0,
            })
    out_p = Path(out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_p, sep="\t", index=False)
    return out_p


def build_insilico_library(
    ext: Any,
    fasta_path: str | Path,
    mz_min: float = 380.0,
    mz_max: float = 1000.0,
    n_decoys_per_target: int = 3,
    max_missed: int = 0,
    charges: tuple[int, ...] = (2, 3),
    max_precursors: int | None = None,
) -> SpectralLibrary:
    """Build an analytical, zero-pretrained-weights in-silico spectral library from a FASTA."""
    names, seqs = read_fasta(fasta_path)
    db = ext.build_digest_db(names, seqs, 7, 25, max_missed, n_decoys_per_target, False, False, False, 0, True, True)
    all_seqs = db.all_sequences()
    sidx_a, pid_a, dr_a, op_a, nm_a, _ = db.peptidoform_summary()
    off_p, ids_p = db.pep_prot_csr()
    pnames = db.protein_names

    # Group peptidoforms by pair_id -> keep pairs whose m/z falls in [mz_min, mz_max]
    by_pair: dict[int, list[tuple[int, int, int, float]]] = {}
    for si, pi, dr, op, nm in zip(sidx_a.tolist(), pid_a.tolist(), dr_a.tolist(), op_a.tolist(), nm_a.tolist()):
        by_pair.setdefault(pi, []).append((dr, si, op, nm))

    prec_mz_l, z_l, irt_l, pid_l, dr_l = [], [], [], [], []
    pseq_l, mseq_l, prot_l = [], [], []
    foff_l = [0]
    fmz_l: list[float] = []
    fint_l: list[float] = []
    pair_out = 0
    for pi in sorted(by_pair.keys()):
        items = sorted(by_pair[pi])
        if len(items) != n_decoys_per_target + 1:
            continue
        t_dr, t_si, t_op, t_nm = items[0]
        t_seq = all_seqs[t_si]
        irt_v = float(ext.analytical_irt(t_seq))
        prots = ";".join(pnames[p] for p in ids_p[off_p[t_op]:off_p[t_op + 1]].tolist())
        for z in charges:
            pmz = (t_nm + z * MASS_PROTON) / z
            if pmz < mz_min or pmz > mz_max:
                continue
            L = len(t_seq)
            # Physics-informed analytical HCD intensities: y-ions strongest (y3..y_{min(8,L-1)}), plus b2..b4
            ion_specs = []
            for fn in range(3, min(L, 9)):
                # Mobile-proton preference: N-terminal to Proline strongly enhanced
                w = 1.0 - 0.08 * abs(fn - 5)
                if t_seq[L - fn] == "P":
                    w *= 1.6
                ion_specs.append(("y", fn, 1, w))
            for fn in range(2, min(L - 1, 5)):
                ion_specs.append(("b", fn, 1, 0.55 - 0.06 * fn))
            t_frags = []
            for ft, fn, fz, w in ion_specs:
                fm = theoretical_by_mz(t_seq, z, ft, fn, fz)
                if 200.0 <= fm <= 1800.0:
                    t_frags.append((fm, w, ft, fn, fz))
            if len(t_frags) < 4:
                continue
            t_frags.sort(key=lambda x: -x[1])
            t_frags = t_frags[:8]
            for dr, si, op, nm in items:
                s = all_seqs[si]
                # Keep decoy precursor m/z equal to its mass-identical target shuffle so both stay on the
                # peptide mass-defect comb and share exact MS1-MS2 window exchangeability.
                out_pmz = pmz
                prec_mz_l.append(out_pmz); z_l.append(z); irt_l.append(irt_v)
                pid_l.append(pair_out); dr_l.append(dr)
                pseq_l.append(s)
                mseq_l.append(s if dr == 0 else f"DECOY_{dr}_{s}")
                prot_l.append(prots if dr == 0 else f"DECOY_{dr}|{prots}")
                for _, w, ft, fn, fz in t_frags:
                    fm = theoretical_by_mz(s, z, ft, fn, fz)
                    fmz_l.append(fm); fint_l.append(float(w))
                foff_l.append(len(fmz_l))
            pair_out += 1
            if max_precursors is not None and pair_out >= max_precursors:
                break
        if max_precursors is not None and pair_out >= max_precursors:
            break

    return SpectralLibrary(
        n_prec=len(prec_mz_l),
        n_decoys_per_target=n_decoys_per_target,
        precursor_mz=np.asarray(prec_mz_l, dtype=np.float64),
        charge=np.asarray(z_l, dtype=np.int32),
        irt=np.asarray(irt_l, dtype=np.float64),
        pair_id=np.asarray(pid_l, dtype=np.int32),
        decoy_rank=np.asarray(dr_l, dtype=np.int32),
        pep_seq=pseq_l,
        mod_seq=mseq_l,
        proteins=prot_l,
        frag_offsets=np.asarray(foff_l, dtype=np.int64),
        frag_mz=np.asarray(fmz_l, dtype=np.float64),
        frag_int=np.asarray(fint_l, dtype=np.float32),
    )
