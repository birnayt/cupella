"""DIA storage changes must preserve precursor order, bit-exactness, and parallel release safety."""
from __future__ import annotations

import numpy as np
from cupella import engine


def test_join_dia_winners() -> None:
    for counts in ((2,), (0, 2, 3), (4, 3, 0, 5)):
        sources = []
        for i, n in enumerate(counts):
            a = np.arange(n * 4, dtype=np.float32).reshape(n, 4)
            a[:, 0] = -0.0
            sources.append({"prec_idx": np.full(n, i, dtype=np.int32), "X_base": a[:, ::-1], "charge": np.arange(n, dtype=np.int8)})
        want = {k: np.concatenate([s[k] for s in sources]) for k in sources[0]}
        result = engine._join_dia_winners(sources)
        if len(counts) == 1:
            assert result is sources[0]
        else:
            assert not any(sources)
        assert list(result) == list(want)
        for field, values in want.items():
            got = result[field]
            assert (got.dtype, got.shape, got.tobytes()) == (values.dtype, values.shape, values.tobytes())


def _make_run_and_index(strips: int):
    ext = engine.ext
    mz = np.array([215., 323., 443., 627., 819., 849.])
    weight = np.array([29., 20., 15., 7., 3., 1.])
    rt = np.arange(41, dtype=np.float32)
    profile = sum(np.exp(-0.5 * ((rt - i) / 1.4) ** 2) for i in (7., 20., 33.))
    signal = ((1 + 45 * profile[:, None]) * weight).astype(np.float32)
    pp = np.full(len(rt), 518.035)
    scans = np.arange(len(rt), dtype=np.int32)
    run = ext.from_arrays(np.arange(len(rt) + 1) * len(mz), np.tile(mz, len(rt)), signal.ravel(),
                          scans, np.full(len(rt), 2, dtype=np.uint8), rt, pp, pp - 21., pp + 21., scans * 0)
    empty = scans[:0]
    index = ext.build_dia_run_index(run, empty, [scans] * strips, [np.zeros(len(rt), dtype=np.int8)] * strips, 1)
    return ext, index, mz, weight, rt, pp, empty


def test_chunk_order_edge_cases_and_nnls() -> None:
    for offsets in ([0, 129], [0, 63, 127, 192, 192, 321]):
        ext, index, mz, weight, rt, pp, empty = _make_run_and_index(len(offsets) - 1)
        n = offsets[-1]
        ids = np.arange(n - 1, -1, -1, dtype=np.int32)
        start = np.zeros(n, dtype=np.float32)
        start[::4] = rt[-1] + 1
        for top_p in (0, 1, 3, 5):
            for run_nnls in (False, True):
                if top_p == 0 and run_nnls:
                    continue
                def extract(threads: int):
                    return ext.score_dia_all_strips_packed(
                        index, np.asarray(offsets, dtype=np.int64), ids, np.full(n, pp[0]), ids * 0 + 2,
                        start, np.full(n, rt[-1], dtype=np.float32), np.arange(n + 1) * len(mz),
                        np.tile(mz, n), np.tile(weight, n).astype(np.float32), 10., 0., 10., 0., 1.4,
                        top_p, threads, 0., ids // 4, b"", empty, empty.astype(np.uint8), run_nnls,
                        np.full(n, rt[20], dtype=np.float32), .5, 2, 2., 2.)
                ref = extract(1)
                if top_p == 0:
                    assert len(ref["prec_idx"]) == 0
                    continue
                if not run_nnls:
                    assert len(ref) == 14
                for nt in (2, 4):
                    got = extract(nt)
                    assert got.keys() == ref.keys()
                    for k, x in ref.items():
                        assert (x.dtype, x.shape, x.tobytes()) == (got[k].dtype, got[k].shape, got[k].tobytes())


def test_empty_strip_and_parallel_chunk_release_32k() -> None:
    # n_prec == 0 guard + >= 32,768 emitted rows across multiple strips hitting packed_chunks_to_dict parallel release
    ext, index0, mz, weight, rt, pp, empty = _make_run_and_index(2)
    r0 = ext.score_dia_all_strips_packed(
        index0, np.array([0, 0, 0], dtype=np.int64), empty, np.empty(0), empty,
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.array([0], dtype=np.int64),
        np.empty(0), np.empty(0, dtype=np.float32), 10., 0., 10., 0., 1.4,
        3, 2, 0., empty, b"", empty, empty.astype(np.uint8), False,
        np.empty(0, dtype=np.float32), .5, 2, 2., 2.)
    assert len(r0["prec_idx"]) == 0

    n_strips = 4
    per_s = 3000  # 12,000 precs * 3 peaks = 36,000 >= 32,768 rows
    n = n_strips * per_s
    offsets = np.arange(n_strips + 1, dtype=np.int64) * per_s
    ext, index, mz, weight, rt, pp, empty = _make_run_and_index(n_strips)
    ids = np.arange(n, dtype=np.int32)
    def run_big(nt: int):
        return ext.score_dia_all_strips_packed(
            index, offsets, ids, np.full(n, pp[0]), ids * 0 + 2,
            np.zeros(n, dtype=np.float32), np.full(n, rt[-1], dtype=np.float32), np.arange(n + 1) * len(mz),
            np.tile(mz, n), np.tile(weight, n).astype(np.float32), 10., 0., 10., 0., 1.4,
            3, nt, 0., ids // 4, b"", empty, empty.astype(np.uint8), False,
            np.full(n, rt[20], dtype=np.float32), .5, 2, 2., 2.)
    a = run_big(1)
    assert len(a["prec_idx"]) >= 32768
    b = run_big(4)
    for k, x in a.items():
        assert (x.dtype, x.shape, x.tobytes()) == (b[k].dtype, b[k].shape, b[k].tobytes())
