"""Phase 4: SM-timeline analysis on synthetic records (no GPU needed)."""
import numpy as np

from instrument.timeline import _union_length, assign_lanes, summary, to_frame


def _records():
    # SM 0: three blocks, two overlapping; SM 1: one long block. Times in ns.
    return np.array([[0, 1_000, 5_000, 100],
                     [0, 2_000, 4_000, 100],
                     [0, 5_000, 6_000, 50],
                     [1, 1_000, 11_000, 900]], dtype=np.uint64)


def test_to_frame_relative_microseconds():
    df = to_frame(_records())
    assert df["start_us"].min() == 0
    assert np.allclose(df["dur_us"], [4, 2, 1, 10])


def test_lanes_never_overlap():
    rng = np.random.default_rng(0)
    start = rng.integers(0, 10_000, 300)
    rec = np.stack([rng.integers(0, 4, 300), start, start + rng.integers(1, 2_000, 300),
                    np.ones(300)], axis=1).astype(np.uint64)
    df = assign_lanes(to_frame(rec))
    for _, g in df.groupby(["smid", "lane"]):
        g = g.sort_values("start_us")
        assert (g["start_us"].to_numpy()[1:] >= g["end_us"].to_numpy()[:-1]).all()
    assert assign_lanes(to_frame(_records()))["lane"].tolist() == [0, 1, 0, 0]


def test_summary_numbers():
    s = summary(to_frame(_records()), sm_count=2)
    assert s["blocks"] == 4 and s["sms_used"] == 2 and s["span_us"] == 10
    # SM 0 busy 0..5 us, SM 1 busy 0..10 us -> (5 + 10) / (2 * 10)
    assert np.isclose(s["sm_busy_frac"], 0.75)
    assert s["nvec_max"] == 900 and np.isclose(s["nvec_max_over_mean"], 900 / 287.5)


def test_union_length():
    assert _union_length(np.array([[0, 2], [1, 3], [5, 6]], dtype=float)) == 4
