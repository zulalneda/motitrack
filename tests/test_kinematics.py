import numpy as np
import pytest

from motitrack.kinematics.casa import kinematics
from motitrack.kinematics.drift import estimate_drift, remove_drift
from motitrack.kinematics.who import classify, percentages


def line(speed_px_s, n=50, fps=50):
    f = np.arange(n)
    return np.column_stack([f, speed_px_s * f / fps, np.zeros(n)])


def test_straight_line_speeds_and_linearity():
    k = kinematics(line(100), fps=50, um_per_pixel=0.5)  # 50 um/s
    assert k["VCL"] == pytest.approx(50) and k["VSL"] == pytest.approx(50)
    assert k["VAP"] == pytest.approx(50) and k["LIN"] == pytest.approx(1)
    assert k["STR"] == pytest.approx(1) and k["ALH"] == pytest.approx(0, abs=1e-9)


def test_zigzag_has_lower_linearity_and_nonzero_alh():
    t = line(100)
    t[:, 2] = np.where(t[:, 0] % 2 == 0, 2.0, -2.0)
    k = kinematics(t, fps=50, um_per_pixel=1.0)
    assert k["LIN"] < 0.5 and k["ALH"] > 0 and k["VCL"] > k["VAP"]


def test_gap_is_interpolated():
    t = line(100)
    t = np.delete(t, [10, 11, 12], axis=0)
    assert kinematics(t, fps=50, um_per_pixel=1.0)["VCL"] == pytest.approx(100)


def test_drift_removal_makes_dead_sperm_immotile():
    n = 60
    tracks = {i: np.column_stack([np.arange(n), 3.0 * np.arange(n) + i, 2.0 * np.arange(n)]) for i in range(8)}
    fixed = remove_drift(tracks, estimate_drift(tracks, n))
    assert np.allclose(np.diff(fixed[0][:, 1:], axis=0), 0)


def test_who_classes():
    fast = {"VAP": 40, "STR": 0.9, "VCL": 45}
    slow = {"VAP": 10, "STR": 0.8, "VCL": 12}
    jiggle = {"VAP": 3, "STR": 0.1, "VCL": 12}
    still = {"VAP": 0.5, "STR": 0.1, "VCL": 1}
    assert [classify(k) for k in (fast, slow, jiggle, still)] == ["a", "b", "c", "d"]
    assert percentages(["a", "a", "d", "b"])["a"] == 50.0


def test_pipeline_report_on_synthetic_tracks():
    from motitrack.pipeline import analyze_tracks

    cfg = {"fps": 50, "um_per_pixel": 0.5, "min_track_frames": 25, "who": {}}
    n = 60
    pred = {f: [] for f in range(n)}
    for f in range(n):
        for tid in range(6):  # drifting dead sperm, +3 px/frame
            x = 10 * tid + 3 * f
            pred[f].append((tid, x, 5, x + 10, 15, 0.9, 0))
        x = 100 + 3 * f + 4 * f  # one real swimmer on top of the drift
        pred[f].append((99, x, 50, x + 10, 60, 0.9, 0))
        pred[f].append((100, 200, 200, 230, 230, 0.9, 1))  # cluster is excluded
    r = analyze_tracks(pred, n, cfg)["summary"]
    assert r["tracks_analyzed"] == 7 and r["cluster_tracks"] == 1
    assert r["who_percent"]["d"] == pytest.approx(100 * 6 / 7)
    assert r["who_percent"]["a"] == pytest.approx(100 / 7)
