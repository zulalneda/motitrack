import pytest

from motitrack.validation.metrics import bland_altman, mae, summarize


def test_mae_and_perfect_agreement():
    assert mae([10, 20], [12, 17]) == pytest.approx(2.5)
    s = summarize([10, 20, 30, 40], [10, 20, 30, 40])
    assert s["MAE"] == 0 and s["pearson_r"] == pytest.approx(1)


def test_bland_altman_detects_constant_bias():
    ba = bland_altman([10, 20, 30, 40, 50], [15, 26, 34, 45, 56])
    assert ba["bias"] == pytest.approx(5.2) and ba["systematic_bias"]
