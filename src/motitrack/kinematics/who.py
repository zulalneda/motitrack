"""Rule-based WHO motility classes. Thresholds come from configs/kinematics.yaml and must be
checked against the WHO manual (6th ed., 2021) before any clinical claim."""

from collections import Counter

CLASSES = ("a", "b", "c", "d")  # fast progressive, slow progressive, non-progressive, immotile

DEFAULTS = {"fast_um_s": 25.0, "slow_um_s": 5.0, "min_str": 0.5, "immotile_vcl_um_s": 5.0}


def classify(k: dict, cfg: dict | None = None) -> str:
    c = {**DEFAULTS, **(cfg or {})}
    if k["VAP"] >= c["fast_um_s"] and k["STR"] >= c["min_str"]:
        return "a"
    if k["VAP"] >= c["slow_um_s"] and k["STR"] >= c["min_str"]:
        return "b"
    if k["VCL"] < c["immotile_vcl_um_s"]:
        return "d"
    return "c"


def percentages(labels: list[str]) -> dict[str, float]:
    counts = Counter(labels)
    total = max(len(labels), 1)
    return {c: 100.0 * counts[c] / total for c in CLASSES}
