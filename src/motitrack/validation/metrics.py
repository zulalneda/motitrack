"""Agreement statistics between system output and laboratory values."""

import numpy as np
from scipy import stats


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def pearson(y, p) -> tuple[float, float]:
    r, pval = stats.pearsonr(y, p)
    return float(r), float(pval)


def bland_altman(lab, system) -> dict:
    """Difference = system - lab. 95% limits of agreement = bias +/- 1.96 SD."""
    lab, system = np.asarray(lab, float), np.asarray(system, float)
    diff = system - lab
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    n = len(diff)
    ci = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "bias_ci95": [bias - float(ci), bias + float(ci)], "n": n,
            "systematic_bias": bool(not (bias - ci <= 0 <= bias + ci))}


def summarize(lab, system) -> dict:
    r, pval = pearson(lab, system)
    return {"MAE": mae(lab, system), "pearson_r": r, "pearson_p": pval,
            "mean_baseline_MAE": mae(lab, np.full(len(lab), np.mean(lab))),
            "bland_altman": bland_altman(lab, system)}
