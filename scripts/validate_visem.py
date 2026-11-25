"""Stage 2 of clinical validation: compare system motility with VISEM laboratory values.

Participants are split (seeded) into a calibration set and a held-out evaluation set.
The calibration set is used only to choose settings; the evaluation set is scored once.
Two variants are reported:
  default - WHO speed thresholds from the config, um/pixel chosen on the calibration set
  tuned   - additionally min_str and immotile_vcl chosen on the calibration set
            (WHO speed thresholds stay fixed at 25 / 5 um/s)
A sensitivity sweep over um/pixel is reported for the default rules.
"""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path

from motitrack.data import save_json
from motitrack.pipeline import analyze_prepared, load_config, prepare_tracks
from motitrack.tracking.track import read_mot
from motitrack.validation.metrics import mae, summarize

TARGETS = {"progressive": "Progressive motility (%)",
           "non_progressive": "Non progressive sperm motility (%)",
           "immotile": "Immotile sperm (%)"}


def lab_values(path: Path) -> dict[str, dict[str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    num = lambda s: float(s.replace(",", "."))
    return {r["ID"]: {k: num(r[col]) for k, col in TARGETS.items()} for r in rows}


def system_values(prepared: tuple, cfg: dict) -> dict[str, float]:
    s = analyze_prepared(*prepared, cfg)["summary"]
    return {"progressive": s["progressive_percent"], "non_progressive": s["who_percent"]["c"],
            "immotile": s["immotile_percent"]}


def mean_mae(lab, prepared, ids, cfg):
    sys_vals = {i: system_values(prepared[i], cfg) for i in ids}
    return sum(mae([lab[i][k] for i in ids], [sys_vals[i][k] for i in ids]) for k in TARGETS) / len(TARGETS)


def evaluate(lab, prepared, ids, cfg):
    sys_vals = {i: system_values(prepared[i], cfg) for i in ids}
    return sys_vals, {k: summarize([lab[i][k] for i in ids], [sys_vals[i][k] for i in ids]) for k in TARGETS}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", type=Path, required=True, help="output/visem-tracks/<name>")
    ap.add_argument("--lab", type=Path, default=Path("data/raw/visem/semen_analysis_data.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/kinematics.json"))
    ap.add_argument("--max-seconds", type=float, default=60)
    ap.add_argument("--calibration-size", type=int, default=20)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
    ap.add_argument("--min-str", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--immotile-vcl", type=float, nargs="+", default=[5, 10, 15, 20, 30])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    cfg, lab = load_config(args.config), lab_values(args.lab)
    ids = sorted((p.stem for p in args.tracks.glob("*.txt") if p.stem in lab), key=int)
    shuffled = ids[:]
    random.Random(args.seed).shuffle(shuffled)
    calibration = sorted(shuffled[:args.calibration_size], key=int)
    evaluation = sorted(shuffled[args.calibration_size:], key=int)
    n_frames = int(args.max_seconds * cfg["fps"])
    prepared = {i: prepare_tracks(read_mot(args.tracks / f"{i}.txt"), n_frames, cfg) for i in ids}
    with_who = lambda **kw: {**cfg, **kw["top"], "who": {**cfg["who"], **kw.get("who", {})}}

    # default rules: only um/pixel is chosen on the calibration set
    prog_mae = lambda group, scale: mae(
        [lab[i]["progressive"] for i in group],
        [system_values(prepared[i], with_who(top={"um_per_pixel": scale}))["progressive"] for i in group])
    sensitivity = {s: {"calibration_MAE_progressive": prog_mae(calibration, s),
                       "evaluation_MAE_progressive": prog_mae(evaluation, s)} for s in args.scales}
    best_scale = min(args.scales, key=lambda s: sensitivity[s]["calibration_MAE_progressive"])
    default_cfg = with_who(top={"um_per_pixel": best_scale})

    # tuned rules: scale, min_str and immotile_vcl chosen jointly on the calibration set
    grid = list(itertools.product(args.scales, args.min_str, args.immotile_vcl))
    scores = {g: mean_mae(lab, prepared, calibration,
                          with_who(top={"um_per_pixel": g[0]}, who={"min_str": g[1], "immotile_vcl_um_s": g[2]}))
              for g in grid}
    best = min(grid, key=scores.get)
    tuned_cfg = with_who(top={"um_per_pixel": best[0]}, who={"min_str": best[1], "immotile_vcl_um_s": best[2]})

    report = {"tracks": str(args.tracks), "n_participants": len(ids), "calibration_ids": calibration,
              "evaluation_ids": evaluation, "sensitivity_default_rules": {str(k): v for k, v in sensitivity.items()},
              "variants": {}}
    sys_by_variant = {}
    for name, c in (("default", default_cfg), ("tuned", tuned_cfg)):
        sys_vals, summary = evaluate(lab, prepared, evaluation, c)
        sys_by_variant[name] = sys_vals
        report["variants"][name] = {"um_per_pixel": c["um_per_pixel"], "who": c["who"], "evaluation": summary,
                                    "calibration_mean_MAE": mean_mae(lab, prepared, calibration, c)}
    save_json(Path("output") / f"validation-{args.name}.json", report)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, sys_vals in sys_by_variant.items():
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for col, key in enumerate(TARGETS):
            x = [lab[i][key] for i in evaluation]
            y = [sys_vals[i][key] for i in evaluation]
            axes[0, col].scatter(x, y)
            axes[0, col].plot([0, 100], [0, 100], "k--", lw=1)
            axes[0, col].set(xlabel=f"Lab {key} (%)", ylabel="System (%)", title=f"{key} agreement")
            ba = report["variants"][name]["evaluation"][key]["bland_altman"]
            axes[1, col].scatter([(a + b) / 2 for a, b in zip(x, y)], [b - a for a, b in zip(x, y)])
            for v, ls in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
                axes[1, col].axhline(v, color="r", ls=ls)
            axes[1, col].set(xlabel="Mean of lab and system (%)", ylabel="System - lab (%)",
                             title=f"Bland-Altman ({key})")
        fig.suptitle(f"{name} rules, n={len(evaluation)} held-out participants")
        fig.tight_layout()
        fig.savefig(Path("output") / f"validation-{args.name}-{name}.png", dpi=130)

    for name, v in report["variants"].items():
        print(name, "um/px", v["um_per_pixel"], "who", v["who"])
        for key, s in v["evaluation"].items():
            b = s["bland_altman"]
            print(f"  {key:16s} MAE {s['MAE']:.2f} (mean-pred {s['mean_baseline_MAE']:.2f})  r {s['pearson_r']:.3f}"
                  f"  bias {b['bias']:+.2f}  LoA [{b['loa_low']:.1f}, {b['loa_high']:.1f}]  sysbias {b['systematic_bias']}")


if __name__ == "__main__":
    main()
