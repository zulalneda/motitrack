"""Stage 2 of clinical validation: compare system motility with VISEM laboratory values.

Participants are split (seeded) into a calibration set, used only to choose um/pixel, and a
held-out evaluation set. A sensitivity sweep over um/pixel is reported on both.
"""
import argparse
import csv
import json
import random
from pathlib import Path

from motitrack.data import save_json
from motitrack.pipeline import analyze_tracks, load_config
from motitrack.tracking.track import read_mot
from motitrack.validation.metrics import mae, summarize

TARGETS = {"progressive": ("Progressive motility (%)", "progressive_percent"),
           "non_progressive": ("Non progressive sperm motility (%)", None),
           "immotile": ("Immotile sperm (%)", "immotile_percent")}


def lab_values(path: Path) -> dict[str, dict[str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    num = lambda s: float(s.replace(",", "."))
    return {r["ID"]: {k: num(r[col]) for k, (col, _) in TARGETS.items()} for r in rows}


def system_values(summary: dict) -> dict[str, float]:
    return {"progressive": summary["progressive_percent"],
            "non_progressive": summary["who_percent"]["c"],
            "immotile": summary["immotile_percent"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", type=Path, required=True, help="output/visem-tracks/<name>")
    ap.add_argument("--lab", type=Path, default=Path("data/raw/visem/semen_analysis_data.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/kinematics.json"))
    ap.add_argument("--max-seconds", type=float, default=60)
    ap.add_argument("--calibration-size", type=int, default=20)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    cfg, lab = load_config(args.config), lab_values(args.lab)
    ids = sorted((p.stem for p in args.tracks.glob("*.txt")), key=int)
    ids = [i for i in ids if i in lab]
    rng = random.Random(args.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    calibration, evaluation = sorted(shuffled[:args.calibration_size], key=int), sorted(shuffled[args.calibration_size:], key=int)
    preds = {i: read_mot(args.tracks / f"{i}.txt") for i in ids}
    n_frames = int(args.max_seconds * cfg["fps"])

    sweep = {}
    for scale in args.scales:
        sys_vals = {i: system_values(analyze_tracks(preds[i], n_frames, {**cfg, "um_per_pixel": scale})["summary"])
                    for i in ids}
        sweep[scale] = sys_vals
    def err(group, scale):
        return mae([lab[i]["progressive"] for i in group], [sweep[scale][i]["progressive"] for i in group])
    best = min(args.scales, key=lambda s: err(calibration, s))

    report = {"tracks": str(args.tracks), "n_participants": len(ids), "calibration_ids": calibration,
              "evaluation_ids": evaluation, "chosen_um_per_pixel": best,
              "sensitivity": {str(s): {"calibration_MAE_progressive": err(calibration, s),
                                       "evaluation_MAE_progressive": err(evaluation, s)} for s in args.scales},
              "evaluation": {}}
    for key in TARGETS:
        report["evaluation"][key] = summarize([lab[i][key] for i in evaluation],
                                              [sweep[best][i][key] for i in evaluation])
    save_json(Path("output") / f"validation-{args.name}.json", report)
    print(json.dumps({"chosen_um_per_pixel": best, "n_eval": len(evaluation),
                      "progressive": {k: report["evaluation"]["progressive"][k] for k in ("MAE", "pearson_r", "mean_baseline_MAE")},
                      "sensitivity": report["sensitivity"]}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [lab[i]["progressive"] for i in evaluation]
    y = [sweep[best][i]["progressive"] for i in evaluation]
    axes[0].scatter(x, y); axes[0].plot([0, 100], [0, 100], "k--", lw=1)
    axes[0].set(xlabel="Lab progressive (%)", ylabel="System progressive (%)", title="Agreement")
    ba = report["evaluation"]["progressive"]["bland_altman"]
    axes[1].scatter([(a + b) / 2 for a, b in zip(x, y)], [b - a for a, b in zip(x, y)])
    for v, style in ((ba["bias"], "-"), (ba["loa_low"], "--"), (ba["loa_high"], "--")):
        axes[1].axhline(v, color="r", ls=style)
    axes[1].set(xlabel="Mean of lab and system (%)", ylabel="System - lab (%)", title="Bland-Altman")
    fig.tight_layout()
    fig.savefig(Path("output") / f"validation-{args.name}.png", dpi=150)


if __name__ == "__main__":
    main()
