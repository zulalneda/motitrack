"""Evaluate detector weights on the full val group (model selection) or test (final only)."""
import argparse
import json
import os
from pathlib import Path

from motitrack.data import save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=Path("data/processed/yolo-v1"))
    ap.add_argument("--group", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --group test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.group == "test" and not args.final:
        ap.error("The test group is held out; pass --final only for the chosen model")
    out = Path("output") / f"eval-{args.name}-{args.group}.json"
    if out.exists():
        ap.error("Result exists; use a new name")

    os.environ["YOLO_CONFIG_DIR"] = str(Path("output/ultralytics").resolve())
    from ultralytics import YOLO

    base = json.loads((args.dataset / "dataset.yaml").read_text(encoding="utf-8"))
    yaml_path = Path("output") / f"dataset-eval-{args.group}.yaml"
    save_json(yaml_path, {"path": base["path"], "train": "images/train", "val": f"images/{args.group}",
                          "names": base["names"]})
    m = YOLO(str(args.weights)).val(data=str(yaml_path.resolve()), imgsz=args.imgsz, device=args.device,
                                    batch=16, conf=0.001, iou=0.6, plots=False, verbose=False)
    names = base["names"]
    save_json(out, {"weights": str(args.weights), "group": args.group, "imgsz": args.imgsz,
                    "precision": float(m.box.mp), "recall": float(m.box.mr),
                    "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                    "per_class_AP50": {names[str(c)] if str(c) in names else str(c): float(v)
                                       for c, v in zip(m.box.ap_class_index, m.box.ap50)}})
    print(out.read_text())


if __name__ == "__main__":
    main()
