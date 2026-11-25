"""Track every video of a split and score against ground-truth IDs (HOTA, IDF1, ID switches).

Tracks are saved in MOT text format (frame, id, x, y, w, h, score, class; 1-based frames)
so later stages (kinematics) do not need to rerun the detector.
"""
import argparse
import json
from pathlib import Path

from motitrack.data import index_labels, read_labels, save_json, video_path
from motitrack.tracking.track import track_video
from motitrack.tracking.trackeval_wrapper import evaluate

KEYS = ("HOTA", "DetA", "AssA", "IDF1", "IDSW", "MOTA")


def ground_truth(sequence: Path, width: int, height: int, excluded: set[int]):
    labels = index_labels(sequence / "labels_ftid")
    gt, frames = {}, []
    for index in sorted(labels):
        if index in excluded:
            continue
        frames.append(index)
        gt[index] = [(b.track_id, (b.x - b.width / 2) * width, (b.y - b.height / 2) * height,
                      (b.x + b.width / 2) * width, (b.y + b.height / 2) * height)
                     for b in read_labels(labels[index], True)]
    return gt, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tracker", type=Path, default=Path("configs/tracking/bytetrack.yaml"))
    ap.add_argument("--group", choices=["train", "val", "test"], default="val")
    ap.add_argument("--root", type=Path, default=Path("data/raw/visem-tracking"))
    ap.add_argument("--split", type=Path, default=Path("data/splits/visem-v1/split.json"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    out_dir = Path("output/tracks") / args.name
    if out_dir.exists():
        ap.error("Run already exists; use a new name")
    out_dir.mkdir(parents=True)
    results = {}
    for sid in split["groups"][args.group]["sequences"]:
        sequence = args.root / sid
        video = video_path(sequence)
        pred = track_video(args.weights, video, args.tracker, args.imgsz, args.conf, args.device)
        import cv2
        cap = cv2.VideoCapture(str(video))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        gt, frames = ground_truth(sequence, width, height, set(split.get("excluded_frames", {}).get(sid, [])))
        results[sid] = evaluate(gt, pred, frames)
        with (out_dir / f"{sid}.txt").open("w", encoding="utf-8", newline="\n") as handle:
            for f, rows in sorted(pred.items()):
                for tid, x1, y1, x2, y2, score, cls in rows:
                    handle.write(f"{f + 1},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},{cls}\n")
        print(sid, {k: round(results[sid][k], 4) for k in KEYS}, flush=True)
    mean = {k: sum(r[k] for r in results.values()) / len(results) for k in KEYS if k != "IDSW"}
    mean["IDSW_total"] = sum(r["IDSW"] for r in results.values())
    summary = {"weights": str(args.weights), "tracker": str(args.tracker), "group": args.group,
               "imgsz": args.imgsz, "conf": args.conf, "mean": mean, "sequences": results}
    save_json(Path("output") / f"track-{args.name}.json", summary)
    print("MEAN", json.dumps({k: round(v, 4) for k, v in mean.items()}))


if __name__ == "__main__":
    main()
