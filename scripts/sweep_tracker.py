"""Tracker parameter sweep (ByteTrack / BoT-SORT) on one split with cached detections."""
import argparse
import itertools
import json
from pathlib import Path

import cv2

from motitrack.data import save_json, video_path
from motitrack.tracking.groundtruth import ground_truth
from motitrack.tracking.offline import associate, detect_video, load_tracker_cfg
from motitrack.tracking.trackeval_wrapper import evaluate

GRID = {
    "bytetrack": {"track_high_thresh": [0.25, 0.4], "track_buffer": [30, 60, 120], "match_thresh": [0.7, 0.8, 0.9]},
    "botsort": {"track_high_thresh": [0.25, 0.4], "track_buffer": [30, 120], "match_thresh": [0.8, 0.9],
                "gmc_method": ["sparseOptFlow", "none"]},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--group", choices=["train", "val"], default="val")  # never test
    ap.add_argument("--root", type=Path, default=Path("data/raw/visem-tracking"))
    ap.add_argument("--split", type=Path, default=Path("data/splits/visem-v1/split.json"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    cache = {}
    for sid in split["groups"][args.group]["sequences"]:
        video = video_path(args.root / sid)
        cap = cv2.VideoCapture(str(video))
        w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        dets, shape = detect_video(args.weights, video, args.imgsz, 0.05, args.device)
        gt, frames = ground_truth(args.root / sid, w, h, set(split.get("excluded_frames", {}).get(sid, [])))
        cache[sid] = (video, dets, shape, fps, gt, frames)
        print("detected", sid, len(dets), flush=True)

    results = []
    for kind, grid in GRID.items():
        base = Path(f"configs/tracking/{kind}.yaml")
        keys = list(grid)
        for values in itertools.product(*grid.values()):
            over = dict(zip(keys, values))
            cfg = load_tracker_cfg(base, **over)
            per = [evaluate(gt, associate(dets, shape, cfg, fps, video), frames)
                   for video, dets, shape, fps, gt, frames in cache.values()]
            row = {"tracker": kind, **over,
                   **{k: sum(p[k] for p in per) / len(per) for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA")},
                   "IDSW": sum(p["IDSW"] for p in per)}
            results.append(row)
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    results.sort(key=lambda r: -r["HOTA"])
    save_json(Path("output") / f"sweep-{args.name}.json", {"weights": str(args.weights), "group": args.group,
                                                           "imgsz": args.imgsz, "results": results})
    print("BEST", json.dumps(results[0]))


if __name__ == "__main__":
    main()
