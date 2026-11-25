"""Tracks -> drift removal -> CASA kinematics -> WHO motility report."""

import json
from pathlib import Path

import numpy as np

from motitrack.kinematics.casa import kinematics
from motitrack.kinematics.drift import estimate_drift, remove_drift
from motitrack.kinematics.who import CLASSES, classify, percentages

CLUSTER = 1


def load_config(path: Path = Path("configs/kinematics.json")) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def group_tracks(pred: dict[int, list[tuple]]) -> tuple[dict, dict]:
    """{frame: [(id, x1, y1, x2, y2, score, cls)]} -> ({id: [frame, cx, cy]}, {id: majority class})."""
    rows, classes = {}, {}
    for frame, dets in pred.items():
        for tid, x1, y1, x2, y2, _score, cls in dets:
            rows.setdefault(tid, []).append((frame, (x1 + x2) / 2, (y1 + y2) / 2))
            classes.setdefault(tid, []).append(cls)
    tracks = {t: np.array(sorted(r)) for t, r in rows.items()}
    majority = {t: max(set(c), key=c.count) for t, c in classes.items()}
    return tracks, majority


def prepare_tracks(pred: dict[int, list[tuple]], n_frames: int, cfg: dict) -> tuple[dict, dict]:
    """Drift-corrected tracks and majority classes; independent of um/pixel and WHO thresholds."""
    tracks, majority = group_tracks(pred)
    n_frames = max([n_frames, *(int(a[-1, 0]) + 1 for a in tracks.values())])
    drift = estimate_drift(tracks, n_frames, cfg.get("min_tracks_for_drift", 5))
    return remove_drift(tracks, drift), majority


def analyze_prepared(fixed: dict, majority: dict, cfg: dict) -> dict:
    per_track, labels = {}, []
    for tid, arr in fixed.items():
        if majority[tid] == CLUSTER or len(arr) < cfg["min_track_frames"]:
            continue
        k = kinematics(arr, cfg["fps"], cfg["um_per_pixel"], cfg.get("vap_window", 5))
        k["who"] = classify(k, cfg["who"])
        per_track[tid] = k
        labels.append(k["who"])
    pct = percentages(labels)
    summary = {"tracks_total": len(fixed), "tracks_analyzed": len(labels),
               "cluster_tracks": sum(c == CLUSTER for c in majority.values()),
               "who_percent": pct, "progressive_percent": pct["a"] + pct["b"],
               "motile_percent": pct["a"] + pct["b"] + pct["c"], "immotile_percent": pct["d"]}
    for name in ("VCL", "VSL", "VAP", "LIN", "STR", "WOB", "ALH"):
        values = [k[name] for k in per_track.values()]
        summary[f"mean_{name}"] = float(np.mean(values)) if values else None
    return {"summary": summary, "tracks": per_track}


def analyze_tracks(pred: dict[int, list[tuple]], n_frames: int, cfg: dict) -> dict:
    fixed, majority = prepare_tracks(pred, n_frames, cfg)
    return analyze_prepared(fixed, majority, cfg)


def analyze_video(weights: Path, video: Path, cfg: dict, tracker: Path, imgsz: int = 640,
                  conf: float = 0.1, device: str = "0", max_seconds: float | None = None) -> tuple[dict, dict]:
    """Full pipeline on one video. Returns (analysis, raw tracker output {frame: [...]})."""
    import cv2

    from motitrack.tracking.track import track_video

    cap = cv2.VideoCapture(str(video))
    n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or cfg["fps"]
    cap.release()
    max_frames = int(max_seconds * fps) if max_seconds else None
    cfg = {**cfg, "fps": fps}
    pred = track_video(weights, video, tracker, imgsz, conf, device, max_frames=max_frames)
    return analyze_tracks(pred, min(n_frames, max_frames or n_frames), cfg), pred
