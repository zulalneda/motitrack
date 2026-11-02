"""Read the published VISEM YOLO and feature-ID formats without altering data."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import cv2

CLASSES = {0: "sperm", 1: "cluster", 2: "small_or_pinhead"}
FRAME_PATTERN = re.compile(r"_frame_(\d+)(?:_with_ftid)?$")


@dataclass(frozen=True)
class Box:
    class_id: int
    x: float
    y: float
    width: float
    height: float
    track_id: str | None = None


def read_labels(path: Path, tracking: bool) -> list[Box]:
    """Tracking rows: feature_id class x y w h; detection rows: class x y w h."""
    boxes = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            if len(fields) != (6 if tracking else 5):
                raise ValueError("unexpected column count")
            track_id = fields.pop(0) if tracking else None
            class_id = int(fields[0])
            values = [float(value) for value in fields[1:]]
            if class_id not in CLASSES:
                raise ValueError("unknown class")
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError("coordinates must be finite and normalized to [0, 1]")
            if values[2] <= 0 or values[3] <= 0:
                raise ValueError("box dimensions must be positive")
            if track_id is not None and track_id in ids:
                raise ValueError("duplicate tracking ID in frame")
            ids.add(track_id)
            boxes.append(Box(class_id, *values, track_id))
        except ValueError as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
    return boxes


def index_labels(directory: Path) -> dict[int, Path]:
    if not directory.is_dir():
        raise ValueError(f"Missing labels directory: {directory}")
    frames = {}
    for path in sorted(directory.glob("*.txt")):
        match = FRAME_PATTERN.search(path.stem)
        if not match:
            raise ValueError(f"Unsupported frame filename: {path.name}")
        index = int(match[1])
        if index in frames:
            raise ValueError(f"Duplicate frame index {index} in {directory}")
        frames[index] = path
    if not frames:
        raise ValueError(f"No frame labels in {directory}")
    return frames


def video_path(sequence: Path) -> Path:
    videos = sorted(p for p in sequence.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov"})
    if len(videos) != 1:
        raise ValueError(f"Expected exactly one video in {sequence}, found {len(videos)}")
    return videos[0]


def video_info(path: Path, decode: bool = False) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or min(count, width, height) <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
        result = dict(fps=fps, frame_count=count, width=width, height=height)
        if decode:
            decoded = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Frame dimensions changed in {path}")
                decoded += 1
            result["decoded_frames"] = decoded
            if decoded != count:
                raise ValueError(f"Decoded {decoded} frames but metadata declares {count}: {path}")
        return result
    finally:
        cap.release()


def audit(root: Path, decode: bool = False, exclusions: dict | None = None) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    directories = sorted({p.parent for p in root.rglob("*") if p.is_dir() and p.name in {"labels", "labels_ftid"}})
    if not directories:
        raise ValueError("No labels/ or labels_ftid/ directories found")
    exclusions = exclusions or {}
    sequence_ids = {p.relative_to(root).as_posix() for p in directories}
    if not isinstance(exclusions, dict) or set(exclusions) - sequence_ids:
        raise ValueError("Exclusions reference unknown sequences")
    result = {"schema_version": 1, "sequences": [], "errors": [], "warnings": []}
    for sequence in directories:
        sid = sequence.relative_to(root).as_posix()
        record = {"sequence_id": sid, "classes": {}, "unique_tracks": 0}
        result["sequences"].append(record)
        try:
            video = video_path(sequence)
            info = video_info(video, decode)
            record.update(info, video=video.relative_to(root).as_posix())
            tracking = (sequence / "labels_ftid").is_dir()
            frames = index_labels(sequence / ("labels_ftid" if tracking else "labels"))
            record.update(tracking=tracking, label_frames=len(frames))
            expected = set(range(info["frame_count"]))
            missing, extra = sorted(expected - frames.keys()), sorted(frames.keys() - expected)
            record.update(missing_frames=missing, extra_frames=extra)
            exclusion = exclusions.get(sid, {"frames": [], "reason": ""})
            excluded = exclusion.get("frames", [])
            if (not isinstance(excluded, list) or any(type(i) is not int for i in excluded)
                    or len(set(excluded)) != len(excluded) or not set(excluded) <= set(missing)
                    or (excluded and not exclusion.get("reason", "").strip())):
                raise ValueError("Exclusions must list distinct, missing, in-range frames with a reason")
            record["excluded_frames"] = sorted(excluded)
            if excluded:
                record["exclusion_reason"] = exclusion["reason"]
                result["warnings"].append(f"{sid}: {len(excluded)} explicitly excluded unlabeled frames")
            unresolved = set(missing) - set(excluded)
            if unresolved or extra:
                result["errors"].append(f"{sid}: {len(unresolved)} unapproved missing / {len(extra)} out-of-range frame labels")
            if not tracking:
                result["warnings"].append(f"{sid}: no tracking labels; detection only")
            counts, tracks, digest = Counter(), set(), hashlib.sha256()
            outside = 0
            detection = index_labels(sequence / "labels") if tracking and (sequence / "labels").is_dir() else None
            if detection is not None and set(excluded) & detection.keys():
                raise ValueError("Excluded frames must be unlabeled in both annotation folders")
            if detection is not None and detection.keys() != frames.keys():
                result["errors"].append(f"{sid}: detection and tracking frame sets differ")
            for index, path in sorted(frames.items()):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
                boxes = read_labels(path, tracking)
                counts.update(box.class_id for box in boxes)
                tracks.update(box.track_id for box in boxes if box.track_id is not None)
                outside += sum(b.x-b.width/2 < -1e-6 or b.y-b.height/2 < -1e-6 or b.x+b.width/2 > 1+1e-6 or b.y+b.height/2 > 1+1e-6 for b in boxes)
                if detection is not None and index in detection:
                    simple = lambda b: (b.class_id, b.x, b.y, b.width, b.height)
                    if Counter(map(simple, boxes)) != Counter(map(simple, read_labels(detection[index], False))):
                        result["errors"].append(f"{sid}: detection/tracking boxes differ at frame {index}")
            record.update(classes={str(k): counts[k] for k in CLASSES}, unique_tracks=len(tracks), labels_sha256=digest.hexdigest())
            if outside:
                result["warnings"].append(f"{sid}: {outside} boxes extend beyond image boundaries")
        except (ValueError, OSError) as exc:
            result["errors"].append(f"{sid}: {exc}")
    return result


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
