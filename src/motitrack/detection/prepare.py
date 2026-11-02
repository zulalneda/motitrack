"""Export detection data from a verified participant split, without resampling time."""

import csv
import hashlib
import json
from pathlib import Path

import cv2

from motitrack.data import CLASSES, audit, index_labels, read_labels, save_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen(directory: Path) -> tuple[dict, dict]:
    report = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    split = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    if digest != split["audit_sha256"] or sha256(directory / "participants.csv") != split["participants_sha256"]:
        raise ValueError("Frozen input hashes do not match")
    with (directory / "participants.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping = {r["sequence_id"]: r["participant_id"] for r in rows}
    if len(mapping) != len(rows) or set(mapping) != {s["sequence_id"] for s in report["sequences"]}:
        raise ValueError("Invalid participant mapping")
    seen_sequences, seen_people = set(), set()
    if set(split["groups"]) != {"train", "val", "test"}:
        raise ValueError("Expected train/val/test groups")
    for group in split["groups"].values():
        sequences, people = set(group["sequences"]), set(group["participants"])
        if (len(sequences) != len(group["sequences"]) or sequences & seen_sequences
                or people & seen_people or not sequences <= mapping.keys()
                or {mapping[s] for s in sequences} != people):
            raise ValueError("Participant leakage or invalid group membership")
        seen_sequences |= sequences
        seen_people |= people
    if seen_sequences != mapping.keys():
        raise ValueError("Some sequences are not assigned")
    excluded = {s["sequence_id"]: s["excluded_frames"] for s in report["sequences"] if s.get("excluded_frames")}
    if excluded != split.get("excluded_frames", {}):
        raise ValueError("Exclusions differ between frozen audit and split")
    return report, split


def prepare(root: Path, frozen: Path, output: Path, train_stride: int = 10, val_stride: int = 1) -> dict:
    if train_stride < 1 or val_stride < 1:
        raise ValueError("Frame strides must be positive")
    if output.exists():
        raise ValueError("Output exists; choose a new directory")
    report, split = load_frozen(frozen)
    exclusions = {s["sequence_id"]: {"frames": s["excluded_frames"], "reason": s["exclusion_reason"]}
                  for s in report["sequences"] if s.get("excluded_frames")}
    current = audit(root, exclusions=exclusions)
    if current["errors"]:
        raise ValueError(f"Current data failed audit: {current['errors']}")
    by_id = {s["sequence_id"]: s for s in report["sequences"]}
    if set(by_id) != {s["sequence_id"] for s in current["sequences"]}:
        raise ValueError("Current sequences differ from frozen audit")
    video_hashes = {}
    for sequence in current["sequences"]:
        sid = sequence["sequence_id"]
        if not sid.isdecimal():
            raise ValueError("Expected official numeric sequence IDs")
        for key in ("labels_sha256", "frame_count", "fps", "width", "height", "excluded_frames"):
            if sequence[key] != by_id[sid][key]:
                raise ValueError(f"Frozen data changed: {sid}/{key}")
        video = root / sequence["video"]
        source = json.loads((root / sid / "source.json").read_text(encoding="utf-8"))
        expected = next(f["sha256"] for f in source["files"] if f["path"] == video.name)
        video_hashes[sid] = sha256(video)
        if video_hashes[sid] != expected:
            raise ValueError(f"Video differs from downloaded source: {sid}")
    output.mkdir(parents=True)
    counts = {}
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as handle:
        manifest = csv.writer(handle, lineterminator="\n")
        manifest.writerow(["group", "sequence_id", "frame_index", "time_seconds", "image"])
        for group, assignment in split["groups"].items():
            stride = {"train": train_stride, "val": val_stride, "test": 1}[group]
            image_dir, label_dir = output / "images" / group, output / "labels" / group
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            counts[group] = {"images": 0, "boxes": {str(c): 0 for c in CLASSES}, "stride": stride}
            for sid in assignment["sequences"]:
                record = by_id[sid]
                labels = index_labels(root / sid / "labels")
                selected = {i for i in labels if i % stride == 0 and i not in split.get("excluded_frames", {}).get(sid, [])}
                cap = cv2.VideoCapture(str(root / record["video"]))
                decoded = 0
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        index = decoded
                        decoded += 1
                        if index not in selected:
                            continue
                        stem = f"{sid}_frame_{index:06d}"
                        boxes = read_labels(labels[index], False)
                        if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                            raise OSError("JPEG write failed")
                        rows = [f"{b.class_id} {b.x:.12g} {b.y:.12g} {b.width:.12g} {b.height:.12g}" for b in boxes]
                        (label_dir / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8", newline="\n")
                        manifest.writerow([group, sid, index, f"{index / record['fps']:.9f}", f"images/{group}/{stem}.jpg"])
                        counts[group]["images"] += 1
                        for box in boxes:
                            counts[group]["boxes"][str(box.class_id)] += 1
                finally:
                    cap.release()
                if decoded != record["frame_count"]:
                    raise ValueError(f"Video stopped early: {sid}")
            if not counts[group]["images"]:
                raise ValueError(f"Empty exported group: {group}")
    # JSON is valid YAML. Deliberately omit test from the training configuration.
    save_json(output / "dataset.yaml", {"path": str(output.resolve()), "train": "images/train", "val": "images/val", "names": CLASSES})
    summary = {"schema_version": 1, "split_sha256": sha256(frozen / "split.json"),
               "video_sha256": video_hashes, "groups": counts,
               "excluded_frames": split.get("excluded_frames", {}),
               "test_policy": "Exported but not referenced by dataset.yaml; no test evaluation during model selection."}
    save_json(output / "manifest.json", summary)
    return summary
