"""Run a YOLO detector with an Ultralytics tracker over one video."""

from pathlib import Path


def track_video(weights: Path, video: Path, tracker: Path, imgsz: int = 640, conf: float = 0.1,
                device: str = "0", max_frames: int | None = None) -> dict[int, list[tuple]]:
    """Return {frame_index: [(track_id, x1, y1, x2, y2, score, class_id), ...]} in pixels.

    A fresh model is built per video so tracker state never leaks between videos.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out: dict[int, list[tuple]] = {}
    stream = model.track(source=str(video), tracker=str(tracker), stream=True, persist=True,
                         imgsz=imgsz, conf=conf, device=device, verbose=False)
    for index, result in enumerate(stream):
        if max_frames is not None and index >= max_frames:
            break
        rows = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            for xyxy, tid, score, cls in zip(boxes.xyxy.tolist(), boxes.id.tolist(),
                                             boxes.conf.tolist(), boxes.cls.tolist()):
                rows.append((int(tid), *xyxy, score, int(cls)))
        out[index] = rows
    return out


def write_mot(pred: dict[int, list[tuple]], path: Path) -> None:
    """MOT text: frame (1-based), id, x, y, w, h, score, class."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for f, rows in sorted(pred.items()):
            for tid, x1, y1, x2, y2, score, cls in rows:
                handle.write(f"{f + 1},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},{cls}\n")


def read_mot(path: Path) -> dict[int, list[tuple]]:
    pred: dict[int, list[tuple]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        f, tid, x, y, w, h, score, cls = line.split(",")
        pred.setdefault(int(f) - 1, []).append(
            (int(tid), float(x), float(y), float(x) + float(w), float(y) + float(h), float(score), int(cls)))
    return pred
