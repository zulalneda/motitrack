"""Render annotated ground truth, not model predictions."""

from collections import deque
from pathlib import Path

import cv2

from .data import CLASSES, index_labels, read_labels, video_info, video_path


def render(sequence: Path, output: Path, max_frames: int = 150, trail: int = 25) -> int:
    if max_frames <= 0 or trail <= 0:
        raise ValueError("max-frames and trail must be positive")
    source = video_path(sequence)
    if output.exists() or output.resolve() == source.resolve():
        raise ValueError("Output already exists; choose a new output path")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Preview output must use .mp4")
    metadata = video_info(source)
    tracking = (sequence / "labels_ftid").is_dir()
    frames = index_labels(sequence / ("labels_ftid" if tracking else "labels"))
    count = min(max_frames, metadata["frame_count"])
    # Validate before creating any output; missing labels are not empty frames.
    labels = {}
    for i in range(count):
        if i not in frames:
            raise ValueError(f"Missing annotation for frame {i}")
        labels[i] = read_labels(frames[i], tracking)
    output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), metadata["fps"], (metadata["width"], metadata["height"]))
    histories = {}
    colors = {0: (80, 230, 80), 1: (0, 200, 255), 2: (255, 150, 80)}
    try:
        if not writer.isOpened():
            raise ValueError("MP4 encoder could not be opened")
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decoding stopped at frame {i}")
            present = {box.track_id for box in labels[i] if box.track_id is not None}
            histories = {k: v for k, v in histories.items() if k in present}
            for box in labels[i]:
                x, y = int(box.x*metadata["width"]), int(box.y*metadata["height"])
                w, h = int(box.width*metadata["width"]), int(box.height*metadata["height"])
                color = colors[box.class_id]
                cv2.rectangle(frame, (x-w//2, y-h//2), (x+w//2, y+h//2), color, 1)
                label = CLASSES[box.class_id]
                if box.track_id is not None:
                    history = histories.setdefault(box.track_id, deque(maxlen=trail))
                    history.append((x, y))
                    for start, end in zip(history, list(history)[1:]):
                        cv2.line(frame, start, end, color, 1)
                    label += ":" + box.track_id[-6:]
                cv2.putText(frame, label, (max(0, x-w//2), max(12, y-h//2-3)), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
            cv2.putText(frame, f"GROUND TRUTH | frame {i} | {metadata['fps']:.2f} FPS", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1)
            writer.write(frame)
    except Exception:
        writer.release()
        output.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        writer.release()
    return count
