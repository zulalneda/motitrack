"""Detect once, associate many times: lets tracker settings be swept without rerunning the detector."""

from pathlib import Path

import numpy as np
import yaml


def detect_video(weights: Path, video: Path, imgsz: int = 640, conf: float = 0.05,
                 device: str = "0") -> tuple[list[np.ndarray], tuple[int, int]]:
    """Per-frame detections as arrays (n, 6) = x1, y1, x2, y2, score, class (pixels)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dets, shape = [], None
    for result in model.predict(source=str(video), stream=True, imgsz=imgsz, conf=conf,
                                device=device, verbose=False):
        shape = result.orig_shape
        b = result.boxes
        dets.append(np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                     b.cls.cpu().numpy()]).astype(np.float32).reshape(-1, 6))
    return dets, shape


def associate(dets: list[np.ndarray], shape: tuple[int, int], cfg: dict, fps: float = 50,
              video: Path | None = None) -> dict[int, list[tuple]]:
    """Apply an Ultralytics tracker (cfg dict as in configs/tracking/*.yaml) to cached detections.

    BoT-SORT with global motion compensation needs the frames, so `video` is decoded in that case.
    """
    import cv2
    import torch
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import BaseTrack
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    BaseTrack.reset_id()
    args = IterableSimpleNamespace(**cfg)
    tracker = (BOTSORT if cfg["tracker_type"] == "botsort" else BYTETracker)(args, frame_rate=int(fps))
    cap = cv2.VideoCapture(str(video)) if cfg["tracker_type"] == "botsort" and video else None
    pred = {}
    try:
        for index, det in enumerate(dets):
            frame = None
            if cap is not None:
                ok, frame = cap.read()
                frame = frame if ok else None
            if frame is None:
                frame = np.zeros((*shape, 3), dtype=np.uint8)
            tracks = tracker.update(Boxes(torch.as_tensor(det), shape), frame)
            pred[index] = [(int(t[4]), *map(float, t[:4]), float(t[5]), int(t[6])) for t in tracks]
    finally:
        if cap is not None:
            cap.release()
    return pred


def load_tracker_cfg(path: Path, **overrides) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.update(overrides)
    return cfg
