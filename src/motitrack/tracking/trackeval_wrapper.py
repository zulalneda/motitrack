"""HOTA / IDF1 / ID switches with TrackEval for one sequence (class-agnostic, IoU boxes)."""

import numpy as np

# TrackEval still uses aliases removed in NumPy >= 1.24.
for _alias, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _type)

from trackeval.metrics import CLEAR, HOTA, Identity


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,4), b: (m,4) in x1,y1,x2,y2 -> (n,m)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def evaluate(gt: dict[int, list[tuple]], pred: dict[int, list[tuple]], frames: list[int]) -> dict:
    """gt/pred: {frame: [(id, x1, y1, x2, y2, ...), ...]}; only `frames` are scored."""
    gt_map, pr_map = {}, {}
    data = {"num_timesteps": len(frames), "gt_ids": [], "tracker_ids": [], "similarity_scores": [],
            "num_gt_dets": 0, "num_tracker_dets": 0}
    for f in frames:
        g, p = gt.get(f, []), pred.get(f, [])
        gt_ids = [gt_map.setdefault(r[0], len(gt_map)) for r in g]
        pr_ids = [pr_map.setdefault(r[0], len(pr_map)) for r in p]
        data["gt_ids"].append(np.array(gt_ids, dtype=int))
        data["tracker_ids"].append(np.array(pr_ids, dtype=int))
        data["similarity_scores"].append(
            _iou(np.array([r[1:5] for r in g], dtype=float).reshape(-1, 4),
                 np.array([r[1:5] for r in p], dtype=float).reshape(-1, 4)))
        data["num_gt_dets"] += len(g)
        data["num_tracker_dets"] += len(p)
    data["num_gt_ids"], data["num_tracker_ids"] = len(gt_map), len(pr_map)
    hota, ident, clear = HOTA().eval_sequence(data), Identity().eval_sequence(data), CLEAR().eval_sequence(data)
    return {"HOTA": float(np.mean(hota["HOTA"])), "DetA": float(np.mean(hota["DetA"])),
            "AssA": float(np.mean(hota["AssA"])), "IDF1": float(ident["IDF1"]),
            "IDSW": int(clear["IDSW"]), "MOTA": float(clear["MOTA"]),
            "gt_ids": len(gt_map), "pred_ids": len(pr_map)}
