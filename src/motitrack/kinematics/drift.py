"""Slide drift removal: subtract the median frame-to-frame displacement of all tracks."""

import numpy as np


def estimate_drift(tracks: dict, n_frames: int, min_tracks: int = 5) -> np.ndarray:
    """Cumulative drift position per frame, shape (n_frames, 2), in the tracks' units.

    tracks: {track_id: array (n, 3) of [frame, x, y]}. Per frame the median displacement of
    all tracks seen in both that frame and the previous one is taken; frames with fewer than
    `min_tracks` such tracks contribute no drift.
    """
    steps = [[] for _ in range(n_frames)]
    for arr in tracks.values():
        arr = np.asarray(arr, dtype=float)
        consecutive = np.diff(arr[:, 0]) == 1
        for (f, x, y), (_, x0, y0), ok in zip(arr[1:], arr[:-1], consecutive):
            if ok:
                steps[int(f)].append((x - x0, y - y0))
    delta = np.zeros((n_frames, 2))
    for f, s in enumerate(steps):
        if len(s) >= min_tracks:
            delta[f] = np.median(np.asarray(s), axis=0)
    return np.cumsum(delta, axis=0)


def remove_drift(tracks: dict, drift: np.ndarray) -> dict:
    out = {}
    for tid, arr in tracks.items():
        arr = np.asarray(arr, dtype=float).copy()
        arr[:, 1:] -= drift[arr[:, 0].astype(int)]
        out[tid] = arr
    return out
