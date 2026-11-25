"""CASA kinematic parameters from one drift-corrected track.

Definitions (positions in micrometres, time in seconds):
  VCL = actual path length / time          VSL = |end - start| / time
  VAP = smoothed (average) path length / time
  LIN = VSL / VCL   STR = VSL / VAP   WOB = VAP / VCL
  ALH = 2 * mean distance of the actual path from the average path (lateral head amplitude)
"""

import numpy as np

NAMES = ("VCL", "VSL", "VAP", "LIN", "STR", "WOB", "ALH")


def fill_gaps(track: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing frames; track is [frame, x, y]. Returns (n, 2) per frame."""
    track = np.asarray(track, dtype=float)
    frames = np.arange(int(track[0, 0]), int(track[-1, 0]) + 1)
    return np.column_stack([np.interp(frames, track[:, 0], track[:, 1]),
                            np.interp(frames, track[:, 0], track[:, 2])])


def moving_average(xy: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average over `window` points ('valid' region only)."""
    kernel = np.ones(window) / window
    return np.column_stack([np.convolve(xy[:, i], kernel, mode="valid") for i in range(2)])


def path_length(xy: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def kinematics(track: np.ndarray, fps: float, um_per_pixel: float, window: int = 5) -> dict:
    """track: [frame, x_px, y_px]. Needs at least `window` points after gap filling."""
    xy = fill_gaps(track) * um_per_pixel
    n = len(xy)
    if n < max(window, 3):
        raise ValueError("Track too short")
    duration = (n - 1) / fps
    vcl = path_length(xy) / duration
    vsl = float(np.linalg.norm(xy[-1] - xy[0])) / duration
    avg = moving_average(xy, window)
    vap = path_length(avg) / ((len(avg) - 1) / fps) if len(avg) > 1 else 0.0
    half = window // 2
    deviation = np.linalg.norm(xy[half:half + len(avg)] - avg, axis=1)
    ratio = lambda a, b: float(a / b) if b > 0 else 0.0
    return {"VCL": vcl, "VSL": vsl, "VAP": vap, "LIN": ratio(vsl, vcl), "STR": ratio(vsl, vap),
            "WOB": ratio(vap, vcl), "ALH": float(2 * deviation.mean()), "frames": n}
