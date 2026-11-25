import cv2
import numpy as np

from motitrack.pipeline import analyze_tracks
from motitrack.report import render_tracked_video, tracks_csv, write_pdf


def _fixture(tmp_path, frames=60):
    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 50, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    pred = {f: [(tid, 5 * tid + f * 0.2, 10, 5 * tid + f * 0.2 + 6, 16, 0.9, 0) for tid in range(1, 6)]
            for f in range(frames)}
    cfg = {"fps": 50, "um_per_pixel": 0.5, "min_track_frames": 25, "who": {}}
    return video, pred, analyze_tracks(pred, frames, cfg)


def test_video_pdf_and_csv_are_written(tmp_path):
    video, pred, analysis = _fixture(tmp_path)
    out = render_tracked_video(video, pred, analysis, tmp_path / "t.mp4")
    assert out.exists() and out.stat().st_size > 0
    assert write_pdf(analysis, tmp_path / "r.pdf").stat().st_size > 1000
    lines = tracks_csv(analysis, tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("track_id,who") and len(lines) == 1 + len(analysis["tracks"])
