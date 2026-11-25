"""Stage 1 of clinical validation: track every unseen VISEM participant and cache the tracks.

Only the first --max-seconds of each video are processed. Participants that belong to the
detector's training/validation/test split are skipped, so the detector never saw these videos.
"""
import argparse
from pathlib import Path

from motitrack.tracking.track import track_video, write_mot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tracker", type=Path, default=Path("configs/tracking/bytetrack.yaml"))
    ap.add_argument("--videos", type=Path, default=Path("data/raw/visem/videos"))
    ap.add_argument("--participants", type=Path, default=Path("data/splits/visem-v1/participants.csv"))
    ap.add_argument("--max-seconds", type=float, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    labeled = {l.split(",")[1] for l in args.participants.read_text().splitlines()[1:] if l}
    out = Path("output/visem-tracks") / args.name
    out.mkdir(parents=True, exist_ok=True)
    for video in sorted(args.videos.glob("*.avi"), key=lambda p: int(p.name.split("_")[0])):
        pid = video.name.split("_")[0]
        target = out / f"{pid}.txt"
        if pid in labeled or target.exists():
            continue
        import cv2
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 50
        cap.release()
        pred = track_video(args.weights, video, args.tracker, args.imgsz, args.conf, args.device,
                           max_frames=int(args.max_seconds * fps))
        write_mot(pred, target)
        print(pid, f"{len(pred)} frames", flush=True)


if __name__ == "__main__":
    main()
