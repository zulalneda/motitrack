"""Annotated video and one-page PDF report for a MotiTrack analysis."""

import subprocess
from pathlib import Path

import cv2
import numpy as np

# BGR colours per WHO class; clusters blue, tracks too short to analyse grey.
WHO_COLORS = {"a": (80, 200, 60), "b": (0, 215, 255), "c": (0, 140, 255), "d": (60, 60, 230)}
CLUSTER_COLOR, SHORT_COLOR = (230, 120, 40), (150, 150, 150)
WHO_NAMES = {"a": "Hızlı ilerleyici", "b": "Yavaş ilerleyici", "c": "İlerleyici olmayan", "d": "Hareketsiz"}
DISCLAIMER = ("Bu rapor tanı koymaz; laboranta ikinci görüş sunan bir karar destek çıktısıdır. "
              "Doğrulama yalnızca toplam ilerleyici (a+b) ve hareketsiz (d) yüzdelerini kapsar; hızlı/yavaş ayrımı "
              "(VISEM laboratuvar verisinde yok) ve ilerleyici olmayan (c) sınıfı doğrulanmamıştır. "
              "Hız değerleri µm/piksel ölçeğine duyarlıdır.")


def render_tracked_video(video: Path, pred: dict, analysis: dict, out: Path, trail: int = 25,
                         max_frames: int | None = None) -> Path:
    """Draw boxes (coloured by WHO class) and short trails; re-encode to H.264 when ffmpeg is available."""
    who = {tid: k["who"] for tid, k in analysis["tracks"].items()}
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 50
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    history: dict[int, list] = {}
    try:
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            for tid, x1, y1, x2, y2, _score, cls in pred.get(index, []):
                color = CLUSTER_COLOR if cls == 1 else WHO_COLORS.get(who.get(tid), SHORT_COLOR)
                history.setdefault(tid, []).append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
                pts = np.array(history[tid][-trail:], dtype=np.int32).reshape(-1, 1, 2)
                if len(pts) > 1:
                    cv2.polylines(frame, [pts], False, color, 1, cv2.LINE_AA)
            writer.write(frame)
            index += 1
    finally:
        cap.release()
        writer.release()
    try:
        import imageio_ffmpeg

        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
        raw.unlink()
    except (ImportError, subprocess.CalledProcessError, OSError):
        raw.replace(out)
    return out


def write_pdf(analysis: dict, out: Path, title: str = "MotiTrack raporu", note: str = DISCLAIMER) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    s, tracks = analysis["summary"], list(analysis["tracks"].values())
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(title, fontsize=16, fontweight="bold")
    ax = fig.add_axes([0.08, 0.80, 0.84, 0.10])
    ax.axis("off")
    lines = [f"Analiz edilen iz: {s['tracks_analyzed']} (toplam {s['tracks_total']}, küme izi {s['cluster_tracks']})",
             f"İlerleyici (a+b): %{s['progressive_percent']:.1f}   İlerleyici olmayan (c): %{s['who_percent']['c']:.1f}"
             f"   Hareketsiz (d): %{s['immotile_percent']:.1f}"]
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=10)
    ax = fig.add_axes([0.10, 0.55, 0.80, 0.20])
    ax.bar([WHO_NAMES[c] for c in "abcd"], [s["who_percent"][c] for c in "abcd"],
           color=["#3cc83c", "#ffd700", "#ff8c00", "#e63c3c"])
    ax.set_ylabel("İz yüzdesi (%)")
    ax.set_title("WHO hareketlilik dağılımı")
    ax.tick_params(axis="x", labelsize=8)
    for i, name in enumerate(("VCL", "VAP", "LIN")):
        ax = fig.add_axes([0.08 + i * 0.31, 0.30, 0.25, 0.17])
        ax.hist([t[name] for t in tracks] or [0], bins=20, color="#2a7f8e")
        ax.set_title(name + ("" if name == "LIN" else " (µm/s)"), fontsize=9)
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.15])
    ax.axis("off")
    means = "  ".join(f"{n}: {s[f'mean_{n}']:.2f}" for n in ("VCL", "VSL", "VAP", "LIN", "STR", "WOB", "ALH")
                      if s.get(f"mean_{n}") is not None)
    ax.text(0, 1, "Ortalama kinematik: " + means, va="top", fontsize=9, wrap=True)
    ax.text(0, 0.45, note, va="top", fontsize=8, wrap=True)
    with PdfPages(out) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out


def tracks_csv(analysis: dict, out: Path) -> Path:
    cols = ["track_id", "who", "VCL", "VSL", "VAP", "LIN", "STR", "WOB", "ALH", "frames"]
    with out.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(cols) + "\n")
        for tid, k in analysis["tracks"].items():
            handle.write(",".join([str(tid), k["who"]] + [f"{k[c]:.4f}" for c in cols[2:9]] + [str(k["frames"])]) + "\n")
    return out
