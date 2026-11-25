"""Gradio demo: upload a microscope video -> tracked video + WHO motility report."""
import argparse
import tempfile
from pathlib import Path

import gradio as gr

from motitrack.pipeline import analyze_video, load_config
from motitrack.report import WHO_NAMES, render_tracked_video, tracks_csv, write_pdf

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "output" / "best-detector-yolov8s-e40-960.pt"
TRACKER = ROOT / "configs" / "tracking" / "bytetrack-tuned.yaml"
CONFIG = ROOT / "configs" / "kinematics.json"
IMGSZ = 960


def build(weights: Path = WEIGHTS):
    import torch

    device = "0" if torch.cuda.is_available() else "cpu"
    cfg = load_config(CONFIG)

    def process(video, max_seconds, progress=gr.Progress()):
        if video is None:
            raise gr.Error("Önce bir video yükleyin.")
        work = Path(tempfile.mkdtemp(prefix="motitrack_"))
        progress(0.05, desc="Tespit ve takip")
        analysis, pred = analyze_video(weights, Path(video), cfg, TRACKER, IMGSZ, device=device,
                                       max_seconds=max_seconds)
        if not analysis["tracks"]:
            raise gr.Error("Analiz edilebilecek iz bulunamadı (video çok kısa ya da sperm tespit edilemedi).")
        progress(0.7, desc="Video çiziliyor")
        tracked = render_tracked_video(Path(video), pred, analysis, work / "tracked.mp4", max_frames=len(pred))
        pdf = write_pdf(analysis, work / "rapor.pdf")
        csv = tracks_csv(analysis, work / "izler.csv")
        s = analysis["summary"]
        table = [[WHO_NAMES[c], f"{s['who_percent'][c]:.1f}"] for c in "abcd"]
        table.append(["İlerleyici toplam (a+b)", f"{s['progressive_percent']:.1f}"])
        info = (f"{s['tracks_analyzed']} iz analiz edildi (toplam {s['tracks_total']}, {s['cluster_tracks']} küme). "
                f"µm/piksel = {cfg['um_per_pixel']} (kalibrasyon altkümesinden; optik düzene bağlı).")
        return str(tracked), table, info, str(pdf), str(csv)

    with gr.Blocks(title="MotiTrack") as demo:
        gr.Markdown("# MotiTrack\nSperm tespiti, takibi ve WHO motilite raporu. "
                    "**Karar destek aracıdır; tanı koymaz.** Doğrulama yalnızca toplam ilerleyici (a+b) ve hareketsiz (d) "
                    "için yapıldı; hızlı/yavaş ayrımı ve ilerleyici olmayan (c) sınıfı doğrulanmadı.")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Mikroskop videosu")
                seconds = gr.Slider(5, 120, value=30, step=5, label="İşlenecek süre (sn)")
                run = gr.Button("Analiz et", variant="primary")
            with gr.Column():
                out_video = gr.Video(label="İzli video (yeşil: hızlı, sarı: yavaş, turuncu: ilerleyici olmayan, "
                                           "kırmızı: hareketsiz, mavi: küme)")
        table = gr.Dataframe(headers=["Sınıf", "İz yüzdesi (%)"], label="WHO hareketlilik", interactive=False)
        info = gr.Markdown()
        with gr.Row():
            pdf = gr.File(label="PDF rapor")
            csv = gr.File(label="Sperm başına kinematik (CSV)")
        run.click(process, [video, seconds], [out_video, table, info, pdf, csv])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build(args.weights).launch(share=args.share)
