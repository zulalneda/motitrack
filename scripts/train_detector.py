"""Train a small detector; only the frozen validation group is evaluated."""

import argparse
import json
import os
from pathlib import Path
import platform
import time

from motitrack.data import save_json
from motitrack.detection.prepare import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/yolo-v1/dataset.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/detection/yolov8n-pilot.json"))
    parser.add_argument("--device", default="0", help="GPU index or cpu; no silent device fallback")
    parser.add_argument("--name", default="yolov8n-pilot-v1")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"), help="Checkpoint directory; may point to mounted Drive")
    args = parser.parse_args()
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.name):
        parser.error("Name must contain only letters, digits, hyphen or underscore")
    run_dir = args.project / args.name
    record_path = Path("output") / f"{args.name}.json"
    if run_dir.exists() or record_path.exists():
        parser.error("Run already exists; use a new name")
    dataset = json.loads(args.data.read_text(encoding="utf-8"))
    if "test" in dataset:
        parser.error("Training configuration must not reference the held-out test group")
    manifest_path = args.data.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_name = config.pop("model")
    os.environ["YOLO_CONFIG_DIR"] = str(Path("output/ultralytics").resolve())
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    import ultralytics
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "wandb": False, "mlflow": False})
    torch.set_num_threads(6)
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; inspect the environment or explicitly select --device cpu")
    record = {
        "status": "running", "name": args.name, "model": model_name, "config": config,
        "device": args.device, "python": platform.python_version(),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if args.device != "cpu" else None,
        "dataset_manifest_sha256": sha256(manifest_path),
        "split_sha256": manifest["split_sha256"], "data_groups": manifest["groups"],
        "test_evaluated": False,
    }
    save_json(record_path, record)
    started = time.monotonic()
    try:
        model = YOLO(model_name)
        metrics = model.train(data=str(args.data.resolve()), device=args.device,
                              project=str(args.project), name=args.name, exist_ok=False, **config)
        saved = Path(model.trainer.save_dir)
        best = saved / "weights/best.pt"
        record.update(status="complete", elapsed_seconds=time.monotonic()-started,
                      validation_metrics={k: float(v) for k, v in metrics.results_dict.items()},
                      weights_sha256=sha256(best), run_directory=str(saved))
        save_json(record_path, record)
        print(json.dumps(record["validation_metrics"], indent=2))
    except BaseException as exc:
        record.update(status="failed", elapsed_seconds=time.monotonic()-started, error=str(exc))
        save_json(record_path, record)
        raise


if __name__ == "__main__":
    main()
