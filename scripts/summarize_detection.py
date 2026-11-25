"""Print a markdown table of all finished detection runs (output/<run>.json)."""
import json
from pathlib import Path

rows = []
for path in sorted(Path("output").glob("yolo*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("status") != "complete":
        continue
    m, c = d["validation_metrics"], d["config"]
    rows.append((d["name"], d["model"], c["imgsz"], c["epochs"], m["metrics/precision(B)"],
                 m["metrics/recall(B)"], m["metrics/mAP50(B)"], m["metrics/mAP50-95(B)"],
                 d["elapsed_seconds"] / 60))
print("| Run | Model | imgsz | Epoch | P | R | mAP@0.5 | mAP@0.5:0.95 | Süre (dk) |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| {} | {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.0f} |".format(*r))
