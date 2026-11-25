#!/usr/bin/env bash
# Sırayla tespit deneyleri (yalnızca doğrulama grubu değerlendirilir).
set -u
PY=${PY:-.venv/Scripts/python}
for name in yolov8n-e20-640 yolov8s-e20-640 yolo11n-e20-640 yolov8n-e20-960; do
  $PY scripts/train_detector.py --name "$name" --data data/processed/yolo-v1/dataset-fast.yaml --config "configs/detection/$name.json" \
    > "output/train-$name.log" 2>&1 || echo "FAILED: $name"
done
