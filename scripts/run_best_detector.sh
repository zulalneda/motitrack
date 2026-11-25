#!/usr/bin/env bash
# Birleşik en iyi ayar: büyük model + yüksek çözünürlük + uzun eğitim.
PY=${PY:-.venv/Scripts/python}
$PY scripts/train_detector.py --name yolov8s-e40-960 --data data/processed/yolo-v1/dataset-fast.yaml \
  --config configs/detection/yolov8s-e40-960.json > output/train-yolov8s-e40-960.log 2>&1
