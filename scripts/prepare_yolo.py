"""Export frozen VISEM data for an initial YOLO detector experiment."""
import argparse
import json
from pathlib import Path

from motitrack.detection.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/visem-tracking"))
    parser.add_argument("--frozen", type=Path, default=Path("data/splits/visem-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stride", type=int, default=10)
    parser.add_argument("--val-stride", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.frozen, args.output, args.train_stride, args.val_stride)["groups"], indent=2))


if __name__ == "__main__":
    main()
