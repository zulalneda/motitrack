"""Small command-line interface for the first data preparation milestone."""

import argparse
import csv
import json
from pathlib import Path

from .data import audit, save_json
from .preview import render
from .splits import make_split


def main() -> int:
    parser = argparse.ArgumentParser(prog="motitrack")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("audit", help="Check labels, video metadata and frame alignment")
    scan.add_argument("root", type=Path)
    scan.add_argument("--output", type=Path, required=True)
    scan.add_argument("--participant-template", type=Path)
    scan.add_argument("--decode", action="store_true", help="Decode every video frame and compare with metadata")
    scan.add_argument("--exclusions", type=Path, help="Reviewed missing-frame exclusions JSON")
    split = sub.add_parser("split", help="Freeze a participant-level train/val/test split")
    split.add_argument("report", type=Path)
    split.add_argument("--participants", type=Path, required=True)
    split.add_argument("--counts", type=int, nargs=3, default=[14, 3, 3])
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--output", type=Path, required=True)
    preview = sub.add_parser("preview", help="Render ground-truth boxes and trails")
    preview.add_argument("sequence", type=Path)
    preview.add_argument("--output", type=Path, required=True)
    preview.add_argument("--max-frames", type=int, default=150)
    preview.add_argument("--trail", type=int, default=25)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output exists; use a new path to preserve previous results")
        if args.command == "audit":
            if args.participant_template and (args.participant_template.exists() or args.participant_template.resolve() == args.output.resolve()):
                raise ValueError("Participant template must be a separate, new file")
            exclusions = json.loads(args.exclusions.read_text(encoding="utf-8")) if args.exclusions else None
            report = audit(args.root, args.decode, exclusions)
            save_json(args.output, report)
            if args.participant_template:
                args.participant_template.parent.mkdir(parents=True, exist_ok=True)
                with args.participant_template.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["sequence_id", "participant_id"])
                    writer.writerows((s["sequence_id"], "") for s in report["sequences"])
            print(f"{len(report['sequences'])} sequences; {len(report['errors'])} errors; {len(report['warnings'])} warnings. Report: {args.output}")
            return 1 if report["errors"] else 0
        if args.command == "split":
            report = json.loads(args.report.read_text(encoding="utf-8"))
            save_json(args.output, make_split(report, args.participants, args.counts, args.seed))
            print(f"Participant split saved: {args.output}")
        else:
            count = render(args.sequence, args.output, args.max_frames, args.trail)
            print(f"Rendered {count} ground-truth frames: {args.output}")
        return 0
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
