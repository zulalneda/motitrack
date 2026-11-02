"""Freeze the official 20-sequence dataset after a full decode audit.

Only the source CSV's anonymous ID column is exported, never clinical values.
This identity join is specific to Zenodo 7293726's numbered Train directories.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from motitrack.data import save_json
from motitrack.splits import make_split


def participant_ids(metadata: Path, report: dict) -> list[str]:
    rows = list(csv.DictReader(io.StringIO(metadata.read_text(encoding="utf-8-sig"))))
    ids = [row.get("ID", "").strip() for row in rows]
    sequences = report["sequences"]
    sids = [s["sequence_id"] for s in sequences]
    if (len(ids) != 20 or len(set(ids)) != 20 or not all(i.isdecimal() for i in ids)
            or len(sids) != 20 or set(sids) != set(ids)):
        raise ValueError("Official metadata must have exactly 20 distinct IDs matching the 20 sequences")
    if any(s.get("video") != f"{s['sequence_id']}/{s['sequence_id']}.mp4" for s in sequences):
        raise ValueError("Unexpected official video layout; do not infer participant IDs")
    if report.get("errors") or any(s.get("decoded_frames", 0) != s.get("frame_count", -1) for s in sequences):
        raise ValueError("A successful full-decode audit is required")
    return sorted(ids, key=int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    ids = participant_ids(args.metadata, report)
    if args.output_dir.exists():
        parser.error("Output directory already exists; frozen versions are immutable")
    args.output_dir.mkdir(parents=True)
    mapping = args.output_dir / "participants.csv"
    with mapping.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sequence_id", "participant_id"])
        writer.writerows((pid, pid) for pid in ids)
    split = make_split(report, mapping, [14, 3, 3], args.seed)
    summaries = {}
    for name, group in split["groups"].items():
        selected = [s for s in report["sequences"] if s["sequence_id"] in group["sequences"]]
        summaries[name] = {
            "participants": len(group["participants"]),
            "video_frames": sum(s["frame_count"] for s in selected),
            "annotated_frames": sum(s["label_frames"] for s in selected),
            "classes": {str(c): sum(s["classes"][str(c)] for s in selected) for c in range(3)},
            "excluded_frames": sum(len(s.get("excluded_frames", [])) for s in selected),
        }
    save_json(args.output_dir / "audit.json", report)
    save_json(args.output_dir / "split.json", split)
    save_json(args.output_dir / "summary.json", summaries)
    save_json(args.output_dir / "provenance.json", {
        "source": "https://zenodo.org/records/7293726",
        "metadata_member": args.metadata.name,
        "metadata_sha256": hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        "identity_evidence": "The paper describes 20 videos from 20 different participants. All 20 numbered Train sequence/video IDs exactly match the unique ID column of participant_related_data_Train.csv.",
        "paper": "https://doi.org/10.1038/s41597-023-02173-4",
        "scope": "Official annotated Train subset only. Do not reuse this identity join for other distributions or additional VISEM clips without verification.",
        "protocol": "14/3/3 participants, seeded shuffle of sorted IDs; no model training or metric-based split selection. Missing-label exclusions are carried in split.json.",
    })
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
