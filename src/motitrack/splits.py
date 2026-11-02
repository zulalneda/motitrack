"""Deterministic participant-level assignment; never infer identity from filenames."""

import csv
import hashlib
import json
from pathlib import Path
import random


def make_split(report: dict, participants: Path, counts: list[int], seed: int) -> dict:
    if report.get("errors"):
        raise ValueError("Resolve audit errors before creating a split")
    mapping = {}
    with participants.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["sequence_id", "participant_id"]:
            raise ValueError("CSV header must be sequence_id,participant_id")
        for row in reader:
            sid, pid = row["sequence_id"].strip(), row["participant_id"].strip()
            if not sid or not pid or sid in mapping:
                raise ValueError("Empty or duplicate participant mapping")
            mapping[sid] = pid
    sequences = {s["sequence_id"] for s in report["sequences"]}
    if set(mapping) != sequences:
        raise ValueError("Participant mapping must match audit sequence IDs exactly")
    people = sorted(set(mapping.values()))
    if len(counts) != 3 or any(c <= 0 for c in counts) or sum(counts) != len(people):
        raise ValueError(f"Train/val/test counts must be positive and sum to {len(people)} participants")
    random.Random(seed).shuffle(people)
    groups = {}
    offset = 0
    for name, count in zip(("train", "val", "test"), counts):
        selected = sorted(people[offset:offset+count])
        groups[name] = {"participants": selected, "sequences": sorted(s for s, p in mapping.items() if p in selected)}
        offset += count
    fingerprint = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    return {"schema_version": 1, "seed": seed, "audit_sha256": fingerprint,
            "excluded_frames": {s["sequence_id"]: s["excluded_frames"] for s in report["sequences"] if s.get("excluded_frames")},
            "frame_policy": "Use annotated frames only; excluded frames are unknown, not negative examples. Preserve original frame indices and timing.",
            "participants_sha256": hashlib.sha256(participants.read_bytes()).hexdigest(), "groups": groups}
