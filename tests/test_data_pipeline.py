import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from motitrack.cli import main
from motitrack.data import audit, index_labels, read_labels
from motitrack.preview import render
from motitrack.splits import make_split


@pytest.fixture
def sequence(tmp_path):
    directory = tmp_path / "dataset" / "clip"
    for name in ("labels", "labels_ftid"):
        (directory / name).mkdir(parents=True)
    video = cv2.VideoWriter(str(directory / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    assert video.isOpened()
    for i in range(5):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.circle(frame, (40+i*5, 60), 5, (200, 200, 200), -1)
        video.write(frame)
        row = f"0 {(40+i*5)/160} 0.5 0.1 0.1\n"
        (directory / "labels" / f"clip_frame_{i}.txt").write_text(row)
        (directory / "labels_ftid" / f"clip_frame_{i}_with_ftid.txt").write_text("feature-abc " + row)
    video.release()
    return directory


def test_audit_and_preview_round_trip(sequence, tmp_path):
    report = audit(sequence.parent)
    assert report["errors"] == []
    assert report["sequences"][0]["classes"] == {"0": 5, "1": 0, "2": 0}
    assert report["sequences"][0]["unique_tracks"] == 1
    output = tmp_path / "preview.mp4"
    assert render(sequence, output, 5) == 5
    cap = cv2.VideoCapture(str(output))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    assert len(frames) == 5
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
    assert frames[-1][:, :, 1].sum() > 0
    cap.release()
    with pytest.raises(ValueError, match="exists"):
        render(sequence, output)


@pytest.mark.parametrize("row", [
    "id 0 nan .5 .1 .1", "id 0 .5 .5 0 .1", "id 3 .5 .5 .1 .1",
    "id 0 .5 .5 .1", "id 0 2 .5 .1 .1", "id 0 .5 .5 .1 .1\nid 0 .5 .5 .1 .1",
])
def test_bad_labels_fail_with_line_context(tmp_path, row):
    file = tmp_path / "bad.txt"
    file.write_text(row)
    with pytest.raises(ValueError, match="bad.txt:"):
        read_labels(file, True)


def test_empty_labels_are_valid_but_missing_are_not(sequence, tmp_path):
    path = sequence / "labels_ftid" / "clip_frame_2_with_ftid.txt"
    path.write_text("")
    assert read_labels(path, True) == []
    assert any("boxes differ" in error for error in audit(sequence.parent)["errors"])
    path.unlink()
    report = audit(sequence.parent)
    assert report["sequences"][0]["missing_frames"] == [2]
    with pytest.raises(ValueError, match="Missing annotation"):
        render(sequence, tmp_path / "no.mp4", 5)
    assert not (tmp_path / "no.mp4").exists()


def test_numeric_frame_index_and_duplicate_detection(sequence):
    folder = sequence / "labels"
    (folder / "clip_frame_10.txt").write_text("")
    assert 10 in index_labels(folder)
    (folder / "other_frame_0.txt").write_text("")
    with pytest.raises(ValueError, match="Duplicate"):
        index_labels(folder)


def test_split_keeps_all_clips_of_a_person_together(tmp_path):
    report = {"errors": [], "sequences": [{"sequence_id": sid} for sid in ["a1", "a2", "b", "c"]]}
    mapping = tmp_path / "participants.csv"
    mapping.write_text("sequence_id,participant_id\na1,A\na2,A\nb,B\nc,C\n")
    first = make_split(report, mapping, [1, 1, 1], 42)
    assert first == make_split(report, mapping, [1, 1, 1], 42)
    groups = list(first["groups"].values())
    assert any(g["sequences"] == ["a1", "a2"] for g in groups)
    assert len({p for group in groups for p in group["participants"]}) == 3
    with pytest.raises(ValueError, match="sum to"):
        make_split(report, mapping, [14, 3, 3], 42)
    mapping.write_text("sequence_id,participant_id\na1,\na2,A\nb,B\nc,C\n")
    with pytest.raises(ValueError, match="Empty"):
        make_split(report, mapping, [1, 1, 1], 42)
    report["errors"] = ["bad data"]
    with pytest.raises(ValueError, match="Resolve"):
        make_split(report, mapping, [1, 1, 1], 42)


def test_cli_writes_report_and_blank_identity_template(sequence, tmp_path, monkeypatch):
    report = tmp_path / "audit.json"
    template = tmp_path / "participants.csv"
    monkeypatch.setattr("sys.argv", ["motitrack", "audit", str(sequence.parent), "--output", str(report), "--participant-template", str(template)])
    assert main() == 0
    assert json.loads(report.read_text())["errors"] == []
    with template.open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"sequence_id": "clip", "participant_id": ""}]
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_audit_fails_empty_dataset(tmp_path):
    with pytest.raises(ValueError, match="No labels"):
        audit(tmp_path)


def test_full_decode_matches_metadata(sequence):
    report = audit(sequence.parent, decode=True)
    assert report["errors"] == []
    assert report["sequences"][0]["decoded_frames"] == 5


def test_reviewed_missing_frames_are_explicitly_excluded(sequence):
    (sequence / "labels" / "clip_frame_2.txt").unlink()
    (sequence / "labels_ftid" / "clip_frame_2_with_ftid.txt").unlink()
    exclusions = {"clip": {"frames": [2], "reason": "Absent in source archive"}}
    report = audit(sequence.parent, exclusions=exclusions)
    assert report["errors"] == []
    assert report["warnings"]
    assert report["sequences"][0]["excluded_frames"] == [2]
    assert report["sequences"][0]["missing_frames"] == [2]
    exclusions["clip"]["frames"] = [1]
    assert audit(sequence.parent, exclusions=exclusions)["errors"]
    with pytest.raises(ValueError, match="unknown"):
        audit(sequence.parent, exclusions={"other": {"frames": [2], "reason": "bad"}})
