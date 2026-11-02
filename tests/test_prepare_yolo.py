import hashlib
import json

import cv2
import numpy as np
import pytest

from motitrack.data import audit, save_json
from motitrack.detection.prepare import load_frozen, prepare, sha256


@pytest.fixture
def frozen_data(tmp_path):
    root = tmp_path / "raw"
    for sid in ("1", "2", "3"):
        directory = root / sid
        (directory / "labels").mkdir(parents=True)
        (directory / "labels_ftid").mkdir()
        path = directory / f"{sid}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
        assert writer.isOpened()
        for index in range(5):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            if sid == "3" and index == 1:
                continue
            (directory / "labels" / f"{sid}_frame_{index}.txt").write_text("0 .5 .5 .1 .1\n")
            (directory / "labels_ftid" / f"{sid}_frame_{index}_with_ftid.txt").write_text("feature 0 .5 .5 .1 .1\n")
        writer.release()
        save_json(directory / "source.json", {"files": [{"path": path.name, "sha256": sha256(path)}]})
    report = audit(root, decode=True, exclusions={"3": {"frames": [1], "reason": "Missing in source"}})
    frozen = tmp_path / "frozen"
    save_json(frozen / "audit.json", report)
    mapping = frozen / "participants.csv"
    mapping.write_text("sequence_id,participant_id\n1,A\n2,B\n3,C\n", newline="\n")
    split = {"audit_sha256": hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest(),
             "participants_sha256": sha256(mapping), "excluded_frames": {"3": [1]},
             "groups": {name: {"sequences": [sid], "participants": [pid]}
                        for name, sid, pid in [("train", "1", "A"), ("val", "2", "B"), ("test", "3", "C")]}}
    save_json(frozen / "split.json", split)
    return root, frozen


def test_export_preserves_indices_excludes_unknown_frames_and_holds_out_test(frozen_data, tmp_path):
    root, frozen = frozen_data
    output = tmp_path / "export"
    summary = prepare(root, frozen, output, train_stride=2)
    assert {g: r["images"] for g, r in summary["groups"].items()} == {"train": 3, "val": 5, "test": 4}
    assert not (output / "images/test/3_frame_000001.jpg").exists()
    assert (output / "images/test/3_frame_000002.jpg").exists()
    assert "test" not in json.loads((output / "dataset.yaml").read_text())
    assert "test,3,2,0.200000000" in (output / "frames.csv").read_text()
    assert len((output / "labels/train/1_frame_000000.txt").read_text().split()) == 5
    with pytest.raises(ValueError, match="exists"):
        prepare(root, frozen, output)


def test_export_rejects_changed_source_and_leaky_split(frozen_data, tmp_path):
    root, frozen = frozen_data
    (root / "1/1.mp4").write_bytes((root / "1/1.mp4").read_bytes() + b"changed")
    with pytest.raises(ValueError, match="differs"):
        prepare(root, frozen, tmp_path / "export")
    assert not (tmp_path / "export").exists()
    split = json.loads((frozen / "split.json").read_text())
    split["groups"]["val"] = split["groups"]["train"]
    save_json(frozen / "split.json", split)
    with pytest.raises(ValueError, match="leakage"):
        load_frozen(frozen)
