import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("freeze", Path(__file__).parents[1] / "scripts/freeze_dataset.py")
freeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freeze)


def test_metadata_join_rejects_mismatched_ids_and_incomplete_audit(tmp_path):
    metadata = tmp_path / "participants.csv"
    metadata.write_text("ID,private_value\n" + "".join(f"{i},not-exported\n" for i in range(20)))
    report = {"errors": [], "sequences": [
        {"sequence_id": str(i), "video": f"{i}/{i}.mp4", "frame_count": 10, "decoded_frames": 10}
        for i in range(20)
    ]}
    assert freeze.participant_ids(metadata, report) == list(map(str, range(20)))
    report["sequences"][0]["decoded_frames"] = 9
    with pytest.raises(ValueError, match="full-decode"):
        freeze.participant_ids(metadata, report)
    report["sequences"][0]["decoded_frames"] = 10
    metadata.write_text(metadata.read_text().replace("19,", "20,"))
    with pytest.raises(ValueError, match="matching"):
        freeze.participant_ids(metadata, report)
