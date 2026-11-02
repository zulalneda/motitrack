"""Exercise archive selection and resumability without network requests."""

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

spec = importlib.util.spec_from_file_location("downloader", Path(__file__).parents[1] / "scripts/download_sample.py")
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def test_download_selects_only_video_and_labels_and_resumes(tmp_path):
    path = tmp_path / "fixture.zip"
    prefix = downloader.PREFIX + "11/"
    with ZipFile(path, "w") as archive:
        archive.writestr(prefix + "11.mp4", b"test video bytes")
        archive.writestr(prefix + "labels/11_frame_0.txt", "0 .5 .5 .1 .1")
        archive.writestr(prefix + "labels_ftid/11_frame_0_with_ftid.txt", "ID 0 .5 .5 .1 .1")
        archive.writestr(prefix + "images/11_frame_0.jpg", "not selected")
    output = tmp_path / "dataset"
    with ZipFile(path) as archive:
        downloader.download_sequence(archive, "11", output, False)
        assert not (output / "11/images").exists()
        downloader.download_sequence(archive, "11", output, True)
        target = output / "11/11.mp4"
        original = target.read_bytes()
        target.write_bytes(b"X" * len(original))
        with pytest.raises(ValueError, match="differs"):
            downloader.download_sequence(archive, "11", output, True)
        assert target.read_bytes() != original  # Never silently replace a changed local file.
        with pytest.raises(ValueError, match="Expected one video"):
            downloader.download_sequence(archive, "99", output, False)


def test_http_buffer_ends_at_member_boundary(monkeypatch):
    calls = []
    monkeypatch.setattr(downloader.RemoteFetcher, "fetch", lambda self, span, stream=False: calls.append((span, stream)))
    monkeypatch.setattr(downloader.BufferedFetcher, "boundaries", [0, 100, 2_500_000, 3_000_000])
    fetcher = downloader.BufferedFetcher("https://example.invalid")
    fetcher.fetch((100, 200), stream=True)
    assert calls == [((100, 2_499_999), False)]
