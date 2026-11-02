"""Download annotated sequences from the official archive using HTTP ranges.

Usage: python scripts/download_sample.py --sequence 11 --output data/raw/sample
Requires: pip install -e '.[download]'
"""

import argparse
import bisect
import hashlib
import json
from pathlib import Path, PurePosixPath
import zlib

from remotezip import RemoteFetcher, RemoteZip

URL = "https://zenodo.org/records/7293726/files/VISEM-Tracking.zip?download=1"
PREFIX = "VISEM_Tracking_Train_v4/Train/"


class BufferedFetcher(RemoteFetcher):
    """Read adjacent tiny labels in 2 MB blocks instead of one HTTP call per label."""

    boundaries = []

    def fetch(self, data_range, stream=False):
        start, end = data_range
        if stream and start >= 0 and end is not None:
            # End at a ZIP member boundary: a partial next header can otherwise
            # look like a truncated archive when RemoteIO reuses this buffer.
            index = bisect.bisect_left(self.boundaries, start + 2*1024*1024)
            stop = self.boundaries[index] - 1 if index < len(self.boundaries) else end
            return super().fetch((start, max(end, stop)), stream=False)
        return super().fetch(data_range, stream=stream)


def selected_members(infos, sequence):
    prefix = f"{PREFIX}{sequence}/"
    selected = []
    for info in infos:
        if not info.filename.startswith(prefix) or info.is_dir():
            continue
        relative = PurePosixPath(info.filename[len(prefix):])
        if (len(relative.parts) == 1 and relative.suffix == ".mp4") or (
            len(relative.parts) == 2 and relative.parts[0] in {"labels", "labels_ftid"}
            and relative.suffix == ".txt"
        ):
            selected.append((info, relative))
    if sum(relative.suffix == ".mp4" for _, relative in selected) != 1:
        raise ValueError(f"Expected one video for sequence {sequence}")
    return sorted(selected, key=lambda pair: pair[0].header_offset)


def verified_existing(path, info):
    """Resume only files matching the archive's size and CRC, never trust existence."""
    return (path.is_file() and path.stat().st_size == info.file_size
            and zlib.crc32(path.read_bytes()) == info.CRC)


def download_sequence(archive, sequence, output, resume):
    destination = output.resolve() / sequence
    if destination.exists() and not resume:
        raise ValueError(f"Output already exists: {destination}; use --resume to verify existing files")
    selected = selected_members(archive.infolist(), sequence)
    print(f"Sequence {sequence}: {len(selected)} files", flush=True)
    provenance = {"source": URL, "sequence": sequence, "files": []}
    for info, relative in selected:
        target = destination.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(destination):
            raise ValueError("Unsafe archive path")
        if info.file_size > 250_000_000:
            raise ValueError("Unexpectedly large file")
        if target.exists():
            if not resume or not verified_existing(target, info):
                raise ValueError(f"Existing file differs from archive: {target}; inspect before retrying")
            content = target.read_bytes()
        else:
            content = archive.read(info)  # zipfile validates selected member CRC.
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(target)
        provenance["files"].append({"path": relative.as_posix(), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    (destination / "source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Sequence {sequence}: complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sequence", default="11")
    group.add_argument("--all", action="store_true", help="All 20 annotated sequences, no unlabeled clips/images")
    parser.add_argument("--output", type=Path, default=Path("data/raw/sample"))
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed files")
    args = parser.parse_args()
    if not args.sequence.isdecimal():
        parser.error("sequence must be a numeric dataset sequence ID")
    with RemoteZip(URL, fetcher=BufferedFetcher, timeout=60) as archive:
        BufferedFetcher.boundaries = sorted(info.header_offset for info in archive.infolist())
        sequences = sorted({p.filename[len(PREFIX):].split('/')[0] for p in archive.infolist()
                            if p.filename.startswith(PREFIX) and p.filename.endswith('.mp4')}, key=int)
        if args.all and len(sequences) != 20:
            parser.error(f"Expected 20 sequences, found {len(sequences)}; inspect archive version")
        for sequence in sequences if args.all else [args.sequence]:
            download_sequence(archive, sequence, args.output, args.resume)
        if args.all:
            # Keep source participant metadata locally; only anonymous ID mapping is committed.
            metadata = args.output / "metadata"
            metadata.mkdir(parents=True, exist_ok=True)
            name = "participant_related_data_Train.csv"
            target = metadata / name
            info = archive.getinfo(name)
            if target.exists() and not verified_existing(target, info):
                raise ValueError(f"Existing metadata differs from source: {target}")
            if not target.exists():
                target.write_bytes(archive.read(info))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
