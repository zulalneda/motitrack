"""Download one annotated sequence from the official archive using HTTP ranges.

Usage: python scripts/download_sample.py --sequence 11 --output data/raw/sample
Requires: pip install -e '.[download]'
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from remotezip import RemoteFetcher, RemoteZip

URL = "https://zenodo.org/records/7293726/files/VISEM-Tracking.zip?download=1"


class BufferedFetcher(RemoteFetcher):
    """Read adjacent tiny labels in 2 MB blocks instead of one HTTP call per label."""

    def fetch(self, data_range, stream=False):
        start, end = data_range
        if stream and start >= 0 and end is not None:
            return super().fetch((start, max(end, start + 2*1024*1024 - 1)), stream=False)
        return super().fetch(data_range, stream=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="11")
    parser.add_argument("--output", type=Path, default=Path("data/raw/sample"))
    args = parser.parse_args()
    if not args.sequence.isdecimal():
        parser.error("sequence must be a numeric dataset sequence ID")
    prefix = f"VISEM_Tracking_Train_v4/Train/{args.sequence}/"
    destination = args.output.resolve() / args.sequence
    if destination.exists():
        parser.error(f"Output already exists: {destination}; choose another output directory")
    with RemoteZip(URL, fetcher=BufferedFetcher, timeout=60) as archive:
        selected = []
        for info in archive.infolist():
            if not info.filename.startswith(prefix) or info.is_dir():
                continue
            relative = PurePosixPath(info.filename[len(prefix):])
            if relative.suffix == ".mp4" or (len(relative.parts) == 2 and relative.parts[0] in {"labels", "labels_ftid"} and relative.suffix == ".txt"):
                selected.append((info, relative))
        if not selected:
            parser.error("Sequence not found in the official archive")
        print(f"Downloading {len(selected)} files (video and labels only)", flush=True)
        provenance = {"source": URL, "sequence": args.sequence, "files": []}
        for index, (info, relative) in enumerate(sorted(selected, key=lambda pair: pair[0].header_offset)):
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Unsafe archive path")
            if info.file_size > 250_000_000:
                raise ValueError("Unexpectedly large sample file")
            content = archive.read(info)  # zipfile validates each selected member's CRC.
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            provenance["files"].append({"path": relative.as_posix(), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
            if index % 500 == 0:
                print(f"Downloaded {index+1}/{len(selected)}", flush=True)
        (destination / "source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
