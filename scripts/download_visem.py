"""Download VISEM CSVs and the videos of participants NOT used for detector training.

Uses HTTP Range requests on the 35 GB archive, so only the requested members are fetched.
Existing files with the right size are skipped (resumable at file granularity).
VISEM is for research/education use only; raw videos never go into Git.
"""
import argparse
import re
from pathlib import Path

from remotezip import RemoteZip

try:  # datasets.simula.no needs the OS trust store (certifi lacks its intermediate CA)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

URL = "https://datasets.simula.no/downloads/visem.zip"
PREFIX = "visem-dataset/"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("data/raw/visem"))
    ap.add_argument("--participants", type=Path, default=Path("data/splits/visem-v1/participants.csv"))
    ap.add_argument("--all", action="store_true", help="also download the 20 detector-training participants")
    args = ap.parse_args()
    labeled = {l.split(",")[1] for l in args.participants.read_text().splitlines()[1:] if l}
    (args.output / "videos").mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename.removeprefix(PREFIX)
            if name.startswith("videos/"):
                vid = re.match(r"(\d+)_", Path(name).name).group(1)
                if vid in labeled and not args.all:
                    continue
            elif not name.endswith((".csv", ".txt")):
                continue
            dest = args.output / name
            if dest.exists() and dest.stat().st_size == info.file_size:
                continue
            print("fetching", name, round(info.file_size / 1e6), "MB", flush=True)
            part = dest.with_suffix(dest.suffix + ".part")
            with z.open(info) as src, part.open("wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            part.replace(dest)
    print("done")


if __name__ == "__main__":
    main()
