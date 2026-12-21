"""Download, verify and extract the IMDB Large Movie Review Dataset.

One checksummed source (Stanford, Maas et al. 2011), resumable download, md5
check before extraction, then a strict assertion of the published shape:
25,000 train and 25,000 test reviews, balanced positive/negative.

Usage:  python data/download_data.py [--force] [--keep-archive]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import preprocess as pp  # noqa: E402

CHUNK = 1 << 20
PROGRESS_EVERY = 16 * CHUNK


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream to ``dest.part`` and resume with an HTTP Range request if possible."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0

    if have:
        print(f"resuming at {have / 1e6:.1f} MB")
    request = urllib.request.Request(
        url, headers={"User-Agent": "ml-zoomcamp-capstone3/1.0", "Accept": "*/*"}
    )
    if have:
        request.add_header("Range", f"bytes={have}-")

    with urllib.request.urlopen(request) as response:
        resuming = response.status == 206 and have > 0
        mode = "ab" if resuming else "wb"
        if not resuming and have:
            print("server ignored the Range request - restarting the download")
            have = 0
        total = int(response.headers.get("Content-Length", 0)) + have
        seen = have
        next_report = have + PROGRESS_EVERY
        with part.open(mode) as fh:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                fh.write(chunk)
                seen += len(chunk)
                if seen >= next_report:
                    print(f"  {seen / 1e6:.1f} / {total / 1e6:.1f} MB")
                    next_report += PROGRESS_EVERY

    part.replace(dest)
    print(f"downloaded {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def extract(archive: Path, target: Path) -> None:
    print(f"extracting {archive.name} -> {target}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target, filter="data")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="redownload even if verified")
    parser.add_argument(
        "--keep-archive", action="store_true", help="keep the 84 MB tarball after extraction"
    )
    args = parser.parse_args()

    pp.RAW.mkdir(parents=True, exist_ok=True)

    if args.force:
        for path in (pp.ARCHIVE, pp.ARCHIVE.with_suffix(pp.ARCHIVE.suffix + ".part")):
            path.unlink(missing_ok=True)

    if pp.ARCHIVE.exists():
        print(f"found archive, checking md5: {pp.ARCHIVE}")
        digest = md5(pp.ARCHIVE)
        if digest != pp.ARCHIVE_MD5:
            print(f"checksum mismatch ({digest}) - downloading again")
            pp.ARCHIVE.unlink()
            download(pp.ARCHIVE_URL, pp.ARCHIVE)
    else:
        download(pp.ARCHIVE_URL, pp.ARCHIVE)

    digest = md5(pp.ARCHIVE)
    if digest != pp.ARCHIVE_MD5:
        raise SystemExit(f"md5 mismatch: expected {pp.ARCHIVE_MD5}, got {digest}")
    print("md5 OK")

    if not pp.DATASET.is_dir():
        extract(pp.ARCHIVE, pp.RAW)
    else:
        print(f"extracted data already present at {pp.DATASET}")

    df = pp.build_manifest(force=True)
    summary = pp.validate_manifest(df)
    print(json.dumps(summary, indent=2))

    train_files = [
        path
        for folder in ("neg", "pos")
        for path in (pp.DATASET / "train" / folder).glob("*.txt")
    ]
    test_files = [
        path
        for folder in ("neg", "pos")
        for path in (pp.DATASET / "test" / folder).glob("*.txt")
    ]
    if len(train_files) != 25_000 or len(test_files) != 25_000:
        raise SystemExit(
            f"expected 25,000 train and 25,000 test files, found "
            f"{len(train_files)} and {len(test_files)}"
        )
    print(f"verified {len(train_files)} train and {len(test_files)} test reviews")
    print(f"manifest -> {pp.MANIFEST}")

    if not args.keep_archive:
        pp.ARCHIVE.unlink()
        print("removed the tarball (use --keep-archive to keep it)")
    print("DATA-OK")


if __name__ == "__main__":
    main()
