import hashlib
import os
import re
import sys
from pathlib import Path

import requests


PROJECT_DIR = Path(__file__).resolve().parent
BASE_URL = "https://zenodo.org/api/records/22285754/files"
SOURCES = (
    ("ASM119413v2.tgz", 2_038_452_266, "108050274a2370f095ad508d62f5cde4"),
    ("Ofas_2.0.tgz", 1_328_743_435, "c785a4b14346501d77e22ff645c511e9"),
    ("cgigas_uk_roslin_v1.tgz", 847_246_043, "661e2c4d4e0378eddbb46bdc555110ef"),
    ("ilPloInte3.2.tgz", 463_151_104, "b0317e9e686699089665616d3b87d3fa"),
    ("sSquSuc5.hap2.tgz", 2_428_357_702, "3e4ae5b2f8f45b3a41d78b4c87eed5d2"),
)


def verify_file(path, source):
    _, size, expected_md5 = source
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.md5()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_md5


def download_file(source, destination, session):
    name, size, _ = source
    if verify_file(destination, source):
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    if partial.exists() and partial.stat().st_size >= size:
        partial.unlink()
    offset = partial.stat().st_size if partial.exists() else 0

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    url = f"{BASE_URL}/{name}/content"
    with session.get(url, headers=headers, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if match is None or int(match.group(1)) != offset or int(match.group(3)) != size:
                raise RuntimeError(f"unexpected Content-Range for {name}: {content_range!r}")
            mode = "ab"
        elif response.status_code == 200:
            mode = "wb"
        else:
            raise RuntimeError(f"unexpected HTTP status for {name}: {response.status_code}")

        with partial.open(mode) as output_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output_file.write(chunk)
            output_file.flush()
            os.fsync(output_file.fileno())

    if not verify_file(partial, source):
        raise RuntimeError(f"downloaded {name} failed size or checksum verification")
    partial.replace(destination)


def prepare_data(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: prepare.py", file=sys.stderr)
        return 2

    downloads = PROJECT_DIR / "data" / "downloads"
    try:
        with requests.Session() as session:
            for source in SOURCES:
                name, size, _ = source
                destination = downloads / name
                print(f"{name}: {size:,} bytes")
                download_file(source, destination, session)
                print(f"verified: {destination}")
    except (OSError, requests.RequestException, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(prepare_data())
