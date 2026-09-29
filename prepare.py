import csv
import hashlib
import importlib.metadata
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import requests
from common import (BORZOI_HASHES, BORZOI_REVISION, BORZOI_TARGETS_SHA256, DNABERT_HASHES, DNABERT_REVISION, PROJECT_DIR,
                    PUFFIN_REVISION, PUFFIN_SHA256, print_error)

BASE_URL = "https://zenodo.org/api/records/22285754/files"
SOURCES = (
    ("ASM119413v2.tgz", 2_038_452_266, "108050274a2370f095ad508d62f5cde4"),
    ("Ofas_2.0.tgz", 1_328_743_435, "c785a4b14346501d77e22ff645c511e9"),
    ("cgigas_uk_roslin_v1.tgz", 847_246_043, "661e2c4d4e0378eddbb46bdc555110ef"),
    ("ilPloInte3.2.tgz", 463_151_104, "b0317e9e686699089665616d3b87d3fa"),
    ("sSquSuc5.hap2.tgz", 2_428_357_702, "3e4ae5b2f8f45b3a41d78b4c87eed5d2"),
)
ASSEMBLIES = tuple(Path(name).stem for name, _, _ in SOURCES)
REQUIRED_DATASET_FILES = (
    Path("genome/genome.fa.gz"),
    Path("for_participants/template.train.bed.gz"),
    Path("for_participants/template.test.bed.gz"),
)
DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # Stream large archives in 1 MiB pieces.
REQUEST_TIMEOUT = (10, 60)  # Fail stalled connections while allowing slow archive reads.
BORZOI_CAGE_TRACKS_PER_STRAND = 638  # Pin the assay layout expected by inference.

def verify_file(path, source):
    _, size, expected_md5 = source
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.md5()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(DOWNLOAD_CHUNK_BYTES), b""):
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
    with session.get(url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT) as response:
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
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                if chunk:
                    output_file.write(chunk)
            output_file.flush()
            os.fsync(output_file.fileno())
    if not verify_file(partial, source):
        raise RuntimeError(f"downloaded {name} failed size or checksum verification")
    partial.replace(destination)

def download_model(url, destination, checksum, session):
    if destination.is_file():
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == checksum:
                return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    print(f"Downloading {destination.name}...", flush=True)
    with session.get(url, stream=True, timeout=REQUEST_TIMEOUT) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                stream.write(chunk)
                digest.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
    if digest.hexdigest() != checksum:
        raise ValueError(f"model checksum mismatch: {destination.name}")
    partial.replace(destination)
    print(f"verified: {destination}")

def verify_borzoi_targets():
    path = importlib.metadata.distribution("borzoi-pytorch").locate_file("borzoi_pytorch/precomputed/targets.txt")
    if not path.is_file():
        raise ValueError(f"missing Borzoi targets: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BORZOI_TARGETS_SHA256:
            raise ValueError(f"Borzoi targets checksum mismatch: {path}")
    with path.open() as stream:
        tracks = [row for row in csv.DictReader(stream, delimiter="\t") if row["description"].startswith("CAGE:")]
    expected_tracks = (BORZOI_CAGE_TRACKS_PER_STRAND,) * 2
    if tuple(sum(row["identifier"].endswith(strand) for row in tracks) for strand in ("+", "-")) != expected_tracks:
        raise ValueError("expected 638 paired Borzoi CAGE tracks")

def prepare_models(data_root, session):
    pretrained = data_root / "pretrained"
    url = f"https://raw.githubusercontent.com/jzhoulab/puffin/{PUFFIN_REVISION}/resources/puffin.pth"
    download_model(url, pretrained / "puffin.pth", PUFFIN_SHA256, session)
    base = f"https://huggingface.co/zhihan1996/DNABERT-2-117M/resolve/{DNABERT_REVISION}"
    for name, checksum in DNABERT_HASHES.items():
        download_model(f"{base}/{name}", pretrained / "dnabert2-7bce263" / name, checksum, session)
    base = f"https://huggingface.co/johahi/borzoi-replicate-0/resolve/{BORZOI_REVISION}"
    for name, checksum in BORZOI_HASHES.items():
        download_model(f"{base}/{name}", pretrained / "borzoi" / name, checksum, session)
    verify_borzoi_targets()

def find_replicate_paths(participants):
    pattern = re.compile(r"^csRNA(?:-.+)?-r([12])-train\.bed\.gz$")
    matches = {1: [], 2: []}
    for path in participants.glob("csRNA*-train.bed.gz"):
        match = pattern.fullmatch(path.name)
        if match is not None:
            matches[int(match.group(1))].append(path)
    for replicate, paths in matches.items():
        if len(paths) != 1:
            raise ValueError(f"expected one csRNA r{replicate} training BED in {participants}, found {len(paths)}")
    return matches[1][0], matches[2][0]

def check_dataset(dataset):
    if not all((dataset / relative).is_file() for relative in REQUIRED_DATASET_FILES):
        return False
    try:
        find_replicate_paths(dataset / "for_participants")
    except ValueError:
        return False
    return True

def get_dataset(data_root, assembly):
    extracted_root = data_root / "extracted"
    dataset = extracted_root / assembly
    if check_dataset(dataset):
        return dataset
    if dataset.exists():
        raise ValueError(f"incomplete extracted dataset: {dataset}")
    archive_path = data_root / "downloads" / f"{assembly}.tgz"
    if not archive_path.is_file():
        raise ValueError(f"missing source archive: {archive_path}")
    extracted_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {assembly}...", flush=True)
    with tempfile.TemporaryDirectory(prefix=f".{assembly}.", dir=extracted_root) as temporary_name:
        temporary_root = Path(temporary_name)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(temporary_root, filter="data")
        temporary_dataset = temporary_root / assembly
        if not check_dataset(temporary_dataset):
            raise ValueError(f"archive does not contain a complete {assembly} dataset")
        temporary_dataset.rename(dataset)
    print(f"Extracted {assembly}", flush=True)
    return dataset

def prepare_data(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print_error("usage: prepare.py")
        return 2
    data_root = PROJECT_DIR / "data"
    downloads = data_root / "downloads"
    try:
        with requests.Session() as session:
            for source in SOURCES:
                name, size, _ = source
                assembly = Path(name).stem
                dataset = data_root / "extracted" / assembly
                if check_dataset(dataset):
                    print(f"verified: {dataset}")
                    continue
                if dataset.exists():
                    raise ValueError(f"incomplete extracted dataset: {dataset}")
                destination = downloads / name
                print(f"{name}: {size:,} bytes")
                download_file(source, destination, session)
                print(f"verified: {destination}")
                get_dataset(data_root, assembly)
            prepare_models(data_root, session)
    except (OSError, requests.RequestException, RuntimeError, tarfile.TarError, ValueError) as error:
        print_error(error)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(prepare_data())
