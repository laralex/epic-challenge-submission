from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import requests

from epic_acquire import (
    DownloadError,
    ManifestError,
    SourceFile,
    SourceManifest,
    download_file,
    load_manifest,
    parse_zenodo_record,
    resolve_data_root,
    verify_file,
)


PROJECT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_DIR / "sources.json"


def scorer_source(manifest: SourceManifest) -> SourceFile:
    return SourceFile(
        name=f"EPIC_scoring-{manifest.scorer_commit}.tar.gz",
        url=manifest.scorer_archive_url,
        size=manifest.scorer_size,
        checksum_algorithm="sha256",
        checksum=manifest.scorer_sha256,
    )


def source_catalog(manifest: SourceManifest) -> dict[str, SourceFile]:
    catalog = {source.name: source for source in manifest.files}
    catalog["EPIC_scoring"] = scorer_source(manifest)
    return catalog


def source_destination(data_root: Path, key: str, source: SourceFile) -> Path:
    directory = "tools" if key == "EPIC_scoring" else "downloads"
    return data_root / directory / source.name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and verify EPIC research inputs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    metadata = subparsers.add_parser("metadata", help="Inspect pinned source metadata.")
    metadata.add_argument("--check", action="store_true", help="Compare source metadata with the pin.")
    metadata.add_argument("--metadata-file", type=Path, help="Read Zenodo metadata from a local JSON file.")
    metadata.set_defaults(handler=command_metadata)

    download = subparsers.add_parser("download", help="Preview or download explicit source artifacts.")
    download.add_argument("--source", action="append", default=[], help="Source filename or EPIC_scoring; repeatable.")
    download.add_argument("--all", action="store_true", help="Select all pinned sources.")
    download.add_argument("--yes", action="store_true", help="Confirm transfer after reviewing the preview.")
    download.set_defaults(handler=command_download)

    verify = subparsers.add_parser("verify", help="Verify local source artifacts without network access.")
    verify.set_defaults(handler=command_verify)
    return parser


def _metadata_payload(args: argparse.Namespace, manifest: SourceManifest) -> dict:
    if args.metadata_file is not None:
        return json.loads(args.metadata_file.read_text())
    response = requests.get(manifest.zenodo_metadata_url, timeout=(10, 30))
    response.raise_for_status()
    return response.json()


def command_metadata(args: argparse.Namespace) -> int:
    manifest = load_manifest(MANIFEST_PATH)
    if not args.check:
        total_size = sum(source.size for source in manifest.files)
        print(f"Zenodo record: {manifest.zenodo_record}")
        print(f"Dataset files: {len(manifest.files)} ({total_size:,} bytes)")
        print(f"Scorer commit: {manifest.scorer_commit}")
        return 0

    live_files = parse_zenodo_record(_metadata_payload(args, manifest))
    if live_files != manifest.files:
        print("Zenodo metadata differs from pinned manifest", file=sys.stderr)
        return 1
    print(f"Zenodo record {manifest.zenodo_record} matches pinned manifest")
    return 0


def command_download(args: argparse.Namespace) -> int:
    manifest = load_manifest(MANIFEST_PATH)
    catalog = source_catalog(manifest)
    if args.all and args.source:
        print("choose --source or --all, not both", file=sys.stderr)
        return 2
    if args.all:
        selected_keys = list(catalog)
    elif args.source:
        selected_keys = list(dict.fromkeys(args.source))
    else:
        print("choose --source or --all", file=sys.stderr)
        return 2

    unknown = [key for key in selected_keys if key not in catalog]
    if unknown:
        print(f"unknown source: {', '.join(unknown)}", file=sys.stderr)
        return 2

    selected = [(key, catalog[key]) for key in selected_keys]
    total_size = sum(source.size for _, source in selected)
    for key, source in selected:
        print(f"{key}: {source.size:,} bytes")
    print(f"Total: {total_size:,} bytes")
    if not args.yes:
        print("Preview only; re-run the same command with --yes to download.")
        return 0

    data_root = resolve_data_root(PROJECT_DIR)
    session = requests.Session()
    for key, source in selected:
        destination = source_destination(data_root, key, source)
        print(f"Downloading {key} -> {destination}")
        download_file(source, destination, session)
    return 0


def command_verify(args: argparse.Namespace) -> int:
    del args
    manifest = load_manifest(MANIFEST_PATH)
    data_root = resolve_data_root(PROJECT_DIR)
    incomplete = False
    for key, source in source_catalog(manifest).items():
        destination = source_destination(data_root, key, source)
        result = verify_file(destination, source)
        print(f"{result.status}\t{key}\t{destination}")
        incomplete |= result.status != "verified"
    return 1 if incomplete else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return args.handler(args)
    except (DownloadError, ManifestError, OSError, json.JSONDecodeError, requests.RequestException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
