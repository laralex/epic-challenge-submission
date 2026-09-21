from __future__ import annotations

import json
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


ZENODO_RECORD = 22285754
ZENODO_CONCEPT_DOI = "10.5281/zenodo.22285753"


class ManifestError(ValueError):
    pass


class DownloadError(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    size: int
    checksum_algorithm: str
    checksum: str


@dataclass(frozen=True)
class SourceManifest:
    zenodo_record: int
    zenodo_concept_doi: str
    scorer_repository: str
    scorer_commit: str
    files: tuple[SourceFile, ...]
    zenodo_metadata_url: str
    scorer_archive_url: str
    scorer_size: int
    scorer_sha256: str


@dataclass(frozen=True)
class Verification:
    status: str
    expected_size: int
    actual_size: int | None
    expected_checksum: str
    actual_checksum: str | None


def _project_local_data_path(project_dir: Path) -> Path | None:
    policy_path = project_dir / "data-policy.json"
    if not policy_path.is_file():
        return None
    try:
        payload = json.loads(policy_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read data policy: {error}") from error
    if payload.get("schema_version") != 1:
        raise ManifestError("data policy schema_version must be 1")
    if payload.get("mode") != "project-local":
        raise ManifestError("data policy mode must be project-local")
    default = payload.get("default")
    if not isinstance(default, str) or not default.strip():
        raise ManifestError("data policy default must be a relative path")
    default_path = Path(default)
    if default_path.is_absolute() or ".." in default_path.parts:
        raise ManifestError("data policy default must be a safe relative path")
    return default_path


def _require_inside_project(project_dir: Path, candidate: Path, label: str) -> Path:
    candidate = candidate.resolve()
    if candidate == project_dir or project_dir not in candidate.parents:
        raise ManifestError(f"{label} must stay inside the project repository")
    return candidate


def resolve_data_root(project_dir: Path, configured: str | Path | None = None) -> Path:
    project_dir = project_dir.resolve()
    local_default = _project_local_data_path(project_dir)
    if configured is None:
        configured = os.environ.get("EPIC_DATA_ROOT")

    if local_default is not None:
        if configured is None:
            candidate = project_dir / local_default
        else:
            if not str(configured).strip():
                raise ManifestError("EPIC_DATA_ROOT must not be empty")
            configured_path = Path(configured).expanduser()
            candidate = (
                configured_path
                if configured_path.is_absolute()
                else project_dir / configured_path
            )
        return _require_inside_project(project_dir, candidate, "EPIC_DATA_ROOT")

    repository_root = project_dir.parent
    if configured is None:
        candidate = repository_root / "data"
    else:
        if not str(configured).strip():
            raise ManifestError("EPIC_DATA_ROOT must not be empty")
        configured_path = Path(configured).expanduser()
        candidate = configured_path if configured_path.is_absolute() else repository_root / configured_path

    candidate = candidate.resolve()
    if candidate == project_dir or project_dir in candidate.parents:
        raise ManifestError("EPIC_DATA_ROOT must be outside the research code tree")
    return candidate


def resolve_write_path(project_dir: Path, path: Path, *, label: str) -> Path:
    project_dir = project_dir.resolve()
    if _project_local_data_path(project_dir) is None:
        return path
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return _require_inside_project(project_dir, candidate, label)


def _source_file(entry: dict[str, Any]) -> SourceFile:
    name = entry.get("key", entry.get("name"))
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ManifestError("Zenodo file name must be a safe basename")

    size = entry.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ManifestError(f"{name} must have a positive size")

    checksum_text = entry.get("checksum")
    if checksum_text is None and entry.get("checksum_algorithm") and entry.get("checksum_value"):
        checksum_text = f"{entry['checksum_algorithm']}:{entry['checksum_value']}"
    if not isinstance(checksum_text, str):
        raise ManifestError(f"{name} must have a checksum")
    checksum_match = re.fullmatch(r"([a-z0-9][a-z0-9_-]*):([0-9a-fA-F]+)", checksum_text)
    if checksum_match is None:
        raise ManifestError(f"{name} must have an algorithm-prefixed checksum")

    links = entry.get("links", {})
    url = entry.get("url", links.get("self") if isinstance(links, dict) else None)
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ManifestError(f"{name} must have an HTTPS URL")

    return SourceFile(
        name=name,
        url=url,
        size=size,
        checksum_algorithm=checksum_match.group(1).lower(),
        checksum=checksum_match.group(2).lower(),
    )


def parse_zenodo_record(payload: dict[str, Any]) -> tuple[SourceFile, ...]:
    if payload.get("id") != ZENODO_RECORD:
        raise ManifestError(f"expected Zenodo record {ZENODO_RECORD}")
    raw_files = payload.get("files")
    if not isinstance(raw_files, list):
        raise ManifestError("Zenodo record must contain a files list")

    files = tuple(sorted((_source_file(entry) for entry in raw_files), key=lambda item: item.name))
    names = [source.name for source in files]
    if len(names) != len(set(names)):
        raise ManifestError("Zenodo record contains a duplicate filename")
    return files


def load_manifest(path: Path) -> SourceManifest:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read source manifest: {error}") from error
    if payload.get("schema_version") != 1:
        raise ManifestError("source manifest schema_version must be 1")

    zenodo = payload.get("zenodo")
    scorer = payload.get("scorer")
    if not isinstance(zenodo, dict) or not isinstance(scorer, dict):
        raise ManifestError("source manifest requires zenodo and scorer objects")
    if zenodo.get("record_id") != ZENODO_RECORD:
        raise ManifestError(f"source manifest must pin Zenodo record {ZENODO_RECORD}")
    if zenodo.get("concept_doi") != ZENODO_CONCEPT_DOI:
        raise ManifestError(f"source manifest must pin concept DOI {ZENODO_CONCEPT_DOI}")

    commit = scorer.get("commit")
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ManifestError("scorer commit must be 40 lowercase hexadecimal characters")
    scorer_sha256 = scorer.get("sha256")
    if not isinstance(scorer_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", scorer_sha256) is None:
        raise ManifestError("scorer sha256 must be 64 lowercase hexadecimal characters")
    scorer_size = scorer.get("size")
    if not isinstance(scorer_size, int) or isinstance(scorer_size, bool) or scorer_size <= 0:
        raise ManifestError("scorer size must be a positive integer")

    scorer_repository = scorer.get("repository")
    scorer_archive_url = scorer.get("archive_url")
    metadata_url = zenodo.get("metadata_url")
    for label, url in (
        ("scorer repository", scorer_repository),
        ("scorer archive", scorer_archive_url),
        ("Zenodo metadata", metadata_url),
    ):
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ManifestError(f"{label} must use HTTPS")
    if commit not in scorer_archive_url:
        raise ManifestError("scorer archive URL must contain the pinned commit")

    manifest_files = []
    for item in zenodo.get("files", []):
        if not isinstance(item, dict):
            raise ManifestError("manifest file entries must be objects")
        normalized = {
            "name": item.get("name"),
            "url": item.get("url"),
            "size": item.get("size"),
            "checksum_algorithm": item.get("checksum_algorithm"),
            "checksum_value": item.get("checksum"),
        }
        manifest_files.append(_source_file(normalized))
    names = [source.name for source in manifest_files]
    if len(names) != len(set(names)):
        raise ManifestError("source manifest contains a duplicate filename")

    return SourceManifest(
        zenodo_record=ZENODO_RECORD,
        zenodo_concept_doi=ZENODO_CONCEPT_DOI,
        scorer_repository=scorer_repository,
        scorer_commit=commit,
        files=tuple(sorted(manifest_files, key=lambda item: item.name)),
        zenodo_metadata_url=metadata_url,
        scorer_archive_url=scorer_archive_url,
        scorer_size=scorer_size,
        scorer_sha256=scorer_sha256,
    )


def verify_file(path: Path, source: SourceFile) -> Verification:
    if not path.is_file():
        return Verification(
            status="missing",
            expected_size=source.size,
            actual_size=None,
            expected_checksum=source.checksum,
            actual_checksum=None,
        )

    actual_size = path.stat().st_size
    if actual_size != source.size:
        return Verification(
            status="corrupt",
            expected_size=source.size,
            actual_size=actual_size,
            expected_checksum=source.checksum,
            actual_checksum=None,
        )

    try:
        digest = hashlib.new(source.checksum_algorithm)
    except ValueError as error:
        raise ManifestError(f"unsupported checksum algorithm: {source.checksum_algorithm}") from error
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_checksum = digest.hexdigest().lower()
    return Verification(
        status="verified" if actual_checksum == source.checksum else "corrupt",
        expected_size=source.size,
        actual_size=actual_size,
        expected_checksum=source.checksum,
        actual_checksum=actual_checksum,
    )


def download_file(
    source: SourceFile,
    destination: Path,
    session: requests.Session,
) -> Path:
    if verify_file(destination, source).status == "verified":
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    partial_verification = verify_file(partial, source)
    if partial_verification.status == "verified":
        partial.replace(destination)
        return destination
    if partial.exists() and partial.stat().st_size > source.size:
        partial.write_bytes(b"")

    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        response_context = session.get(
            source.url,
            headers=headers,
            stream=True,
            timeout=(10, 60),
        )
        with response_context as response:
            response.raise_for_status()
            if response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if match is None or int(match.group(1)) != offset or int(match.group(3)) != source.size:
                    raise DownloadError(f"unexpected Content-Range: {content_range!r}")
                mode = "ab"
            elif response.status_code == 200:
                mode = "wb"
            else:
                raise DownloadError(f"unexpected HTTP status {response.status_code}")

            with partial.open(mode) as output_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output_file.write(chunk)
                output_file.flush()
                os.fsync(output_file.fileno())
    except DownloadError:
        raise
    except Exception as error:
        raise DownloadError(f"download failed for {source.name}: {error}") from error

    verification = verify_file(partial, source)
    if verification.status != "verified":
        problem = "size" if verification.actual_size != source.size else "checksum"
        raise DownloadError(f"downloaded {source.name} failed {problem} verification")
    partial.replace(destination)
    return destination
