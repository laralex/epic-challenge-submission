import json
from pathlib import Path

import pytest

from epic_acquire import (
    ManifestError,
    load_manifest,
    parse_zenodo_record,
    resolve_data_root,
)


def test_default_data_root_is_repository_sibling(monkeypatch, tmp_path):
    project = tmp_path / "dna-hackaton" / "research"
    project.mkdir(parents=True)
    monkeypatch.delenv("EPIC_DATA_ROOT", raising=False)

    assert resolve_data_root(project) == tmp_path / "dna-hackaton" / "data"


def test_reproduction_policy_defaults_data_root_inside_repository(monkeypatch, tmp_path):
    project = tmp_path / "reproduction"
    project.mkdir()
    (project / "data-policy.json").write_text(
        json.dumps({"schema_version": 1, "mode": "project-local", "default": "data"})
    )
    monkeypatch.delenv("EPIC_DATA_ROOT", raising=False)

    assert resolve_data_root(project) == project / "data"


def test_reproduction_policy_rejects_external_data_root(monkeypatch, tmp_path):
    project = tmp_path / "reproduction"
    project.mkdir()
    (project / "data-policy.json").write_text(
        json.dumps({"schema_version": 1, "mode": "project-local", "default": "data"})
    )
    monkeypatch.setenv("EPIC_DATA_ROOT", str(tmp_path / "global-data"))

    with pytest.raises(ManifestError, match="inside the project repository"):
        resolve_data_root(project)


def test_relative_data_root_resolves_from_repository(monkeypatch, tmp_path):
    project = tmp_path / "dna-hackaton" / "research"
    project.mkdir(parents=True)
    monkeypatch.setenv("EPIC_DATA_ROOT", "artifacts/epic")

    assert resolve_data_root(project) == tmp_path / "dna-hackaton" / "artifacts" / "epic"


@pytest.mark.parametrize("value", ["", "   "])
def test_rejects_empty_data_root(monkeypatch, tmp_path, value):
    project = tmp_path / "dna-hackaton" / "research"
    project.mkdir(parents=True)
    monkeypatch.setenv("EPIC_DATA_ROOT", value)

    with pytest.raises(ManifestError, match="must not be empty"):
        resolve_data_root(project)


def test_rejects_data_root_inside_research(monkeypatch, tmp_path):
    project = tmp_path / "dna-hackaton" / "research"
    project.mkdir(parents=True)
    monkeypatch.setenv("EPIC_DATA_ROOT", str(project / "data"))

    with pytest.raises(ManifestError, match="outside the research code tree"):
        resolve_data_root(project)


def test_parse_zenodo_requires_fixed_record_and_checksums():
    payload = {
        "id": 22285754,
        "files": [
            {
                "key": "epic.tar.gz",
                "size": 3,
                "checksum": "md5:abc",
                "links": {"self": "https://example.test/file"},
            }
        ],
    }

    files = parse_zenodo_record(payload)

    assert files[0].name == "epic.tar.gz"
    assert files[0].checksum_algorithm == "md5"


def test_parse_zenodo_rejects_wrong_record():
    with pytest.raises(ManifestError, match="22285754"):
        parse_zenodo_record({"id": 1, "files": []})


@pytest.mark.parametrize(
    ("file_entry", "message"),
    [
        ({"key": "../escape", "size": 3, "checksum": "md5:abc", "links": {"self": "https://example.test/file"}}, "safe basename"),
        ({"key": "epic.tar.gz", "size": 0, "checksum": "md5:abc", "links": {"self": "https://example.test/file"}}, "positive size"),
        ({"key": "epic.tar.gz", "size": 3, "checksum": "", "links": {"self": "https://example.test/file"}}, "checksum"),
        ({"key": "epic.tar.gz", "size": 3, "checksum": "md5:abc", "links": {"self": "http://example.test/file"}}, "HTTPS"),
    ],
)
def test_parse_zenodo_rejects_invalid_file_metadata(file_entry, message):
    with pytest.raises(ManifestError, match=message):
        parse_zenodo_record({"id": 22285754, "files": [file_entry]})


def test_parse_zenodo_rejects_duplicate_filenames():
    entry = {
        "key": "epic.tar.gz",
        "size": 3,
        "checksum": "md5:abc",
        "links": {"self": "https://example.test/file"},
    }
    with pytest.raises(ManifestError, match="duplicate"):
        parse_zenodo_record({"id": 22285754, "files": [entry, entry]})


def test_load_manifest_requires_immutable_scorer_commit(tmp_path):
    manifest = {
        "schema_version": 1,
        "zenodo": {
            "concept_doi": "10.5281/zenodo.22285753",
            "record_id": 22285754,
            "metadata_url": "https://zenodo.org/api/records/22285754",
            "files": [],
        },
        "scorer": {
            "repository": "https://github.com/autosome-ru/EPIC_scoring",
            "commit": "main",
            "archive_url": "https://github.com/autosome-ru/EPIC_scoring/archive/main.tar.gz",
            "sha256": "0" * 64,
        },
    }
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(manifest))

    with pytest.raises(ManifestError, match="40 lowercase hexadecimal"):
        load_manifest(path)
