import json
from pathlib import Path

import pytest

import prepare


def zenodo_payload_from_manifest():
    manifest = json.loads((Path(prepare.__file__).parent / "sources.json").read_text())
    return {
        "id": manifest["zenodo"]["record_id"],
        "files": [
            {
                "key": item["name"],
                "size": item["size"],
                "checksum": f"{item['checksum_algorithm']}:{item['checksum']}",
                "links": {"self": item["url"]},
            }
            for item in manifest["zenodo"]["files"]
        ],
    }


def test_verify_is_offline_and_reports_missing(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    if not (prepare.PROJECT_DIR / "data-policy.json").is_file():
        data_root = prepare.PROJECT_DIR.parent / "data" / "pytest" / tmp_path.name
    monkeypatch.setenv("EPIC_DATA_ROOT", str(data_root))

    class ForbiddenSession:
        def get(self, *args, **kwargs):
            raise AssertionError("verify must not access the network")

    monkeypatch.setattr(prepare.requests, "Session", ForbiddenSession)

    code = prepare.main(["verify"])

    output = capsys.readouterr().out
    assert code == 1
    assert output.count("missing") == 8
    assert "genome_metrics.json" in output
    assert "EPIC_scoring" in output


def test_metadata_check_accepts_matching_local_fixture(tmp_path, capsys):
    fixture = tmp_path / "record.json"
    fixture.write_text(json.dumps(zenodo_payload_from_manifest()))

    code = prepare.main(["metadata", "--check", "--metadata-file", str(fixture)])

    assert code == 0
    assert "matches pinned manifest" in capsys.readouterr().out


def test_metadata_check_rejects_drifted_fixture(tmp_path, capsys):
    payload = zenodo_payload_from_manifest()
    payload["files"][0]["size"] += 1
    fixture = tmp_path / "record.json"
    fixture.write_text(json.dumps(payload))

    code = prepare.main(["metadata", "--check", "--metadata-file", str(fixture)])

    assert code == 1
    assert "differs from pinned manifest" in capsys.readouterr().err


def test_download_requires_selection_or_all(capsys):
    code = prepare.main(["download"])

    assert code == 2
    assert "choose --source or --all" in capsys.readouterr().err


def test_download_preview_does_not_transfer(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("EPIC_DATA_ROOT", str(tmp_path / "data"))

    def forbidden_download(*args, **kwargs):
        raise AssertionError("preview must not download")

    monkeypatch.setattr(prepare, "download_file", forbidden_download)

    code = prepare.main(["download", "--source", "genome_metrics.json"])

    output = capsys.readouterr().out
    assert code == 0
    assert "7,138 bytes" in output
    assert "--yes" in output


def test_download_rejects_unknown_source(capsys):
    code = prepare.main(["download", "--source", "unknown.tgz"])

    assert code == 2
    assert "unknown source" in capsys.readouterr().err
