import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import pytest

import submission
from submission import (
    CANONICAL_K,
    CHALLENGE_ASSEMBLIES,
    SubmissionError,
    build_submission_bundle,
    validate_prediction_file,
)


def write_dataset(root: Path, assembly: str, *, tissue: str | None = None) -> Path:
    dataset = root / assembly
    participants = dataset / "for_participants"
    genome = dataset / "genome"
    participants.mkdir(parents=True)
    genome.mkdir()

    with gzip.open(genome / "genome.fa.gz", "wb") as output:
        output.write(b">chr1\nAACGTTAACGTT\n")
    with gzip.open(participants / "template.train.bed.gz", "wt") as output:
        output.write("chr1\t5\t10\t.\t0\t+\n")
        output.write("chr1\t1\t6\t.\t0\t-\n")
    with gzip.open(participants / "template.test.bed.gz", "wt") as output:
        output.write("chr1\t5\t7\t.\t0\t+\n")
        output.write("chr1\t1\t3\t.\t0\t-\n")
    prefix = f"csRNA-{tissue}" if tissue is not None else "csRNA"
    with gzip.open(participants / f"{prefix}-r1-train.bed.gz", "wt") as output:
        output.write("chr1\t6\t7\t.\t1\t+\n")
    with gzip.open(participants / f"{prefix}-r2-train.bed.gz", "wt") as output:
        output.write("chr1\t2\t3\t.\t1\t-\n")
    return dataset


def write_metrics(data_root: Path, assemblies: tuple[str, ...]) -> None:
    downloads = data_root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    (downloads / "genome_metrics.json").write_text(
        json.dumps(
            {
                "assemblies": {
                    assembly: {"template": {"test": {"length": 4}}}
                    for assembly in assemblies
                }
            }
        )
    )


def test_validate_prediction_file_accepts_official_numeric_format(tmp_path):
    prediction = tmp_path / "predictions.txt.gz"
    with gzip.GzipFile(filename="", mode="wb", fileobj=prediction.open("wb"), mtime=0) as output:
        output.write(b"0\n0.12345\n1.00000\n")

    artifact = validate_prediction_file(prediction, expected_lines=3, assembly="toy")

    assert artifact.assembly == "toy"
    assert artifact.line_count == 3
    assert artifact.sha256 == hashlib.sha256(prediction.read_bytes()).hexdigest()


@pytest.mark.parametrize("value", ["-0.1", "1.1", "0.123456", "nan", "0.1 extra", ""])
def test_validate_prediction_file_rejects_invalid_values(tmp_path, value):
    prediction = tmp_path / "predictions.txt.gz"
    with gzip.open(prediction, "wt") as output:
        output.write(value + "\n")

    with pytest.raises(SubmissionError, match="invalid prediction"):
        validate_prediction_file(prediction, expected_lines=1, assembly="toy")


def test_validate_prediction_file_rejects_wrong_line_count(tmp_path):
    prediction = tmp_path / "predictions.txt.gz"
    with gzip.open(prediction, "wt") as output:
        output.write("0.1\n")

    with pytest.raises(SubmissionError, match="expected 2 lines, found 1"):
        validate_prediction_file(prediction, expected_lines=2, assembly="toy")


def test_build_submission_bundle_generates_all_canonical_species(tmp_path):
    data_root = tmp_path / "data"
    for assembly in CHALLENGE_ASSEMBLIES:
        write_dataset(data_root / "extracted", assembly, tissue="Kidney")
    write_metrics(data_root, CHALLENGE_ASSEMBLIES)

    manifest_path = build_submission_bundle(data_root, data_root / "submissions")

    manifest = json.loads(manifest_path.read_text())
    assert manifest["solution"] == {
        "method": "strand-oriented-kmer-positive-rate",
        "k": CANONICAL_K,
    }
    assert [item["assembly"] for item in manifest["artifacts"]] == list(CHALLENGE_ASSEMBLIES)
    assert [item["file"] for item in manifest["artifacts"]] == [
        f"{assembly}.predictions.txt.gz" for assembly in CHALLENGE_ASSEMBLIES
    ]
    assert all(item["line_count"] == 4 for item in manifest["artifacts"])
    for item in manifest["artifacts"]:
        path = manifest_path.parent / item["file"]
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_submission_bundle_extracts_missing_dataset(tmp_path):
    data_root = tmp_path / "data"
    source = write_dataset(tmp_path / "source", "toy", tissue="Kidney")
    downloads = data_root / "downloads"
    downloads.mkdir(parents=True)
    with tarfile.open(downloads / "toy.tgz", "w:gz") as archive:
        archive.add(source, arcname="toy")
    write_metrics(data_root, ("toy",))

    manifest_path = build_submission_bundle(
        data_root,
        data_root / "submissions",
        assemblies=("toy",),
    )

    assert (data_root / "extracted" / "toy" / "genome" / "genome.fa.gz").is_file()
    assert json.loads(manifest_path.read_text())["artifacts"][0]["line_count"] == 4


def test_submission_reproduction_policy_rejects_output_outside_repository(
    monkeypatch,
    tmp_path,
    capsys,
):
    project = tmp_path / "reproduction"
    project.mkdir()
    (project / "data-policy.json").write_text(
        json.dumps({"schema_version": 1, "mode": "project-local", "default": "data"})
    )
    monkeypatch.setattr(submission, "PROJECT_DIR", project)
    outside = tmp_path / "outside"

    code = submission.main(
        [
            "--data-root",
            str(project / "data"),
            "--output-dir",
            str(outside),
            "--assembly",
            "ilPloInte3.2",
        ]
    )

    assert code == 1
    assert "inside the project repository" in capsys.readouterr().err
    assert not outside.exists()
