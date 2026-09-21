import gzip
import json
from pathlib import Path

import train


EXPECTED_HEADER = (
    "timestamp\trun_id\tcommit\tmanifest_sha256\tspecies\tsplit\tconfig\tseed\t"
    "auprc\tspearman\truntime_seconds\tpeak_memory_gb\tstatus\thypothesis\t"
    "conclusion\toutput_sha256"
)


def test_train_refuses_missing_dataset(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    if not (train.PROJECT_DIR / "data-policy.json").is_file():
        data_root = train.PROJECT_DIR.parent / "data" / "pytest" / tmp_path.name
    monkeypatch.setenv("EPIC_DATA_ROOT", str(data_root))

    assert train.main([]) == 1
    assert "uv run prepare.py download" in capsys.readouterr().err


def test_readiness_reports_every_missing_source(monkeypatch, tmp_path):
    monkeypatch.setenv("EPIC_DATA_ROOT", str(tmp_path / "data"))

    problems = train.check_training_readiness(tmp_path / "data")

    assert len(problems) == 8
    assert any("genome_metrics.json" in problem for problem in problems)
    assert any("EPIC_scoring" in problem for problem in problems)


def test_results_ledger_has_exact_epic_header():
    ledger = Path(train.__file__).parent / "results.tsv"
    lines = ledger.read_text().splitlines()

    assert lines[0] == EXPECTED_HEADER
    assert all(len(line.split("\t")) == 16 for line in lines[1:])


def test_validate_ledger_rejects_legacy_schema(tmp_path):
    ledger = tmp_path / "results.tsv"
    ledger.write_text("commit\tlegacy_metric\tmemory_gb\tstatus\tdescription\n")

    problems = train.validate_ledger(ledger)

    assert problems == ["results.tsv has an unexpected header"]


def test_train_runs_dinucleotide_baseline_command(tmp_path, capsys):
    dataset = tmp_path / "jaNemVect1.1"
    participants = dataset / "for_participants"
    genome = dataset / "genome"
    participants.mkdir(parents=True)
    genome.mkdir()

    with gzip.open(genome / "genome.fa.gz", "wb") as output:
        output.write(b">chr1\nAACG\n")
    with gzip.open(participants / "template.train.bed.gz", "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")
        output.write("chr1\t0\t3\t.\t0\t-\n")
    with gzip.open(participants / "template.test.bed.gz", "wt") as output:
        output.write("chr1\t1\t3\t.\t0\t+\n")
    with gzip.open(participants / "csRNA-r1-train.bed.gz", "wt") as output:
        output.write("chr1\t2\t3\t.\t1\t+\n")
    with gzip.open(participants / "csRNA-r2-train.bed.gz", "wt") as output:
        output.write("chr1\t3\t4\t.\t1\t+\n")

    predictions = tmp_path / "predictions.txt.gz"
    code = train.main(
        [
            "dinucleotide-baseline",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(predictions),
        ]
    )

    assert code == 0
    assert predictions.is_file()
    assert '"line_count": 2' in capsys.readouterr().out

    trinucleotide = tmp_path / "trinucleotide.txt.gz"
    code = train.main(
        [
            "kmer-baseline",
            "--k",
            "3",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(trinucleotide),
        ]
    )

    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["rates"]) == 64

    replicate_consensus = tmp_path / "replicate-consensus.txt.gz"
    code = train.main(
        [
            "replicate-consensus-kmer-baseline",
            "--k",
            "3",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(replicate_consensus),
        ]
    )

    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["rates"]) == 64

    replicate_support = tmp_path / "replicate-support.txt.gz"
    code = train.main(
        [
            "replicate-support-kmer-baseline",
            "--k",
            "3",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(replicate_support),
        ]
    )

    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["rates"]) == 64

    rank_fused = tmp_path / "rank-fused.txt.gz"
    code = train.main(
        [
            "rank-fused-kmer-baseline",
            "--k",
            "3",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(rank_fused),
        ]
    )

    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["rates"]) == 64

    smoothed = tmp_path / "smoothed.txt.gz"
    code = train.main(
        [
            "smoothed-kmer-baseline",
            "--k",
            "3",
            "--alpha",
            "2",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(smoothed),
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["alpha"] == 2.0

    count_weighted = tmp_path / "count-weighted.txt.gz"
    code = train.main(
        [
            "count-weighted-kmer-baseline",
            "--k",
            "3",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(count_weighted),
        ]
    )

    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["rates"]) == 64


def test_train_reproduction_policy_rejects_output_outside_repository(
    monkeypatch,
    tmp_path,
    capsys,
):
    project = tmp_path / "reproduction"
    project.mkdir()
    (project / "data-policy.json").write_text(
        json.dumps({"schema_version": 1, "mode": "project-local", "default": "data"})
    )
    monkeypatch.setattr(train, "PROJECT_DIR", project)
    dataset = project / "data" / "extracted" / "jaNemVect1.1"
    participants = dataset / "for_participants"
    genome = dataset / "genome"
    participants.mkdir(parents=True)
    genome.mkdir()
    with gzip.open(genome / "genome.fa.gz", "wb") as output:
        output.write(b">chr1\nAACG\n")
    with gzip.open(participants / "template.train.bed.gz", "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")
        output.write("chr1\t0\t3\t.\t0\t-\n")
    with gzip.open(participants / "template.test.bed.gz", "wt") as output:
        output.write("chr1\t1\t3\t.\t0\t+\n")
    with gzip.open(participants / "csRNA-r1-train.bed.gz", "wt") as output:
        output.write("chr1\t2\t3\t.\t1\t+\n")
    with gzip.open(participants / "csRNA-r2-train.bed.gz", "wt") as output:
        output.write("chr1\t3\t4\t.\t1\t+\n")
    outside = tmp_path / "outside.predictions.txt.gz"

    code = train.main(
        [
            "kmer-baseline",
            "--k",
            "6",
            "--dataset-dir",
            str(dataset),
            "--output",
            str(outside),
        ]
    )

    assert code == 1
    assert "inside the project repository" in capsys.readouterr().err
    assert not outside.exists()
