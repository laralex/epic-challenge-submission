from pathlib import Path

import train


EXPECTED_HEADER = (
    "timestamp\trun_id\tcommit\tmanifest_sha256\tspecies\tsplit\tconfig\tseed\t"
    "auprc\tspearman\truntime_seconds\tpeak_memory_gb\tstatus\thypothesis\t"
    "conclusion\toutput_sha256"
)


def test_train_refuses_missing_dataset(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("EPIC_DATA_ROOT", str(tmp_path / "data"))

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

    assert ledger.read_text().rstrip("\n") == EXPECTED_HEADER


def test_validate_ledger_rejects_legacy_val_bpb_schema(tmp_path):
    ledger = tmp_path / "results.tsv"
    ledger.write_text("commit\tval_bpb\tmemory_gb\tstatus\tdescription\n")

    problems = train.validate_ledger(ledger)

    assert problems == ["results.tsv has an unexpected header"]
