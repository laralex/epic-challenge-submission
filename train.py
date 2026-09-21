from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from dinucleotide_baseline import (
    run_count_weighted_kmer_baseline,
    run_dinucleotide_baseline,
    run_kmer_baseline,
    run_rank_fused_kmer_baseline,
    run_replicate_consensus_kmer_baseline,
    run_replicate_support_kmer_baseline,
    run_smoothed_kmer_baseline,
)
from epic_acquire import (
    ManifestError,
    load_manifest,
    resolve_data_root,
    resolve_write_path,
    verify_file,
)
from prepare import MANIFEST_PATH, PROJECT_DIR, source_catalog, source_destination


LEDGER_COLUMNS = (
    "timestamp",
    "run_id",
    "commit",
    "manifest_sha256",
    "species",
    "split",
    "config",
    "seed",
    "auprc",
    "spearman",
    "runtime_seconds",
    "peak_memory_gb",
    "status",
    "hypothesis",
    "conclusion",
    "output_sha256",
)
LEDGER_HEADER = "\t".join(LEDGER_COLUMNS)


def validate_ledger(path: Path) -> list[str]:
    if not path.is_file():
        return ["results.tsv is missing"]
    first_line = path.read_text().splitlines()[0] if path.stat().st_size else ""
    if first_line != LEDGER_HEADER:
        return ["results.tsv has an unexpected header"]
    return []


def check_training_readiness(data_root: Path) -> list[str]:
    manifest = load_manifest(MANIFEST_PATH)
    problems = []
    for key, source in source_catalog(manifest).items():
        destination = source_destination(data_root, key, source)
        verification = verify_file(destination, source)
        if verification.status != "verified":
            problems.append(f"{key}: {verification.status} ({destination})")
    return problems


def _run_dinucleotide_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run the EPIC dinucleotide baseline.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_dinucleotide_baseline(args.dataset_dir, args.output)
    print(
        json.dumps(
            {
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run an EPIC strand-oriented k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(2, 7), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_kmer_baseline(args.dataset_dir, args.output, k=args.k)
    print(
        json.dumps(
            {
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_smoothed_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run a hierarchically smoothed EPIC k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(3, 7), required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_smoothed_kmer_baseline(
        args.dataset_dir,
        args.output,
        k=args.k,
        alpha=args.alpha,
    )
    print(
        json.dumps(
            {
                "alpha": args.alpha,
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_count_weighted_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run a read-count-weighted EPIC k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(2, 7), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_count_weighted_kmer_baseline(
        args.dataset_dir,
        args.output,
        k=args.k,
    )
    print(
        json.dumps(
            {
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_rank_fused_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run an equal-rank-fused EPIC k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(2, 7), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_rank_fused_kmer_baseline(
        args.dataset_dir,
        args.output,
        k=args.k,
    )
    print(
        json.dumps(
            {
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_replicate_support_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run a replicate-support EPIC k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(2, 7), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_replicate_support_kmer_baseline(
        args.dataset_dir,
        args.output,
        k=args.k,
    )
    print(
        json.dumps(
            {
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _run_replicate_consensus_kmer_command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run a replicate-consensus EPIC k-mer baseline.")
    parser.add_argument("--k", type=int, choices=range(2, 7), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = resolve_write_path(PROJECT_DIR, args.output, label="prediction output")
    result = run_replicate_consensus_kmer_baseline(
        args.dataset_dir,
        args.output,
        k=args.k,
    )
    print(
        json.dumps(
            {
                "k": args.k,
                "line_count": result.line_count,
                "output": str(args.output),
                "rates": result.rates.tolist(),
            }
        )
    )
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv:
        if argv[0] == "dinucleotide-baseline":
            return _run_dinucleotide_command(argv[1:])
        if argv[0] == "kmer-baseline":
            return _run_kmer_command(argv[1:])
        if argv[0] == "smoothed-kmer-baseline":
            return _run_smoothed_kmer_command(argv[1:])
        if argv[0] == "count-weighted-kmer-baseline":
            return _run_count_weighted_kmer_command(argv[1:])
        if argv[0] == "rank-fused-kmer-baseline":
            return _run_rank_fused_kmer_command(argv[1:])
        if argv[0] == "replicate-support-kmer-baseline":
            return _run_replicate_support_kmer_command(argv[1:])
        if argv[0] == "replicate-consensus-kmer-baseline":
            return _run_replicate_consensus_kmer_command(argv[1:])
        print(f"unknown experiment: {argv[0]}", file=sys.stderr)
        return 2

    data_root = resolve_data_root(PROJECT_DIR)
    problems = check_training_readiness(data_root)
    problems.extend(validate_ledger(PROJECT_DIR / "results.tsv"))
    if problems:
        print("EPIC training setup is not ready:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        print("Run `uv run prepare.py download --all --yes`, then `uv run prepare.py verify`.", file=sys.stderr)
        return 1

    print("EPIC inputs are verified. The first modelling baseline is the next milestone.", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _main(argv)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
