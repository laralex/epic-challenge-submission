from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from dinucleotide_baseline import find_csrna_replicate_paths, run_kmer_baseline
from epic_acquire import ManifestError, resolve_data_root, resolve_write_path


PROJECT_DIR = Path(__file__).resolve().parent
CANONICAL_K = 6
CHALLENGE_ASSEMBLIES = (
    "ASM119413v2",
    "Ofas_2.0",
    "cgigas_uk_roslin_v1",
    "ilPloInte3.2",
    "sSquSuc5.hap2",
)
PREDICTION_PATTERN = re.compile(r"0(?:\.[0-9]{0,5})?|1(?:\.0{0,5})?")
REQUIRED_DATASET_FILES = (
    Path("genome/genome.fa.gz"),
    Path("for_participants/template.train.bed.gz"),
    Path("for_participants/template.test.bed.gz"),
)


class SubmissionError(ValueError):
    pass


@dataclass(frozen=True)
class SubmissionArtifact:
    assembly: str
    path: Path
    line_count: int
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prediction_file(
    path: Path,
    *,
    expected_lines: int,
    assembly: str,
) -> SubmissionArtifact:
    line_count = 0
    try:
        with gzip.open(path, "rt", newline="") as predictions:
            for line_count, raw_line in enumerate(predictions, start=1):
                value = raw_line[:-1] if raw_line.endswith("\n") else raw_line
                if PREDICTION_PATTERN.fullmatch(value) is None:
                    raise SubmissionError(
                        f"{assembly}: invalid prediction at line {line_count}: {value!r}"
                    )
    except (gzip.BadGzipFile, UnicodeDecodeError, OSError) as error:
        raise SubmissionError(f"{assembly}: cannot read {path}: {error}") from error
    if line_count != expected_lines:
        raise SubmissionError(
            f"{assembly}: expected {expected_lines} lines, found {line_count}"
        )
    return SubmissionArtifact(
        assembly=assembly,
        path=path,
        line_count=line_count,
        sha256=_sha256(path),
    )


def _load_test_lengths(metrics_path: Path, assemblies: Sequence[str]) -> dict[str, int]:
    try:
        payload = json.loads(metrics_path.read_text())
        raw_assemblies = payload["assemblies"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise SubmissionError(f"cannot read genome metrics: {error}") from error

    lengths = {}
    for assembly in assemblies:
        try:
            length = raw_assemblies[assembly]["template"]["test"]["length"]
        except (KeyError, TypeError) as error:
            raise SubmissionError(f"genome metrics are missing {assembly!r}") from error
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise SubmissionError(f"invalid test-template length for {assembly!r}: {length!r}")
        lengths[assembly] = length
    return lengths


def _dataset_is_complete(dataset: Path) -> bool:
    if not all((dataset / relative).is_file() for relative in REQUIRED_DATASET_FILES):
        return False
    try:
        find_csrna_replicate_paths(dataset / "for_participants")
    except ValueError:
        return False
    return True


def _ensure_dataset(data_root: Path, assembly: str) -> Path:
    extracted_root = data_root / "extracted"
    dataset = extracted_root / assembly
    if _dataset_is_complete(dataset):
        return dataset
    if dataset.exists():
        raise SubmissionError(f"incomplete extracted dataset: {dataset}")

    archive_path = data_root / "downloads" / f"{assembly}.tgz"
    if not archive_path.is_file():
        raise SubmissionError(f"missing source archive: {archive_path}")
    extracted_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{assembly}.", dir=extracted_root) as temporary_name:
        temporary_root = Path(temporary_name)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(temporary_root, filter="data")
        temporary_dataset = temporary_root / assembly
        if not _dataset_is_complete(temporary_dataset):
            raise SubmissionError(f"archive does not contain a complete {assembly} dataset")
        temporary_dataset.rename(dataset)
    return dataset


def build_submission_bundle(
    data_root: Path,
    output_dir: Path,
    *,
    assemblies: Sequence[str] = CHALLENGE_ASSEMBLIES,
) -> Path:
    assemblies = tuple(assemblies)
    if not assemblies:
        raise SubmissionError("at least one assembly is required")
    if len(assemblies) != len(set(assemblies)):
        raise SubmissionError("assemblies must be unique")

    lengths = _load_test_lengths(data_root / "downloads" / "genome_metrics.json", assemblies)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for assembly in assemblies:
        dataset = _ensure_dataset(data_root, assembly)
        output_path = output_dir / f"{assembly}.predictions.txt.gz"
        run_kmer_baseline(dataset, output_path, k=CANONICAL_K)
        artifacts.append(
            validate_prediction_file(
                output_path,
                expected_lines=lengths[assembly],
                assembly=assembly,
            )
        )

    manifest = {
        "schema_version": 1,
        "solution": {
            "method": "strand-oriented-kmer-positive-rate",
            "k": CANONICAL_K,
        },
        "artifacts": [
            {
                "assembly": artifact.assembly,
                "file": artifact.path.name,
                "line_count": artifact.line_count,
                "sha256": artifact.sha256,
            }
            for artifact in artifacts
        ],
    }
    manifest_path = output_dir / "submission-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the canonical five-species EPIC submission bundle."
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--assembly",
        action="append",
        choices=CHALLENGE_ASSEMBLIES,
        help="Build one scored assembly; repeatable. The default builds all five.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data_root = resolve_data_root(PROJECT_DIR, args.data_root)
        requested_output = args.output_dir or data_root / "submissions" / "hexanucleotide-k6"
        output_dir = resolve_write_path(
            PROJECT_DIR,
            requested_output,
            label="submission output",
        )
        assemblies = tuple(args.assembly) if args.assembly else CHALLENGE_ASSEMBLIES
        manifest_path = build_submission_bundle(
            data_root,
            output_dir,
            assemblies=assemblies,
        )
    except (ManifestError, SubmissionError, OSError, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
