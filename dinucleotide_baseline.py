from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

import numpy as np


@dataclass(frozen=True)
class BaselineResult:
    rates: np.ndarray
    line_count: int


@dataclass(frozen=True)
class KmerStatistics:
    totals: np.ndarray
    positives: np.ndarray

    @property
    def rates(self) -> np.ndarray:
        return np.divide(
            self.positives,
            self.totals,
            out=np.zeros_like(self.totals, dtype=np.float64),
            where=self.totals != 0,
        )


def smooth_kmer_rates(
    statistics: KmerStatistics,
    parent_rates: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if statistics.totals.shape != statistics.positives.shape:
        raise ValueError("totals and positives must have the same shape")
    if statistics.totals.size != parent_rates.size * 4:
        raise ValueError("parent rates must contain the suffix categories")
    prior = parent_rates[np.arange(statistics.totals.size) % parent_rates.size]
    return (statistics.positives + alpha * prior) / (statistics.totals + alpha)


def encode_sequence(sequence: bytes) -> np.ndarray:
    lookup = np.full(256, 255, dtype=np.uint8)
    for code, bases in enumerate((b"Aa", b"Cc", b"Gg", b"Tt")):
        lookup[np.frombuffer(bases, dtype=np.uint8)] = code
    return lookup[np.frombuffer(sequence, dtype=np.uint8)]


def load_fasta(path: Path) -> dict[str, np.ndarray]:
    sequences: dict[str, np.ndarray] = {}
    name: str | None = None
    chunks: list[bytes] = []

    def store_sequence() -> None:
        if name is None:
            return
        if name in sequences:
            raise ValueError(f"duplicate FASTA sequence {name!r}")
        sequences[name] = encode_sequence(b"".join(chunks))

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fasta:
        for line_number, raw_line in enumerate(fasta, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                store_sequence()
                name = line[1:].split(maxsplit=1)[0].decode("ascii")
                if not name:
                    raise ValueError(f"{path}:{line_number}: empty FASTA name")
                chunks = []
            elif name is None:
                raise ValueError(f"{path}:{line_number}: sequence before FASTA header")
            else:
                chunks.append(line)
    store_sequence()
    if not sequences:
        raise ValueError(f"{path}: no FASTA sequences")
    return sequences


def dinucleotide_codes(
    sequence: np.ndarray,
    start: int,
    stop: int,
    strand: str,
) -> np.ndarray:
    if start < 0 or stop < start or stop > len(sequence):
        raise ValueError(f"invalid interval [{start}, {stop}) for length {len(sequence)}")
    codes = np.full(stop - start, 255, dtype=np.uint8)
    if strand == "+":
        valid_start = max(start, 1)
        if valid_start < stop:
            first = sequence[valid_start - 1 : stop - 1]
            second = sequence[valid_start:stop]
            valid = (first < 4) & (second < 4)
            values = first * 4 + second
            target = codes[valid_start - start :]
            target[valid] = values[valid]
        return codes
    if strand == "-":
        valid_stop = min(stop, len(sequence) - 1)
        if start < valid_stop:
            current = sequence[start:valid_stop]
            following = sequence[start + 1 : valid_stop + 1]
            valid = (current < 4) & (following < 4)
            values = (3 - following) * 4 + (3 - current)
            target = codes[: valid_stop - start]
            target[valid] = values[valid]
        return codes
    raise ValueError(f"unsupported strand: {strand!r}")


def kmer_codes(
    sequence: np.ndarray,
    start: int,
    stop: int,
    strand: str,
    *,
    k: int,
) -> np.ndarray:
    if k < 2 or k > 6:
        raise ValueError("k must be between 2 and 6")
    if start < 0 or stop < start or stop > len(sequence):
        raise ValueError(f"invalid interval [{start}, {stop}) for length {len(sequence)}")

    missing = 4**k
    codes = np.full(stop - start, missing, dtype=np.uint16)
    if strand == "+":
        valid_start = max(start, k - 1)
        if valid_start < stop:
            values = np.zeros(stop - valid_start, dtype=np.uint16)
            valid = np.ones(stop - valid_start, dtype=np.bool_)
            window_start = valid_start - k + 1
            for offset in range(k):
                bases = sequence[window_start + offset : stop - k + 1 + offset]
                valid &= bases < 4
                values = values * 4 + bases
            target = codes[valid_start - start :]
            target[valid] = values[valid]
        return codes
    if strand == "-":
        valid_stop = min(stop, len(sequence) - k + 1)
        if start < valid_stop:
            values = np.zeros(valid_stop - start, dtype=np.uint16)
            valid = np.ones(valid_stop - start, dtype=np.bool_)
            for offset in range(k - 1, -1, -1):
                bases = sequence[start + offset : valid_stop + offset]
                valid &= bases < 4
                values = values * 4 + (3 - bases)
            target = codes[: valid_stop - start]
            target[valid] = values[valid]
        return codes
    raise ValueError(f"unsupported strand: {strand!r}")


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def find_csrna_replicate_paths(participants: Path) -> tuple[Path, Path]:
    pattern = re.compile(r"^csRNA(?:-.+)?-r([12])-train\.bed\.gz$")
    matches: dict[int, list[Path]] = {1: [], 2: []}
    for path in participants.glob("csRNA*-train.bed.gz"):
        match = pattern.fullmatch(path.name)
        if match is not None:
            matches[int(match.group(1))].append(path)
    for replicate, paths in matches.items():
        if len(paths) != 1:
            raise ValueError(
                f"expected exactly one filtered csRNA r{replicate} training BED in "
                f"{participants}, found {len(paths)}"
            )
    return matches[1][0], matches[2][0]


def _bed_rows(path: Path) -> Iterable[tuple[str, int, int, str]]:
    with _open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), fields[5]


def _bed_signal_rows(path: Path) -> Iterable[tuple[str, int, int, float, str]]:
    with _open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), float(fields[4]), fields[5]


def _site_code(sequence: np.ndarray, position: int, strand: str) -> int:
    return int(dinucleotide_codes(sequence, position, position + 1, strand)[0])


def fit_dinucleotide_rates(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    positive_paths: list[Path],
) -> np.ndarray:
    totals = np.zeros(16, dtype=np.int64)
    for chrom, start, stop, strand in _bed_rows(template_path):
        try:
            sequence = sequences[chrom]
        except KeyError as error:
            raise ValueError(f"template references unknown sequence {chrom!r}") from error
        codes = dinucleotide_codes(sequence, start, stop, strand)
        totals += np.bincount(codes[codes < 16], minlength=16)

    positive_sites: set[tuple[str, int, str]] = set()
    for positive_path in positive_paths:
        for chrom, start, stop, strand in _bed_rows(positive_path):
            if stop <= start:
                raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
            positive_sites.update((chrom, position, strand) for position in range(start, stop))

    positives = np.zeros(16, dtype=np.int64)
    for chrom, position, strand in positive_sites:
        try:
            code = _site_code(sequences[chrom], position, strand)
        except KeyError as error:
            raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
        if code < 16:
            positives[code] += 1

    return np.divide(
        positives,
        totals,
        out=np.zeros(16, dtype=np.float64),
        where=totals != 0,
    )


def fit_kmer_statistics(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    positive_paths: list[Path],
    *,
    k: int,
) -> KmerStatistics:
    category_count = 4**k
    totals = _fit_kmer_totals(sequences, template_path, k=k)

    positive_sites: set[tuple[str, int, str]] = set()
    for positive_path in positive_paths:
        for chrom, start, stop, strand in _bed_rows(positive_path):
            if stop <= start:
                raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
            positive_sites.update((chrom, position, strand) for position in range(start, stop))

    positives = np.zeros(category_count, dtype=np.int64)
    for chrom, position, strand in positive_sites:
        try:
            code = int(kmer_codes(sequences[chrom], position, position + 1, strand, k=k)[0])
        except KeyError as error:
            raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
        if code < category_count:
            positives[code] += 1

    return KmerStatistics(totals=totals, positives=positives)


def _fit_kmer_totals(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    *,
    k: int,
) -> np.ndarray:
    category_count = 4**k
    totals = np.zeros(category_count, dtype=np.int64)
    for chrom, start, stop, strand in _bed_rows(template_path):
        try:
            sequence = sequences[chrom]
        except KeyError as error:
            raise ValueError(f"template references unknown sequence {chrom!r}") from error
        codes = kmer_codes(sequence, start, stop, strand, k=k)
        totals += np.bincount(codes[codes < category_count], minlength=category_count)
    return totals


def fit_kmer_signal_rates(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    signal_paths: list[Path],
    *,
    k: int,
) -> np.ndarray:
    category_count = 4**k
    totals = _fit_kmer_totals(sequences, template_path, k=k)
    signals = np.zeros(category_count, dtype=np.float64)
    for signal_path in signal_paths:
        for chrom, start, stop, signal, strand in _bed_signal_rows(signal_path):
            if stop <= start:
                raise ValueError(f"signal interval must be non-empty: {chrom}:{start}-{stop}")
            if signal < 0:
                raise ValueError(f"signal must be non-negative: {chrom}:{start}-{stop}")
            try:
                codes = kmer_codes(sequences[chrom], start, stop, strand, k=k)
            except KeyError as error:
                raise ValueError(f"signal site references unknown sequence {chrom!r}") from error
            valid_codes = codes[codes < category_count]
            signals += np.bincount(
                valid_codes,
                weights=np.full(valid_codes.size, signal),
                minlength=category_count,
            )

    rates = np.divide(
        signals,
        totals,
        out=np.zeros_like(signals),
        where=totals != 0,
    )
    maximum = rates.max(initial=0.0)
    if maximum > 0:
        rates /= maximum
    return rates


def fit_kmer_replicate_support_rates(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    positive_paths: list[Path],
    *,
    k: int,
) -> np.ndarray:
    if not positive_paths:
        raise ValueError("at least one replicate is required")
    category_count = 4**k
    totals = _fit_kmer_totals(sequences, template_path, k=k)
    supports = np.zeros(category_count, dtype=np.int64)
    for positive_path in positive_paths:
        replicate_sites: set[tuple[str, int, str]] = set()
        for chrom, start, stop, strand in _bed_rows(positive_path):
            if stop <= start:
                raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
            replicate_sites.update((chrom, position, strand) for position in range(start, stop))
        for chrom, position, strand in replicate_sites:
            try:
                code = int(kmer_codes(sequences[chrom], position, position + 1, strand, k=k)[0])
            except KeyError as error:
                raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
            if code < category_count:
                supports[code] += 1

    denominators = totals * len(positive_paths)
    return np.divide(
        supports,
        denominators,
        out=np.zeros(category_count, dtype=np.float64),
        where=denominators != 0,
    )


def _normalized_dense_ranks(values: np.ndarray) -> np.ndarray:
    unique_values, inverse = np.unique(values, return_inverse=True)
    if unique_values.size == 1:
        return np.full(values.shape, 0.5, dtype=np.float64)
    return inverse.astype(np.float64) / (unique_values.size - 1)


def fuse_kmer_rates(occurrence_rates: np.ndarray, signal_rates: np.ndarray) -> np.ndarray:
    if occurrence_rates.shape != signal_rates.shape:
        raise ValueError("occurrence and signal rates must have the same shape")
    return (
        _normalized_dense_ranks(occurrence_rates)
        + _normalized_dense_ranks(signal_rates)
    ) / 2


def average_kmer_rates(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if first.shape != second.shape:
        raise ValueError("rates must have the same shape")
    return (first + second) / 2


def fit_kmer_rates(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    positive_paths: list[Path],
    *,
    k: int,
) -> np.ndarray:
    return fit_kmer_statistics(
        sequences,
        template_path,
        positive_paths,
        k=k,
    ).rates


def write_predictions(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    rates: np.ndarray,
    output_path: Path,
    chunk_size: int = 1_000_000,
) -> int:
    if rates.shape != (16,):
        raise ValueError("rates must contain exactly 16 dinucleotide scores")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    formatted = np.asarray(
        [f"{value:.5f}\n".encode("ascii") for value in rates] + [b"0.00000\n"],
        dtype="S8",
    )
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as raw_output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_output, mtime=0) as output:
            for chrom, start, stop, strand in _bed_rows(template_path):
                try:
                    sequence = sequences[chrom]
                except KeyError as error:
                    raise ValueError(f"template references unknown sequence {chrom!r}") from error
                for chunk_start in range(start, stop, chunk_size):
                    chunk_stop = min(chunk_start + chunk_size, stop)
                    codes = dinucleotide_codes(sequence, chunk_start, chunk_stop, strand)
                    safe_codes = np.where(codes < 16, codes, 16)
                    output.write(formatted[safe_codes].tobytes())
                    line_count += chunk_stop - chunk_start
    return line_count


def write_kmer_predictions(
    sequences: dict[str, np.ndarray],
    template_path: Path,
    rates: np.ndarray,
    output_path: Path,
    *,
    k: int,
    chunk_size: int = 1_000_000,
) -> int:
    category_count = 4**k
    if rates.shape != (category_count,):
        raise ValueError(f"rates must contain exactly {category_count} k-mer scores")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    formatted = np.asarray(
        [f"{value:.5f}\n".encode("ascii") for value in rates] + [b"0.00000\n"],
        dtype="S8",
    )
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as raw_output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_output, mtime=0) as output:
            for chrom, start, stop, strand in _bed_rows(template_path):
                try:
                    sequence = sequences[chrom]
                except KeyError as error:
                    raise ValueError(f"template references unknown sequence {chrom!r}") from error
                for chunk_start in range(start, stop, chunk_size):
                    chunk_stop = min(chunk_start + chunk_size, stop)
                    codes = kmer_codes(sequence, chunk_start, chunk_stop, strand, k=k)
                    safe_codes = np.where(codes < category_count, codes, category_count)
                    output.write(formatted[safe_codes].tobytes())
                    line_count += chunk_stop - chunk_start
    return line_count


def run_dinucleotide_baseline(dataset_dir: Path, output_path: Path) -> BaselineResult:
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    rates = fit_dinucleotide_rates(
        sequences,
        participants / "template.train.bed.gz",
        find_csrna_replicate_paths(participants),
    )
    line_count = write_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_kmer_baseline(dataset_dir: Path, output_path: Path, *, k: int) -> BaselineResult:
    if k == 2:
        return run_dinucleotide_baseline(dataset_dir, output_path)
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    rates = fit_kmer_rates(
        sequences,
        participants / "template.train.bed.gz",
        find_csrna_replicate_paths(participants),
        k=k,
    )
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_smoothed_kmer_baseline(
    dataset_dir: Path,
    output_path: Path,
    *,
    k: int,
    alpha: float,
) -> BaselineResult:
    if k < 3:
        raise ValueError("smoothed k-mer baseline requires k >= 3")
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    positive_paths = find_csrna_replicate_paths(participants)
    child = fit_kmer_statistics(
        sequences,
        participants / "template.train.bed.gz",
        positive_paths,
        k=k,
    )
    parent_rates = fit_kmer_rates(
        sequences,
        participants / "template.train.bed.gz",
        positive_paths,
        k=k - 1,
    )
    rates = smooth_kmer_rates(child, parent_rates, alpha=alpha)
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_count_weighted_kmer_baseline(
    dataset_dir: Path,
    output_path: Path,
    *,
    k: int,
) -> BaselineResult:
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    rates = fit_kmer_signal_rates(
        sequences,
        participants / "template.train.bed.gz",
        find_csrna_replicate_paths(participants),
        k=k,
    )
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_rank_fused_kmer_baseline(
    dataset_dir: Path,
    output_path: Path,
    *,
    k: int,
) -> BaselineResult:
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    signal_paths = find_csrna_replicate_paths(participants)
    occurrence_rates = fit_kmer_rates(
        sequences,
        participants / "template.train.bed.gz",
        signal_paths,
        k=k,
    )
    signal_rates = fit_kmer_signal_rates(
        sequences,
        participants / "template.train.bed.gz",
        signal_paths,
        k=k,
    )
    rates = fuse_kmer_rates(occurrence_rates, signal_rates)
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_replicate_support_kmer_baseline(
    dataset_dir: Path,
    output_path: Path,
    *,
    k: int,
) -> BaselineResult:
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    rates = fit_kmer_replicate_support_rates(
        sequences,
        participants / "template.train.bed.gz",
        find_csrna_replicate_paths(participants),
        k=k,
    )
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)


def run_replicate_consensus_kmer_baseline(
    dataset_dir: Path,
    output_path: Path,
    *,
    k: int,
) -> BaselineResult:
    participants = dataset_dir / "for_participants"
    sequences = load_fasta(dataset_dir / "genome" / "genome.fa.gz")
    positive_paths = find_csrna_replicate_paths(participants)
    occurrence_rates = fit_kmer_rates(
        sequences,
        participants / "template.train.bed.gz",
        positive_paths,
        k=k,
    )
    support_rates = fit_kmer_replicate_support_rates(
        sequences,
        participants / "template.train.bed.gz",
        positive_paths,
        k=k,
    )
    rates = average_kmer_rates(occurrence_rates, support_rates)
    line_count = write_kmer_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
        k=k,
    )
    return BaselineResult(rates=rates, line_count=line_count)
