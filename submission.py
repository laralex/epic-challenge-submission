import gzip
import hashlib
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
ASSEMBLIES = (
    "ASM119413v2",
    "Ofas_2.0",
    "cgigas_uk_roslin_v1",
    "ilPloInte3.2",
    "sSquSuc5.hap2",
)
K = 6
PREDICTION_PATTERN = re.compile(r"0(?:\.[0-9]{0,5})?|1(?:\.0{0,5})?")
REQUIRED_DATASET_FILES = (
    Path("genome/genome.fa.gz"),
    Path("for_participants/template.train.bed.gz"),
    Path("for_participants/template.test.bed.gz"),
)


def encode_sequence(sequence):
    lookup = np.full(256, 255, dtype=np.uint8)
    for code, bases in enumerate((b"Aa", b"Cc", b"Gg", b"Tt")):
        lookup[np.frombuffer(bases, dtype=np.uint8)] = code
    return lookup[np.frombuffer(sequence, dtype=np.uint8)]


def load_fasta(path):
    sequences = {}
    name = None
    chunks = []

    def store_sequence():
        if name is None:
            return
        if name in sequences:
            raise ValueError(f"duplicate FASTA sequence {name!r}")
        sequences[name] = encode_sequence(b"".join(chunks))

    with gzip.open(path, "rb") as fasta:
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


def encode_kmers(sequence, start, stop, strand):
    if start < 0 or stop < start or stop > len(sequence):
        raise ValueError(f"invalid interval [{start}, {stop}) for length {len(sequence)}")

    missing = 4**K
    codes = np.full(stop - start, missing, dtype=np.uint16)
    if strand == "+":
        valid_start = max(start, K - 1)
        if valid_start < stop:
            values = np.zeros(stop - valid_start, dtype=np.uint16)
            valid = np.ones(stop - valid_start, dtype=np.bool_)
            window_start = valid_start - K + 1
            for offset in range(K):
                bases = sequence[window_start + offset : stop - K + 1 + offset]
                valid &= bases < 4
                values = values * 4 + bases
            target = codes[valid_start - start :]
            target[valid] = values[valid]
        return codes
    if strand == "-":
        valid_stop = min(stop, len(sequence) - K + 1)
        if start < valid_stop:
            values = np.zeros(valid_stop - start, dtype=np.uint16)
            valid = np.ones(valid_stop - start, dtype=np.bool_)
            for offset in range(K - 1, -1, -1):
                bases = sequence[start + offset : valid_stop + offset]
                valid &= bases < 4
                values = values * 4 + (3 - bases)
            target = codes[: valid_stop - start]
            target[valid] = values[valid]
        return codes
    raise ValueError(f"unsupported strand: {strand!r}")


def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def read_bed_rows(path):
    with open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), fields[5]


def find_replicate_paths(participants):
    pattern = re.compile(r"^csRNA(?:-.+)?-r([12])-train\.bed\.gz$")
    matches = {1: [], 2: []}
    for path in participants.glob("csRNA*-train.bed.gz"):
        match = pattern.fullmatch(path.name)
        if match is not None:
            matches[int(match.group(1))].append(path)
    for replicate, paths in matches.items():
        if len(paths) != 1:
            raise ValueError(
                f"expected one csRNA r{replicate} training BED in {participants}, "
                f"found {len(paths)}"
            )
    return matches[1][0], matches[2][0]


def fit_rates(sequences, template_path, positive_paths):
    category_count = 4**K
    totals = np.zeros(category_count, dtype=np.int64)
    for chrom, start, stop, strand in read_bed_rows(template_path):
        try:
            sequence = sequences[chrom]
        except KeyError as error:
            raise ValueError(f"template references unknown sequence {chrom!r}") from error
        codes = encode_kmers(sequence, start, stop, strand)
        totals += np.bincount(codes[codes < category_count], minlength=category_count)

    positive_sites = set()
    for positive_path in positive_paths:
        for chrom, start, stop, strand in read_bed_rows(positive_path):
            if stop <= start:
                raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
            positive_sites.update((chrom, position, strand) for position in range(start, stop))

    positives = np.zeros(category_count, dtype=np.int64)
    for chrom, position, strand in positive_sites:
        try:
            code = int(encode_kmers(sequences[chrom], position, position + 1, strand)[0])
        except KeyError as error:
            raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
        if code < category_count:
            positives[code] += 1

    return np.divide(
        positives,
        totals,
        out=np.zeros(category_count, dtype=np.float64),
        where=totals != 0,
    )


def write_predictions(sequences, template_path, rates, output_path):
    category_count = 4**K
    formatted = np.asarray(
        [f"{value:.5f}\n".encode("ascii") for value in rates] + [b"0.00000\n"],
        dtype="S8",
    )
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as raw_output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_output, mtime=0) as output:
            for chrom, start, stop, strand in read_bed_rows(template_path):
                try:
                    sequence = sequences[chrom]
                except KeyError as error:
                    raise ValueError(f"template references unknown sequence {chrom!r}") from error
                for chunk_start in range(start, stop, 1_000_000):
                    chunk_stop = min(chunk_start + 1_000_000, stop)
                    codes = encode_kmers(sequence, chunk_start, chunk_stop, strand)
                    safe_codes = np.where(codes < category_count, codes, category_count)
                    output.write(formatted[safe_codes].tobytes())
                    line_count += chunk_stop - chunk_start
    return line_count


def run_model(dataset, output_path):
    participants = dataset / "for_participants"
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz")
    rates = fit_rates(
        sequences,
        participants / "template.train.bed.gz",
        find_replicate_paths(participants),
    )
    return write_predictions(
        sequences,
        participants / "template.test.bed.gz",
        rates,
        output_path,
    )


def check_dataset(dataset):
    if not all((dataset / relative).is_file() for relative in REQUIRED_DATASET_FILES):
        return False
    try:
        find_replicate_paths(dataset / "for_participants")
    except ValueError:
        return False
    return True


def get_dataset(data_root, assembly):
    extracted_root = data_root / "extracted"
    dataset = extracted_root / assembly
    if check_dataset(dataset):
        return dataset
    if dataset.exists():
        raise ValueError(f"incomplete extracted dataset: {dataset}")

    archive_path = data_root / "downloads" / f"{assembly}.tgz"
    if not archive_path.is_file():
        raise ValueError(f"missing source archive: {archive_path}")
    extracted_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{assembly}.", dir=extracted_root) as temporary_name:
        temporary_root = Path(temporary_name)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(temporary_root, filter="data")
        temporary_dataset = temporary_root / assembly
        if not check_dataset(temporary_dataset):
            raise ValueError(f"archive does not contain a complete {assembly} dataset")
        temporary_dataset.rename(dataset)
    return dataset


def validate(path, expected_lines):
    line_count = 0
    with gzip.open(path, "rt", newline="") as predictions:
        for line_count, raw_line in enumerate(predictions, start=1):
            value = raw_line[:-1] if raw_line.endswith("\n") else raw_line
            if PREDICTION_PATTERN.fullmatch(value) is None:
                raise ValueError(f"invalid prediction at line {line_count}: {value!r}")
    if line_count != expected_lines:
        raise ValueError(f"expected {expected_lines} predictions, found {line_count}")

    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return line_count, digest.hexdigest()


def build_submission(data_root, output_dir):
    for assembly in ASSEMBLIES:
        output_path = output_dir / f"{assembly}.predictions.txt.gz"
        expected_lines = run_model(get_dataset(data_root, assembly), output_path)
        line_count, checksum = validate(output_path, expected_lines)
        print(f"{assembly}\t{line_count}\t{checksum}\t{output_path}")


def generate_submission(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: submission.py", file=sys.stderr)
        return 2

    data_root = PROJECT_DIR / "data"
    try:
        build_submission(data_root, data_root / "submissions" / "hexanucleotide-k6")
    except (OSError, ValueError, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(generate_submission())
