import gzip
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from prepare import ASSEMBLIES, check_dataset, find_replicate_paths

PROJECT_DIR = Path(__file__).resolve().parent
K = 6
FLANK_OFFSETS = tuple(range(-20, -5))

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

def oriented_bases(sequence, start, stop, strand, offset):
    positions = np.arange(start, stop)
    coordinates = positions + offset if strand == "+" else positions - offset
    codes = np.full(stop - start, 255, dtype=np.uint8)
    valid = (coordinates >= 0) & (coordinates < len(sequence))
    codes[valid] = sequence[coordinates[valid]]
    if strand == "-":
        valid = codes < 4
        codes[valid] = 3 - codes[valid]
    elif strand != "+":
        raise ValueError(f"unsupported strand: {strand!r}")
    return codes

def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()

def read_bed_rows(path):
    with open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), fields[5]

def read_bed_files(paths):
    for path in paths:
        yield from read_bed_rows(path)

def fit_model(sequences, template_path, positive_paths, dataset_name):
    category_count = 4**K
    totals = np.zeros(category_count, dtype=np.int64)
    background = np.zeros(4, dtype=np.int64)
    background_count = sum(1 for _ in read_bed_rows(template_path))

    rows = tqdm(read_bed_rows(template_path), total=background_count,
        desc=f"{dataset_name}: Fitting background", ascii=True)
    for chrom, start, stop, strand in rows:
        try:
            sequence = sequences[chrom]
        except KeyError as error:
            raise ValueError(f"template references unknown sequence {chrom!r}") from error
        codes = encode_kmers(sequence, start, stop, strand)
        totals += np.bincount(codes[codes < category_count], minlength=category_count)
        bases = oriented_bases(sequence, start, stop, strand, 0)
        background += np.bincount(bases[bases < 4], minlength=4)

    positive_sites = set()
    rows = tqdm(read_bed_files(positive_paths),
                desc=f"{dataset_name}: Collecting positives", ascii=True)
    for chrom, start, stop, strand in rows:
        if stop <= start:
            raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
        positive_sites.update((chrom, position, strand) for position in range(start, stop))
    positives = np.zeros(category_count, dtype=np.int64)
    flank_counts = np.zeros((len(FLANK_OFFSETS), 4), dtype=np.int64)

    rows = tqdm(positive_sites, desc=f"{dataset_name}: Fitting positives", ascii=True)
    for chrom, position, strand in rows:
        try:
            code = int(encode_kmers(sequences[chrom], position, position + 1, strand)[0])
        except KeyError as error:
            raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
        if code < category_count:
            positives[code] += 1
        sequence = sequences[chrom]
        for index, offset in enumerate(FLANK_OFFSETS):
            base = int(oriented_bases(sequence, position, position + 1, strand, offset)[0])
            if base < 4:
                flank_counts[index, base] += 1
    core_scores = np.log((positives + 1) / (positives.sum() + category_count))
    core_scores -= np.log((totals + 1) / (totals.sum() + category_count))
    positive_base_rates = (flank_counts + 1) / (flank_counts.sum(axis=1, keepdims=True) + 4)
    background_rates = (background + 1) / (background.sum() + 4)
    return core_scores, np.log(positive_base_rates / background_rates)

def write_predictions(sequences, template_path, core_scores, flank_scores, output_path):
    category_count = 4**K
    formatted = np.asarray([f"{value / 100_000:.5f}\n".encode("ascii") for value in range(100_001)], dtype="S8")
    expected_lines = sum(stop - start for _, start, stop, _ in read_bed_rows(template_path))
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as raw_output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_output, compresslevel=6, mtime=0) as output:
            with tqdm(total=expected_lines, desc="Writing predictions", unit="positions", ascii=True) as progress:
                for chrom, start, stop, strand in read_bed_rows(template_path):
                    try:
                        sequence = sequences[chrom]
                    except KeyError as error:
                        raise ValueError(f"template references unknown sequence {chrom!r}") from error
                    for chunk_start in range(start, stop, 1_000_000):
                        chunk_stop = min(chunk_start + 1_000_000, stop)
                        codes = encode_kmers(sequence, chunk_start, chunk_stop, strand)
                        scores = np.zeros(chunk_stop - chunk_start, dtype=np.float64)
                        valid = codes < category_count
                        scores[valid] = core_scores[codes[valid]]
                        for index, offset in enumerate(FLANK_OFFSETS):
                            bases = oriented_bases(sequence, chunk_start, chunk_stop, strand, offset)
                            valid = bases < 4
                            scores[valid] += flank_scores[index, bases[valid]]
                        probabilities = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
                        output.write(formatted[np.rint(probabilities * 100_000).astype(np.int32)].tobytes())
                        line_count += chunk_stop - chunk_start
                        progress.update(chunk_stop - chunk_start)
    return line_count

def run_model(dataset, output_path):
    dataset_name = dataset.name
    participants = dataset / "for_participants"
    print(f"Loading {dataset_name} genome...", flush=True)
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz")
    core_scores, flank_scores = fit_model(
        sequences, participants / "template.train.bed.gz", find_replicate_paths(participants), dataset_name
    )
    print(f"Writing {dataset_name} predictions...", flush=True)
    return write_predictions(
        sequences, participants / "template.test.bed.gz", core_scores, flank_scores, output_path
    )

def get_dataset(data_root, assembly):
    dataset = data_root / "extracted" / assembly
    if not check_dataset(dataset):
        raise ValueError(f"missing or incomplete prepared dataset: {dataset}; run prepare.py")
    return dataset

def build_submission(data_root, output_dir):
    for assembly in ASSEMBLIES:
        output_path = output_dir / f"{assembly}.predictions.txt.gz"
        line_count = run_model(get_dataset(data_root, assembly), output_path)
        print(f"{assembly}\t{line_count}\t{output_path}")

def generate_submission(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: submission.py", file=sys.stderr)
        return 2
    data_root = PROJECT_DIR / "data"
    try:
        build_submission(data_root, data_root / "submissions" / "context-kmer-k6")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(generate_submission())
