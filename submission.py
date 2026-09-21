import gzip
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
MAX_SUBMISSION_SIZE = 1_000_000_000
MAX_RELATIVE_ERROR_PPM = 20
CHUNK = 1_000_000
SPECIES_TAGS = {
    "ASM119413v2": "Octopus",
    "Ofas_2.0": "Bug",
    "cgigas_uk_roslin_v1": "Oyster",
    "ilPloInte3.2": "Moth",
    "sSquSuc5.hap2": "Dogfish",
}

def compact_prediction(value):
    for step in (100, 10):
        rounded = round(value / step) * step
        if value and abs(rounded - value) * 1_000_000 <= MAX_RELATIVE_ERROR_PPM * value:
            value = rounded
            break
    return (f"{value / 100_000:.5f}".rstrip("0").rstrip(".") + "\n").encode("ascii")

_COMPACT_VALUES = tuple(compact_prediction(value) for value in range(100_001))
_COMPACT_LENGTHS = np.fromiter(map(len, _COMPACT_VALUES), dtype=np.uint8)
_COMPACT_BYTES = np.frombuffer(
    b"".join(value.ljust(8, b"\0") for value in _COMPACT_VALUES), dtype=np.uint8
).reshape(-1, 8)

def compact_predictions(values):
    lengths = _COMPACT_LENGTHS[values]
    return _COMPACT_BYTES[values][np.arange(8) < lengths[:, None]].tobytes()

def write_submission(predictions_path, output_path):
    predictions = np.load(predictions_path, mmap_mode="r", allow_pickle=False)
    if predictions.ndim != 1 or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError(f"expected a one-dimensional integer prediction array: {predictions_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=7) as output:
            for start in range(0, len(predictions), CHUNK):
                values = np.asarray(predictions[start:start + CHUNK])
                if np.any(values < 0) or np.any(values > 100_000):
                    raise ValueError(f"prediction outside [0, 100000]: {predictions_path}")
                output.write(compact_predictions(values))
    return len(predictions)

def build_submission(data_root, output_dir):
    predictions_dir = data_root / "predictions" / "puffin-species"
    for assembly, species in SPECIES_TAGS.items():
        predictions_path = predictions_dir / f"{assembly}.predictions.npy"
        output_path = output_dir / f"{species}.{assembly}.predictions.txt.gz"
        line_count = write_submission(predictions_path, output_path)
        if output_path.stat().st_size >= MAX_SUBMISSION_SIZE:
            raise ValueError(f"submission exceeds size limit: {output_path}")
        print(f"{assembly}\t{line_count}\t{output_path}")

def generate_submission(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: submission.py", file=sys.stderr)
        return 2
    data_root = PROJECT_DIR / "data"
    try:
        build_submission(data_root, data_root / "submissions" / "puffin-species")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(generate_submission())
