from concurrent.futures import ThreadPoolExecutor
import sys
import zlib

import numpy as np
from tqdm import tqdm

from common import PROFILE_RUNS, PROJECT_DIR, SPECIES_ASSEMBLIES, calculate_run_tag, print_error

MAX_SUBMISSION_SIZE = 1_000_000_000
MAX_RELATIVE_ERROR_PPM = 20
ERROR_STEPS = (0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000)
CHUNK = 1_000_000

def compact_prediction(value, max_relative_error_ppm=MAX_RELATIVE_ERROR_PPM):
    for step in (1000, 500, 200, 100, 50, 20, 10, 5, 2):
        rounded = round(value / step) * step
        if value and 0 <= rounded <= 100_000 and abs(rounded - value) * 1_000_000 <= max_relative_error_ppm * value:
            value = rounded
            break
    return (f"{value / 100_000:.5f}".rstrip("0").rstrip(".") + "\n").encode("ascii")

_COMPACT_VALUES = tuple(compact_prediction(value) for value in range(100_001))
_COMPACT_LENGTHS = np.fromiter(map(len, _COMPACT_VALUES), dtype=np.uint8)
_COMPACT_BYTES = np.frombuffer(
    b"".join(value.ljust(8, b"\0") for value in _COMPACT_VALUES), dtype=np.uint8
).reshape(-1, 8)

def compact_predictions(values, lengths=_COMPACT_LENGTHS, encoded=_COMPACT_BYTES):
    sizes = lengths[values]
    return encoded[values][np.arange(8) < sizes[:, None]].tobytes()

def write_submission(predictions_path, output_path, description="Compressing submission", position=None, exact=False,
                     max_relative_error_ppm=MAX_RELATIVE_ERROR_PPM):
    predictions = np.load(predictions_path, mmap_mode="r", allow_pickle=False)
    if predictions.ndim != 1 or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError(f"expected a one-dimensional integer prediction array: {predictions_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    formatted = np.asarray([f"{value / 100000:.5f}\n".encode() for value in range(100001)], dtype="S8") if exact else None
    if not exact and max_relative_error_ppm != MAX_RELATIVE_ERROR_PPM:
        compact = tuple(compact_prediction(value, max_relative_error_ppm) for value in range(100_001))
        lengths = np.fromiter(map(len, compact), dtype=np.uint8)
        encoded = np.frombuffer(b"".join(value.ljust(8, b"\0") for value in compact), dtype=np.uint8).reshape(-1, 8)
    else:
        lengths, encoded = _COMPACT_LENGTHS, _COMPACT_BYTES
    with output_path.open("wb") as raw:
        compressor = zlib.compressobj(level=9, wbits=31, memLevel=9)
        with tqdm(total=len(predictions), desc=description, unit="positions", ascii=True,
                  position=position) as progress:
            for start in range(0, len(predictions), CHUNK):
                values = np.asarray(predictions[start:start + CHUNK])
                if np.any(values < 0) or np.any(values > 100_000):
                    raise ValueError(f"prediction outside [0, 100000]: {predictions_path}")
                data = formatted[values].tobytes() if exact else compact_predictions(values, lengths, encoded)
                raw.write(compressor.compress(data))
                progress.update(len(values))
        raw.write(compressor.flush())
    return len(predictions)

def build_species_submission(data_root, assembly, position=None):
    run = PROFILE_RUNS[assembly]
    run_tag = calculate_run_tag(data_root, run)
    species = run["species"].title()
    predictions_path = data_root / "predictions" / f"{run_tag}.{assembly}.predictions.npy"
    if not predictions_path.is_file():
        print_error(f"missing prediction file: {predictions_path}; skipping {assembly}")
        return None
    tqdm.write(f"{assembly}: Loading {species} predictions...")
    output_path = data_root / "submissions" / f"{run_tag}.{species}.{assembly}.predictions.txt.gz"
    tqdm.write(f"{assembly}: Writing submission archive...")
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    errors = (None, *ERROR_STEPS) if run["algorithm"] in ("occurrence", "probe", "fusion", "cage") else ERROR_STEPS[3:]
    try:
        for error in errors:
            line_count = write_submission(predictions_path, temporary, f"{species}: Compressing", position,
                                          exact=error is None, max_relative_error_ppm=error or 0)
            size = temporary.stat().st_size
            tqdm.write(f"{assembly}: {size} bytes at {'exact' if error is None else f'{error} ppm'} precision")
            if size < MAX_SUBMISSION_SIZE:
                temporary.replace(output_path)
                break
        else:
            raise ValueError(f"submission exceeds size limit: {output_path}")
    finally:
        temporary.unlink(missing_ok=True)
    tqdm.write(f"{assembly}: Submission archive complete.")
    return assembly, line_count, output_path

def build_submission(data_root, assemblies=tuple(PROFILE_RUNS)):
    assemblies = tuple(assemblies)
    if len(assemblies) == 1:
        results = [build_species_submission(data_root, assemblies[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(assemblies)) as executor:
            futures = [executor.submit(build_species_submission, data_root, assembly, position)
                       for position, assembly in enumerate(assemblies)]
            results = [future.result() for future in futures]
    for result in results:
        if result is None:
            continue
        assembly, line_count, output_path = result
        print(f"{assembly}\t{line_count}\t{output_path}\n")

def generate_submission(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1 or argv and argv[0] not in SPECIES_ASSEMBLIES:
        print_error(f"usage: submission.py [{'|'.join(SPECIES_ASSEMBLIES)}]")
        return 2
    assemblies = tuple(PROFILE_RUNS) if not argv else (SPECIES_ASSEMBLIES[argv[0]],)
    data_root = PROJECT_DIR / "data"
    try:
        build_submission(data_root, assemblies)
    except (OSError, ValueError) as error:
        print_error(error)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(generate_submission())
