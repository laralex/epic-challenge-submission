from concurrent.futures import ThreadPoolExecutor
import os
import sys
import zlib

import numpy as np
from tqdm import tqdm

from common import PROFILE_RUNS, PROJECT_DIR, SPECIES_ASSEMBLIES, calculate_run_tag, print_error

MAX_SUBMISSION_SIZE = 1_000_000_000
MAX_RELATIVE_ERROR_PPM = 20
ERROR_STEPS = (50, 75)
CHUNK = 1_000_000
WORKERS = min(8, os.cpu_count() or 1)
SCORE_SCALE = 100_000  # Prediction arrays use five decimal places as integer scores.
TEXT_WIDTH = 8  # Longest fixed-width line is "0.00000\n".
ROUNDING_STEPS = (1000, 500, 200, 100, 50, 20, 10, 5, 2)  # Try coarser gzip-friendly values first.

def compact_prediction(value, max_relative_error_ppm=MAX_RELATIVE_ERROR_PPM):
    ppm_scale = 1_000_000
    for step in ROUNDING_STEPS:
        rounded = round(value / step) * step
        if value and 0 <= rounded <= SCORE_SCALE and abs(rounded - value) * ppm_scale <= max_relative_error_ppm * value:
            value = rounded
            break
    return (f"{value / SCORE_SCALE:.5f}".rstrip("0").rstrip(".") + "\n").encode("ascii")

_COMPACT_VALUES = tuple(compact_prediction(value) for value in range(SCORE_SCALE + 1))
_COMPACT_LENGTHS = np.fromiter(map(len, _COMPACT_VALUES), dtype=np.uint8)
_COMPACT_BYTES = np.frombuffer(
    b"".join(value.ljust(TEXT_WIDTH, b"\0") for value in _COMPACT_VALUES), dtype=np.uint8
).reshape(-1, TEXT_WIDTH)

def compact_predictions(values, lengths=_COMPACT_LENGTHS, encoded=_COMPACT_BYTES):
    sizes = lengths[values]
    return encoded[values][np.arange(TEXT_WIDTH) < sizes[:, None]].tobytes()

def write_submission(predictions_path, output_path, description="Compressing submission", position=None, exact=False,
                     max_relative_error_ppm=MAX_RELATIVE_ERROR_PPM, compression_level=9, workers=WORKERS):
    predictions = np.load(predictions_path, mmap_mode="r", allow_pickle=False)
    if predictions.ndim != 1 or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError(f"expected a one-dimensional integer prediction array: {predictions_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    formatted = np.asarray([f"{value / SCORE_SCALE:.5f}\n".encode() for value in range(SCORE_SCALE + 1)],
                           dtype=f"S{TEXT_WIDTH}") if exact else None
    if not exact and max_relative_error_ppm != MAX_RELATIVE_ERROR_PPM:
        compact = tuple(compact_prediction(value, max_relative_error_ppm) for value in range(SCORE_SCALE + 1))
        lengths = np.fromiter(map(len, compact), dtype=np.uint8)
        encoded = np.frombuffer(b"".join(value.ljust(TEXT_WIDTH, b"\0") for value in compact),
                                dtype=np.uint8).reshape(-1, TEXT_WIDTH)
    else:
        lengths, encoded = _COMPACT_LENGTHS, _COMPACT_BYTES
    def compress_chunk(start):
        values = np.asarray(predictions[start:start + CHUNK])
        if np.any(values < 0) or np.any(values > SCORE_SCALE):
            raise ValueError(f"prediction outside [0, {SCORE_SCALE}]: {predictions_path}")
        data = formatted[values].tobytes() if exact else compact_predictions(values, lengths, encoded)
        gzip_wbits = 31  # Request a gzip wrapper around each compressed chunk.
        compressor = zlib.compressobj(level=compression_level, wbits=gzip_wbits, memLevel=9)
        return compressor.compress(data) + compressor.flush()
    with output_path.open("wb") as raw, ThreadPoolExecutor(max_workers=workers) as executor:
        with tqdm(total=len(predictions), desc=description, unit="positions", ascii=True,
                  position=position) as progress:
            for batch in range(0, len(predictions) or 1, CHUNK * workers):
                starts = range(batch, min(batch + CHUNK * workers, len(predictions) or 1), CHUNK)
                for start, data in zip(starts, executor.map(compress_chunk, starts)):
                    raw.write(data)
                    progress.update(min(CHUNK, len(predictions) - start))
    return len(predictions)

def build_species_submission(data_root, assembly, position=None, workers=WORKERS):
    run = PROFILE_RUNS[assembly]
    run_tag = calculate_run_tag(run)
    species = run["species"].title()
    predictions_path = data_root / "predictions" / f"{run_tag}.{assembly}.predictions.npy"
    if not predictions_path.is_file():
        print_error(f"missing prediction file: {predictions_path}; skipping {assembly}")
        return None
    tqdm.write(f"{assembly}: Loading {species} predictions...")
    output_path = data_root / "submissions" / f"{run_tag}.{species}.{assembly}.predictions.txt.gz"
    tqdm.write(f"{assembly}: Writing submission archive...")
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    initial_error = None if run["algorithm"] in ("occurrence", "probe", "fusion", "cage") else MAX_RELATIVE_ERROR_PPM
    try:
        for error in (initial_error, *ERROR_STEPS):
            line_count = write_submission(predictions_path, temporary, f"{species}: Compressing", position,
                                          exact=error is None, max_relative_error_ppm=error or 0, workers=workers)
            size = temporary.stat().st_size
            precision = "exact" if error is None else f"{error} ppm"
            tqdm.write(f"{assembly}: {size} bytes at {precision} precision, gzip 9")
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
            futures = [executor.submit(build_species_submission, data_root, assembly, position,
                                       max(1, WORKERS // len(assemblies)))
                       for position, assembly in enumerate(assemblies)]
            results = [future.result() for future in futures]
    for result in results:
        if result is None:
            continue
        assembly, line_count, output_path = result
        print(f"{assembly}\t{line_count}\t{output_path}\n")

def generate_submission(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    argv = [species.title() for species in argv]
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
