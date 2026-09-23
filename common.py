from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
PROFILE_RUNS = {
    "ASM119413v2": {
        "species": "octopus",
        "algorithm": "probe",
        "version": 1,
        "probe_contigs": ("NC_069004.1", "NC_068992.1", "NC_068987.1"),
    },
    "Ofas_2.0": {
        "species": "bug",
        "algorithm": "context",
        "version": 1,
    },
    "cgigas_uk_roslin_v1": {
        "species": "oyster",
        "algorithm": "puffin",
        "version": 2
    },
    "ilPloInte3.2": {
        "species": "moth",
        "algorithm": "occurrence",
        "version": 1,
        "checkpoint_hash": "978389a3c392b4aaa764d71405fc4eb5fbe61a7639c42ba264f377a4b8227ba5",
    },
    "sSquSuc5.hap2": {
        "species": "dogfish",
        "algorithm": "puffin",
        "version": 2
    },
}

def calculate_run_tag(data_root, run):
    stem = f'{run["species"]}-{run["algorithm"]}-v'
    tag = f'{stem}{run["version"]}'
    if run["algorithm"] == "occurrence" and not (data_root / "checkpoints" / f"{tag}.pt").is_file():
        versions = [int(path.stem.removeprefix(stem)) for path in (data_root / "checkpoints").glob(f"{stem}*.pt")
                    if path.stem.removeprefix(stem).isdigit()]
        return f'{stem}{max([run["version"] + 1, *versions])}'
    return tag

SPECIES_ASSEMBLIES = {run["species"].title(): assembly for assembly, run in PROFILE_RUNS.items()}

def print_error(message):
    print(f"\033[31merror: {message}\033[0m", file=sys.stderr)
