from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RUN_TAG = "puffin-v2"
MOTH_RUN_TAG = "moth-occurrence-v1"
MOTH_SHA256 = "978389a3c392b4aaa764d71405fc4eb5fbe61a7639c42ba264f377a4b8227ba5"
PROFILE_RUNS = {"ilPloInte3.2": (MOTH_RUN_TAG, MOTH_SHA256)}
SPECIES_TAGS = {
    "ASM119413v2": "Octopus",
    "Ofas_2.0": "Bug",
    "cgigas_uk_roslin_v1": "Oyster",
    "ilPloInte3.2": "Moth",
    "sSquSuc5.hap2": "Dogfish",
}
SPECIES_ASSEMBLIES = {species: assembly for assembly, species in SPECIES_TAGS.items()}
