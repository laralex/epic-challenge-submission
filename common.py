from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
PUFFIN_REVISION = "9bc81eb922f44556879d1d2afd4c757a1d6c291e"
PUFFIN_SHA256 = "d8a3c4a3a67d99d43606544128498c03688cac17c3f4098987f3955e26627559"
DNABERT_REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
BORZOI_REVISION = "521db103372769581b8d1d616e6a3b496da490c5"
PROFILE_RUNS = {
    "ASM119413v2": {
        "species": "octopus",
        "version": 7,
        "multiscale": "octopus-v7-multiscale.pt",
        "profile": "octopus-v7-hierarchical-profile.pt",
        "rank_power": 0.6,
        "score_step": 5,
    },
    "Ofas_2.0": {
        "species": "bug",
        "version": 8,
        "multiscale": "bug-v8-multiscale.pt",
        "profile": "bug-v8-hierarchical-profile.pt",
        "rank_power": 0.6,
        "score_step": 10,
    },
    "cgigas_uk_roslin_v1": {
        "species": "oyster",
        "version": 5,
        "multiscale": "oyster-v5-multiscale.pt",
        "profile": "oyster-v5-hierarchical-profile.pt",
        "rank_power": 0.6,
        "score_step": 10,
    },
    "ilPloInte3.2": {
        "species": "moth",
        "version": 15,
        "multiscale": "moth-v15-multiscale.pt",
        "profile": "moth-v15-hierarchical-profile.pt",
        "regional_tree": "moth-v15-hierarchical-regional-tree.joblib",
        "wide_multiscale": "moth-v15-wide-multiscale.pt",
        "wide_profile": "moth-v15-wide-jitter-profile.pt",
        "attention": "moth-v15-sinusoidal-attention.pt",
        "rank_power": 0.6,
        "score_step": 10,
    },
    "sSquSuc5.hap2": {
        "species": "dogfish",
        "version": 7,
        "borzoi": True,
        "cnn": "dogfish-v7-main.pt",
        "dnabert": "dogfish-v7-encoder.pt",
        "multiscale": "dogfish-v7-multiscale.pt",
        "score_step": 10,
    },
}

# Borzoi replicate 0: https://huggingface.co/johahi/borzoi-replicate-0 (Johannes Hingerl, CC-BY-4.0).
BORZOI_HASHES = {
    "model.safetensors": "d839593c3350bc3aea93b7a6d1fc3ce2b1629e0f4322ecb3c6b6743d14932f75",
    "config.json": "36abbcd288215e1df7172b16aae099faf8a5bced15d6e4a3b37f3fc347cc9d35",
}
BORZOI_TARGETS_SHA256 = "cb0c1d4baf514f44de458364b2ae0b85f722a80b72cbe66c56bd700faa481785"
DNABERT_HASHES = {
    "bert_layers.py": "317ad7e9667980ac724c07f0174ba265c8446ca5230f6b473068ff1b911edcf9",
    "bert_padding.py": "44d1c68afb1f585fdc66c150d4c60f1ed44a89c006abc57d50531d71940d7421",
    "config.json": "ba9bdafaff0cc3e30556927474d4a179519a9864012bed2628e9f1bc23c84bfd",
    "configuration_bert.py": "95fc868641b87bbcd7a32d2cd7b9f4769c27592e129daf167d14b5b8c74ec4c5",
    "flash_attn_triton.py": "568d1ac3beca0b5e1df528a1f136aa19b6489a616fcf3784f33336a50bb1de81",
    "generation_config.json": "c993e393c12525ea015019130f83c90502efaa6de8d019e94856555614d9fae3",
    "tokenizer.json": "5d178e8ce2ba55df97fff197f4b30f40133b95d7096be398c2df6b526c5d8cd3",
    "tokenizer_config.json": "f9d18c81f4dd9dd7db02e9f27cc1203228147d890bfce9167c3af6465ff5b769",
    "pytorch_model.bin": "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba",
}

def calculate_run_tag(run):
    return f'{run["species"]}-v{run["version"]}'

SPECIES_ASSEMBLIES = {run["species"].title(): assembly for assembly, run in PROFILE_RUNS.items()}

def print_error(message):
    print(f"\033[31merror: {message}\033[0m", file=sys.stderr)

def print_success(message):
    print(f"\033[32m{message}\033[0m", flush=True)

def print_warning(message):
    print(f"\033[38;5;208m{message}\033[0m", flush=True)
