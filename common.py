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
        "algorithm": "occurrence",
        "version": 2,
        "cnn": "octopus-masked-v2.pt",
    },
    "Ofas_2.0": {
        "species": "bug",
        "algorithm": "occurrence",
        "version": 2,
        "cnn": "bug-masked-v2.pt",
    },
    "cgigas_uk_roslin_v1": {
        "species": "oyster",
        "algorithm": "cage",
        "version": 1,
        "borzoi": True,
    },
    "ilPloInte3.2": {
        "species": "moth",
        "algorithm": "fusion",
        "version": 2,
        "cnn": "moth-occurrence-v1.pt",
        "fallback": "moth-cnn-six-v1.pt",
        "strength": "moth-strength-v1.pt",
        "dnabert": "dnabert-moth-v1.pt",
        "checkpoint_hash": "978389a3c392b4aaa764d71405fc4eb5fbe61a7639c42ba264f377a4b8227ba5",
    },
    "sSquSuc5.hap2": {
        "species": "dogfish",
        "algorithm": "fusion",
        "version": 4,
        "borzoi": True,
        "cnn": "dogfish-cnn-v1.pt",
        "dnabert": "dnabert-shared-v1.pt",
    },
}

# Borzoi replicate 0: https://huggingface.co/johahi/borzoi-replicate-0 (Johannes Hingerl, CC-BY-4.0).
BORZOI_HASHES = {
    "model.safetensors": "d839593c3350bc3aea93b7a6d1fc3ce2b1629e0f4322ecb3c6b6743d14932f75",
    "config.json": "36abbcd288215e1df7172b16aae099faf8a5bced15d6e4a3b37f3fc347cc9d35",
}
BORZOI_TARGETS_SHA256 = "cb0c1d4baf514f44de458364b2ae0b85f722a80b72cbe66c56bd700faa481785"
CHECKPOINT_HASHES = {
    "octopus-masked-v2.pt": "0b30ba73ee3492b6324da2496e66854f1c6cbaceb8f70b781b8a44501ce02293",
    "bug-masked-v2.pt": "9ada09f9b50df0811bab219313e4cff0195e95d8713ff28cf3db633717fccb66",
    "dnabert-shared-v1.pt": "23faed44e2fff1c5bd5799dae5a33efccc3678f17a51499ab90e21083c52beda",
    "dnabert-moth-v1.pt": "7dbefbdcc0f92da557949951bf0f1c9904ee70b3aadde23d38b847d779b2452a",
    "dogfish-cnn-v1.pt": "58ec7c2f33888438187ce99823ce217f2603ac19590f2e16151ff497880729aa",
    "octopus-cnn-v1.pt": "f84d9bec228fdcf98c5469f3a4b8b94bb39a28b0d378d9a58ce700d88a3c5a23",
    "moth-cnn-six-v1.pt": "6f3d0dd34f5da67f1ddacb8380bd6dd9c22cef998c1ce1864d4bbba3e194859f",
    "moth-occurrence-v1.pt": "978389a3c392b4aaa764d71405fc4eb5fbe61a7639c42ba264f377a4b8227ba5",
    "moth-strength-v1.pt": "885d6260c090829a1e117ac60b9638f417ccc5ed6020f353d4dc7745f18dff07",
}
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

def calculate_run_tag(data_root, run):
    stem = f'{run["species"]}-{run["algorithm"]}-v'
    tag = f'{stem}{run["version"]}'
    if run["algorithm"] == "occurrence" and "cnn" not in run and not (
        data_root / "checkpoints" / f"{tag}.pt"
    ).is_file():
        versions = [int(path.stem.removeprefix(stem)) for path in (data_root / "checkpoints").glob(f"{stem}*.pt")
                    if path.stem.removeprefix(stem).isdigit()]
        return f'{stem}{max([run["version"] + 1, *versions])}'
    return tag

# Retained folds; the first six contigs (three for oyster) define the DNABERT/small-CNN screen.
TRAINING_CONTIGS = {
    "ASM119413v2": (
        "NC_069004.1", "NC_068992.1", "NC_068987.1", "NC_069009.1", "NC_069010.1",
        "NC_068985.1", "NC_068991.1", "NC_068998.1", "NC_068997.1", "NC_069000.1",
        "NC_069002.1", "NC_068994.1",
    ),
    "Ofas_2.0": (
        "KZ806907.1", "KZ806879.1", "KZ806884.1", "KZ806896.1", "KZ807346.1",
        "KZ806924.1", "KZ806889.1", "KZ806912.1", "KZ806910.1", "KZ806888.1",
        "KZ806980.1", "KZ807013.1", "KZ806987.1", "KZ806880.1", "KZ806874.1",
        "KZ806899.1", "KZ806969.1", "KZ806942.1", "KZ806941.1", "KZ806967.1",
        "KZ806948.1", "KZ806890.1", "KZ806955.1", "KZ806906.1", "KZ815670.1",
        "KZ806943.1", "KZ806898.1", "KZ806922.1", "KZ807023.1", "KZ806877.1",
        "KZ807065.1", "KZ806885.1", "KZ806916.1", "KZ806962.1", "KZ806919.1",
        "KZ806904.1",
    ),
    "cgigas_uk_roslin_v1": (
        "NC_047564.1", "NC_047561.1", "NW_022994865.1",
    ),
    "ilPloInte3.2": (
        "NC_071315.1", "NC_071308.1", "NC_071298.1", "NC_071306.1", "NC_071314.1",
        "NC_071317.1", "NC_071324.2", "NC_071301.1", "NC_071318.1", "NC_071304.1",
        "NC_071321.1", "NC_071295.1", "NC_071307.1", "NC_071320.1", "NC_071311.1",
        "NC_071296.1", "NC_071316.1", "NC_071297.1", "NC_071294.1", "NC_071299.1",
        "NC_071305.1",
    ),
    "sSquSuc5.hap2": (
        "JBNPQJ010000080.1", "JBNPQJ010000092.1", "JBNPQJ010000112.1", "CM115720.1", "JBNPQJ010000037.1",
        "CM115712.1",
    ),
}

SPECIES_ASSEMBLIES = {run["species"].title(): assembly for assembly, run in PROFILE_RUNS.items()}

def print_error(message):
    print(f"\033[31merror: {message}\033[0m", file=sys.stderr)
