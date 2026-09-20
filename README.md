# EPIC reproduction

Reproducible environment for training and pinned-weight inference in the EPIC transcription-initiation challenge.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run prepare.py metadata --check
uv run prepare.py download --all
```

The final command is a size preview. Start the resumable, checksum-verified transfer only after reviewing it:

```bash
uv run prepare.py download --all --yes
uv run prepare.py verify
```

By default, source archives are stored in a `data/` directory beside this repository. Set `EPIC_DATA_ROOT` to use another external location. Competition data and trained weights are not stored in Git.

## Training and pinned weights

```bash
uv run train.py
mkdir -p ../data/extracted ../data/runs/dinucleotide-baseline
tar -xzf ../data/downloads/jaNemVect1.1.tgz -C ../data/extracted
uv run train.py dinucleotide-baseline \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/dinucleotide-baseline/nematostella.predictions.txt.gz
uv run train.py kmer-baseline --k 3 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/trinucleotide-screen/nematostella.predictions.txt.gz
uv run train.py smoothed-kmer-baseline --k 6 --alpha 8192 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/kmer-backoff-screen/nematostella.predictions.txt.gz
uv run train.py count-weighted-kmer-baseline --k 6 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/count-weighted-kmer/nematostella.predictions.txt.gz
uv run train.py rank-fused-kmer-baseline --k 6 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/dual-objective-kmer/nematostella.predictions.txt.gz
uv run train.py replicate-support-kmer-baseline --k 6 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/replicate-support-kmer/nematostella.predictions.txt.gz
uv run train.py replicate-consensus-kmer-baseline --k 6 \
  --dataset-dir ../data/extracted/jaNemVect1.1 \
  --output ../data/runs/replicate-consensus-kmer/nematostella.predictions.txt.gz
```

The no-argument command verifies all pinned inputs. The baseline commands fit pooled positive-site rates for strand-oriented k-mers on the complete Nematostella training contigs and stream predictions in official template order. The canonical learned-model configuration, pinned-weight manifest, and inference command will be added when the first learned candidate is promoted. Each future manifest will identify external artifacts by immutable version and checksum.

## Verification

```bash
uv run pytest -q
```

The EPIC dataset is subject to the organizers' data-usage agreement and must not be redistributed outside the registered team.
