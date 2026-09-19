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
```

During the setup milestone this command verifies inputs and stops before training. The canonical training configuration, pinned-weight manifest, and inference command will be added when the first candidate is promoted. Each future manifest will identify external artifacts by immutable version and checksum.

## Verification

```bash
uv run pytest -q
```

The EPIC dataset is subject to the organizers' data-usage agreement and must not be redistributed outside the registered team.
