# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Academic use only

## Usage
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Missing checkpoints are trained automatically.
```bash
uv sync
uv run prepare.py    # download datasets and pretrained models
uv run train.py      # train missing models, predict
uv run submission.py # generate EPIC submission archives
```

`train.py` and `submission.py` accept species names case-insensitively:
```
uv run train.py moth
```