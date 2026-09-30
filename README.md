# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Academic use only

## Usage
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

Trained on Apple Macbook M4 Pro via PyTorch MPS backend. There was no test on CUDA backend, but it should be compatible.

```bash
uv sync
uv run prepare.py    # download datasets and pretrained models
uv run train.py      # train missing models, predict
uv run submission.py # generate EPIC submission archives
```

`train.py` and `submission.py` accept species names, to train only 1 species:
```
uv run train.py moth
```