# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Academic use only

## Usage
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Pass a species name to the last two commands for one species.
```bash
uv sync
uv run prepare.py    # download datasets and pretrained models
uv run train.py      # run models, make prediction files
uv run submission.py # generate EPIC submission archives
```

`train.py` and `submission.py` allow to pass species, for one species, e.g.
```
uv run train.py Moth
```