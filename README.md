# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Python 3.12 + [uv](https://docs.astral.sh/uv/). Academic research only (Puffin).

```bash
uv sync
uv run prepare.py    # downloads and unpacks the datasets
uv run train.py      # trains the models, and predicts
uv run submission.py # generates the EPIC submission archives
```
