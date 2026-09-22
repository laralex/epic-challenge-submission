# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Academic use only. The solution combines [Puffin](https://github.com/jzhoulab/puffin) features and sequence models.
Place the Moth checkpoint at `data/checkpoints/moth-occurrence-v1.pt` (SHA256
`978389a3c392b4aaa764d71405fc4eb5fbe61a7639c42ba264f377a4b8227ba5`); it is not downloaded.

## Usage
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Pass a species name to the last two commands for one species.
```bash
uv sync
uv run prepare.py
uv run train.py
uv run submission.py
```
