# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

Academic use only. The solution combines [Puffin](https://github.com/jzhoulab/puffin) features and sequence models.
Models in `common.py`: Moth occurrence, Octopus probe, Bug context, Oyster and Dogfish Puffin.
Moth uses pinned weights or trains the next version locally.

## Usage
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Pass a species name to the last two commands for one species.
```bash
uv sync
uv run prepare.py
uv run train.py
uv run submission.py
```
