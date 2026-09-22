# EPIC challenge

Submission for the [EPIC challenge](https://epic.autosome.org).

> EPIC (Eukaryotic Promoter and transcription Initiation prediction Challenge) is a community benchmark that asks teams to predict genome-wide Pol II transcription initiation from DNA sequence alone. EPIC aims to establish a rigorous benchmark for promoter and transcription initiation prediction in understudied species, advance sequence-based genomic modelling, and improve our understanding of how regulatory information is encoded in eukaryotic genomes. Participants will train models on experimental transcription initiation data from five non-model animal species and predict initiation signals on held-out genomic regions.



Only academic research is permitted based on the contents of this repository. Our solution is based on [Puffin](https://github.com/jzhoulab/puffin) model.

## Usage
Need Python 3.12 and [uv](https://docs.astral.sh/uv/) package manager
```bash
uv sync
uv run prepare.py    # downloads and unpacks the datasets
uv run train.py      # trains the models, and predicts
uv run submission.py # generates the EPIC submission archives
```
