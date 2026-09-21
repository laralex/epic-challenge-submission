# EPIC challenge

Submission for
Eukaryotic Promoter and Transcription Initiation Prediction Challenge
https://epic.autosome.org

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run prepare.py    # downloads, verifies, and extracts the five archives into data/
uv run submission.py # fits the model and writes prediction files into data/submissions/hexanucleotide-k6/
```
