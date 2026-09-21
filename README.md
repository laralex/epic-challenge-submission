# EPIC challenge

Submission for
Eukaryotic Promoter and Transcription Initiation Prediction Challenge
https://epic.autosome.org

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run prepare.py # downloads and checksum-verifies the five Zenodo archives
uv run submission.py
```

`prepare.py` downloads about 7.1 GB into the ignored `data/` directory and resumes partial downloads.

`submission.py` extracts the datasets, fits the model independently for each species, writes predictions in test-template order, and validates every generated value. The five files are written to `data/submissions/hexanucleotide-k6/`:

```text
ASM119413v2.predictions.txt.gz
Ofas_2.0.predictions.txt.gz
cgigas_uk_roslin_v1.predictions.txt.gz
ilPloInte3.2.predictions.txt.gz
sSquSuc5.hap2.predictions.txt.gz
```

Each file is uploaded separately under the matching assembly in the EPIC workspace. The dataset remains subject to the organizers' data-usage agreement and must not be redistributed outside the registered team.
