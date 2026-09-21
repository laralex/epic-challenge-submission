# EPIC reproduction

Reproducible training, inference, validation, and submission packaging for the EPIC transcription-initiation challenge.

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

All downloads, extracted datasets, predictions, and manifests stay inside this repository. They use the ignored `data/` directory by default. `EPIC_DATA_ROOT` may select a different location inside the repository; paths that escape the repository are rejected. Competition data and trained weights are not stored in Git.

## Canonical solution

```bash
uv run train.py
```

The no-argument command verifies all pinned inputs. The retained solution fits the positive-site rate of each strand-oriented 6-mer independently for each species, using the union of the two released csRNA training replicates. It has no external weights and uses no external biological data. On the complete Nematostella evaluation set it reached AUPRC `0.0017726155` and positive-site Spearman `0.0898256898`, improving both official metrics over the organizer's dinucleotide sanity baseline. See `METHOD.md` and `results.tsv` for details.

## Build challenge submissions

After all pinned downloads verify, one command extracts the five scored datasets, fits the canonical model, streams predictions in official template order, validates every gzip member and value, checks exact assembly-specific line counts, and writes SHA-256 hashes:

```bash
uv run submission.py
```

The command produces:

```text
data/submissions/hexanucleotide-k6/
├── ASM119413v2.predictions.txt.gz
├── Ofas_2.0.predictions.txt.gz
├── cgigas_uk_roslin_v1.predictions.txt.gz
├── ilPloInte3.2.predictions.txt.gz
├── sSquSuc5.hap2.predictions.txt.gz
└── submission-manifest.json
```

Each `.txt.gz` file is uploaded separately under the matching assembly/species in the EPIC workspace. Preserve `submission-manifest.json` with the submission record; it identifies the canonical configuration, exact line counts, filenames, and compressed-file checksums. To regenerate only selected assemblies, repeat `--assembly`, for example:

```bash
uv run submission.py --assembly ilPloInte3.2 --assembly cgigas_uk_roslin_v1
```

## Verification

```bash
uv run pytest -q
uv run sync_public.py --destination ../reproduction --check
```

The EPIC dataset is subject to the organizers' data-usage agreement and must not be redistributed outside the registered team.
