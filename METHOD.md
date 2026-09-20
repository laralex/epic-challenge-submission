# EPIC method description

## Canonical model

The submission uses a species-specific, strand-oriented 6-mer positive-rate model. For every scored species, model fitting uses only the released genome, the training template, and the two repeat-filtered csRNA training replicates supplied by the challenge.

Training first expands any multi-base BED interval into individual strand-specific sites and takes the union of positive sites across replicates. For each of the 4,096 possible 6-mers, it counts all valid occurrences in the strand-oriented training template and the subset observed at a positive training site. The prediction assigned to a category is `positive occurrences / all occurrences`. Unobserved or ambiguous categories receive zero.

For the plus strand, the 6-mer ends at the predicted genomic position. For the minus strand, the reverse-complement 6-mer begins at that position. Inference follows `template.test.bed.gz` without re-sorting: all plus-strand intervals first, followed by all minus-strand intervals, with ascending genomic coordinates within every interval. Scores are serialized with five digits after the decimal point and gzip-compressed.

The model uses no external annotations, biological datasets, pretrained models, or downloaded weights. It is fitted independently for each species, so the reproduction command needs only the official EPIC package pinned in `sources.json`.

## Local evaluation

The model was selected using the complete released Nematostella test contigs as the offline challenge replica. It achieved:

- AUPRC: `0.0017726154627162594`
- positive-site Spearman: `0.08982568979263306`
- ROC AUC, auxiliary: `0.6978958202477851`
- Pearson, auxiliary: `0.013875621370971203`
- runtime: `216.30` seconds
- peak resident memory: `0.538476544` GB

The official format validator accepted all `72,613,390` predictions. The canonical compressed artifact SHA-256 was `a4ed5f863b85a1d5a03dd258b20395a902478fdfb1df8f76f1d30b3fe5ac5065`.

## Reproduction

Run the setup and checksum verification commands in `README.md`, then run `uv run submission.py`. The resulting `submission-manifest.json` records every leaderboard artifact's assembly, exact line count, and SHA-256 checksum. The five prediction files are submitted separately through the EPIC workspace.
