import gzip

import numpy as np

from dinucleotide_baseline import (
    KmerStatistics,
    average_kmer_rates,
    dinucleotide_codes,
    encode_sequence,
    fit_dinucleotide_rates,
    fit_kmer_replicate_support_rates,
    fit_kmer_signal_rates,
    fuse_kmer_rates,
    kmer_codes,
    load_fasta,
    run_count_weighted_kmer_baseline,
    run_dinucleotide_baseline,
    run_kmer_baseline,
    run_rank_fused_kmer_baseline,
    run_replicate_consensus_kmer_baseline,
    run_replicate_support_kmer_baseline,
    run_smoothed_kmer_baseline,
    smooth_kmer_rates,
    write_predictions,
)


def test_dinucleotide_codes_follow_transcriptional_orientation():
    sequence = encode_sequence(b"AACG")

    assert dinucleotide_codes(sequence, 1, 4, "+").tolist() == [0, 1, 6]
    assert dinucleotide_codes(sequence, 0, 3, "-").tolist() == [15, 11, 6]


def test_trinucleotide_codes_follow_transcriptional_orientation():
    sequence = encode_sequence(b"AACGT")

    assert kmer_codes(sequence, 2, 5, "+", k=3).tolist() == [1, 6, 27]
    assert kmer_codes(sequence, 0, 3, "-", k=3).tolist() == [47, 27, 6]


def test_smoothing_backs_off_to_the_suffix_kmer_rate():
    statistics = KmerStatistics(
        totals=np.full(16, 100, dtype=np.int64),
        positives=np.zeros(16, dtype=np.int64),
    )
    parent_rates = np.asarray([0.1, 0.2, 0.3, 0.4])

    rates = smooth_kmer_rates(statistics, parent_rates, alpha=100)

    assert rates[0] == 0.05
    assert rates[5] == 0.1
    assert rates[14] == 0.15


def test_fit_rates_deduplicates_positive_sites_across_replicates(tmp_path):
    template = tmp_path / "template.bed.gz"
    with gzip.open(template, "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")
        output.write("chr1\t0\t3\t.\t0\t-\n")

    replicate1 = tmp_path / "replicate1.bed.gz"
    with gzip.open(replicate1, "wt") as output:
        output.write("chr1\t2\t3\t.\t1\t+\n")
        output.write("chr1\t1\t2\t.\t1\t-\n")

    replicate2 = tmp_path / "replicate2.bed.gz"
    with gzip.open(replicate2, "wt") as output:
        output.write("chr1\t2\t4\t.\t2\t+\n")

    rates = fit_dinucleotide_rates(
        {"chr1": encode_sequence(b"AACG")},
        template,
        [replicate1, replicate2],
    )

    expected = np.zeros(16)
    expected[1] = 1.0
    expected[6] = 0.5
    expected[11] = 1.0
    np.testing.assert_allclose(rates, expected)


def test_fit_signal_rates_pool_replicate_counts_and_expand_intervals(tmp_path):
    template = tmp_path / "template.bed.gz"
    with gzip.open(template, "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")

    replicate1 = tmp_path / "replicate1.bed.gz"
    with gzip.open(replicate1, "wt") as output:
        output.write("chr1\t2\t4\t.\t2\t+\n")

    replicate2 = tmp_path / "replicate2.bed.gz"
    with gzip.open(replicate2, "wt") as output:
        output.write("chr1\t3\t4\t.\t3\t+\n")

    rates = fit_kmer_signal_rates(
        {"chr1": encode_sequence(b"AACG")},
        template,
        [replicate1, replicate2],
        k=2,
    )

    assert rates[1] == 0.4
    assert rates[6] == 1.0


def test_fit_replicate_support_caps_each_replicate_at_one_vote_per_site(tmp_path):
    template = tmp_path / "template.bed.gz"
    with gzip.open(template, "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")

    replicate1 = tmp_path / "replicate1.bed.gz"
    with gzip.open(replicate1, "wt") as output:
        output.write("chr1\t2\t4\t.\t8\t+\n")
        output.write("chr1\t3\t4\t.\t8\t+\n")

    replicate2 = tmp_path / "replicate2.bed.gz"
    with gzip.open(replicate2, "wt") as output:
        output.write("chr1\t3\t4\t.\t50\t+\n")

    rates = fit_kmer_replicate_support_rates(
        {"chr1": encode_sequence(b"AACG")},
        template,
        [replicate1, replicate2],
        k=2,
    )

    assert rates[1] == 0.5
    assert rates[6] == 1.0


def test_fusion_averages_dense_category_ranks():
    occurrence = np.asarray([0.1, 0.2, 0.2, 0.4])
    signal = np.asarray([0.9, 0.1, 0.4, 0.4])

    fused = fuse_kmer_rates(occurrence, signal)

    np.testing.assert_allclose(fused, [0.5, 0.25, 0.5, 0.75])


def test_consensus_averages_occurrence_and_replicate_support_rates():
    occurrence = np.asarray([0.0, 0.2, 0.4])
    replicate_support = np.asarray([0.0, 0.1, 0.5])

    consensus = average_kmer_rates(occurrence, replicate_support)

    np.testing.assert_allclose(consensus, [0.0, 0.15, 0.45])


def test_write_predictions_preserves_template_order_and_format(tmp_path):
    template = tmp_path / "template.bed.gz"
    with gzip.open(template, "wt") as output:
        output.write("chr1\t1\t3\t.\t0\t+\n")
        output.write("chr1\t0\t2\t.\t0\t-\n")

    output_path = tmp_path / "predictions.txt.gz"
    rates = np.arange(16, dtype=np.float64) / 15
    line_count = write_predictions(
        {"chr1": encode_sequence(b"AACG")},
        template,
        rates,
        output_path,
    )

    assert line_count == 4
    assert output_path.read_bytes()[4:8] == b"\x00\x00\x00\x00"
    with gzip.open(output_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n0.06667\n1.00000\n0.73333\n"


def test_load_fasta_reads_wrapped_gzip_sequences(tmp_path):
    fasta = tmp_path / "genome.fa.gz"
    with gzip.open(fasta, "wb") as output:
        output.write(b">chr1 description\nAA\nCG\n>chr2\nTn\n")

    sequences = load_fasta(fasta)

    assert sequences["chr1"].tolist() == [0, 0, 1, 2]
    assert sequences["chr2"].tolist() == [3, 255]


def test_run_baseline_uses_official_nematostella_layout(tmp_path):
    dataset = tmp_path / "jaNemVect1.1"
    participants = dataset / "for_participants"
    genome = dataset / "genome"
    participants.mkdir(parents=True)
    genome.mkdir()

    with gzip.open(genome / "genome.fa.gz", "wb") as output:
        output.write(b">chr1\nAACG\n")
    with gzip.open(participants / "template.train.bed.gz", "wt") as output:
        output.write("chr1\t1\t4\t.\t0\t+\n")
        output.write("chr1\t0\t3\t.\t0\t-\n")
    with gzip.open(participants / "template.test.bed.gz", "wt") as output:
        output.write("chr1\t1\t3\t.\t0\t+\n")
    with gzip.open(participants / "csRNA-r1-train.bed.gz", "wt") as output:
        output.write("chr1\t2\t3\t.\t1\t+\n")
    with gzip.open(participants / "csRNA-r2-train.bed.gz", "wt") as output:
        output.write("chr1\t3\t4\t.\t1\t+\n")

    output_path = tmp_path / "predictions.txt.gz"
    result = run_dinucleotide_baseline(dataset, output_path)

    assert result.line_count == 2
    assert result.rates[1] == 1.0
    assert result.rates[6] == 0.5
    with gzip.open(output_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"

    trinucleotide_path = tmp_path / "trinucleotide.txt.gz"
    trinucleotide = run_kmer_baseline(dataset, trinucleotide_path, k=3)

    assert trinucleotide.line_count == 2
    assert trinucleotide.rates.shape == (64,)
    assert trinucleotide.rates[1] == 1.0
    with gzip.open(trinucleotide_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"

    smoothed_path = tmp_path / "smoothed.txt.gz"
    smoothed = run_smoothed_kmer_baseline(dataset, smoothed_path, k=3, alpha=2)

    assert smoothed.rates.shape == (64,)
    assert smoothed.rates[1] == 1.0
    assert smoothed.rates[6] == 2 / 3
    with gzip.open(smoothed_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"

    count_weighted_path = tmp_path / "count-weighted.txt.gz"
    count_weighted = run_count_weighted_kmer_baseline(
        dataset,
        count_weighted_path,
        k=3,
    )

    assert count_weighted.rates.shape == (64,)
    assert count_weighted.rates.max() == 1.0
    with gzip.open(count_weighted_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"

    fused_path = tmp_path / "rank-fused.txt.gz"
    fused = run_rank_fused_kmer_baseline(dataset, fused_path, k=3)

    assert fused.rates.shape == (64,)
    assert np.all((0 <= fused.rates) & (fused.rates <= 1))
    with gzip.open(fused_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"

    replicate_support_path = tmp_path / "replicate-support.txt.gz"
    replicate_support = run_replicate_support_kmer_baseline(
        dataset,
        replicate_support_path,
        k=3,
    )

    assert replicate_support.rates.shape == (64,)
    with gzip.open(replicate_support_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n0.50000\n"

    replicate_consensus_path = tmp_path / "replicate-consensus.txt.gz"
    replicate_consensus = run_replicate_consensus_kmer_baseline(
        dataset,
        replicate_consensus_path,
        k=3,
    )

    assert replicate_consensus.rates.shape == (64,)
    with gzip.open(replicate_consensus_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n0.75000\n"

    (participants / "csRNA-r1-train.bed.gz").rename(
        participants / "csRNA-Kidney-r1-train.bed.gz"
    )
    (participants / "csRNA-r2-train.bed.gz").rename(
        participants / "csRNA-Kidney-r2-train.bed.gz"
    )
    tissue_named_path = tmp_path / "tissue-named.txt.gz"

    tissue_named = run_kmer_baseline(dataset, tissue_named_path, k=3)

    assert tissue_named.line_count == 2
    with gzip.open(tissue_named_path, "rt") as predictions:
        assert predictions.read() == "0.00000\n1.00000\n"
