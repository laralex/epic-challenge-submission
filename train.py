"""
The work is derived from https://github.com/jzhoulab/puffin, see their LICENSE below

Copyright (c) 2023 The University of Texas Southwestern Medical Center.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted for academic research
use only (subject to the limitations in the disclaimer below) provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following
disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
following disclaimer in the documentation and/or other materials provided with the distribution.

* Neither the name of the copyright holders nor the names of its contributors may be used to endorse or promote
products derived from this software without specific prior written permission.

ANY USE OR REDISTRIBUTION OF THIS SOFTWARE FOR COMMERCIAL PURPOSES, WHETHER IN SOURCE OR BINARY FORM, WITH OR
WITHOUT MODIFICATION, IS EXPRESSLY PROHIBITED; ANY USE OR REDISTRIBUTION BY A FOR-PROFIT ENTITY SHALL COMPRISE USE
OR REDISTRIBUTION FOR COMMERCIAL PURPOSES.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS LICENSE. THIS SOFTWARE, AND ANY
ACCOMPANYING DOCUMENTATION, IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE OR ANY OF ITS ACCOMPANYING DOCUMENTATION, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
"""

import copy
import csv
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from tqdm import tqdm

from common import (BORZOI_HASHES, BORZOI_TARGETS_SHA256, DNABERT_HASHES, PROFILE_RUNS,
                    PROJECT_DIR, SPECIES_ASSEMBLIES, calculate_run_tag, print_error, print_success, print_warning)
from prepare import ASSEMBLIES, check_dataset, find_replicate_paths

K = 6  # Six-base context for the simple sequence baseline.
BASE_COUNT = 4  # A, C, G, and T are the encoded bases; larger codes mean unknown.
UNKNOWN_BASE = 255  # Preserve unknown bases outside the valid four-code alphabet.
BASE_TRANSLATION = bytes.maketrans(bytes(range(BASE_COUNT + 1)), b"ACGTN")  # Unknown bases become N for DNABERT.
FLANK_OFFSETS = tuple(range(-20, -5))  # Upstream sequence context for the baseline.
CHUNK = 32768  # Bound Puffin feature extraction memory.
# Prediction files store probabilities as integer units of 1e-5.
SCORE_SCALE = 100_000
# Keep CNN inference blocks below the memory limit of the smallest supported device.
PROFILE_BLOCK = 15360
MULTISCALE_LENGTH = 8192
MULTISCALE_CROP = 512
MULTISCALE_STRIDE = MULTISCALE_LENGTH - 2 * MULTISCALE_CROP
# DNABERT predicts a central block with one block of context on each side.
DNABERT_BLOCK = 512
DNABERT_TOKEN_LIMIT = 512  # Tokenizer truncation limit of the pretrained model.
DNABERT_HIDDEN = 768  # Hidden width of the pinned DNABERT checkpoint.
PUFFIN_FEATURES = 71  # Fixed width of the Puffin feature tracks used by the probe.

#################################################################################
##### Puffin pretrained model
def fft_conv(x, weight, bias, cache=None):
    length, width = x.shape[-1], weight.shape[-1]
    size = 1 << (length + width - 2).bit_length()
    spectrum = torch.fft.rfft(x, n=size)
    key = (weight.data_ptr(), weight._version, size, weight.device, weight.dtype)
    kernels = cache.get(key) if cache is not None else None
    if kernels is None:
        kernels = torch.fft.rfft(weight.flip(-1), n=size)
        if cache is not None:
            cache[key] = kernels
    result = torch.fft.irfft(torch.einsum("bif,oif->bof", spectrum, kernels), n=size)
    return result[..., width // 2:width // 2 + length] + bias[None, :, None]

class Puffin(nn.Module):
    # Architecture from jzhoulab/puffin at PUFFIN_REVISION.
    def __init__(self):
        super().__init__()
        bases, motifs, similarity = BASE_COUNT, 10, 32
        motif_kernel, inr_kernel, similarity_kernel, output_kernel = 51, 15, 3, 601
        self.conv = nn.Conv1d(bases, motifs, motif_kernel, padding=motif_kernel // 2)
        self.conv_inr = nn.Conv1d(bases, motifs, inr_kernel, padding=inr_kernel // 2)
        self.conv_sim = nn.Conv1d(bases, similarity, similarity_kernel, padding=similarity_kernel // 2)
        self.deconv = nn.Conv1d(2 * motifs, motifs, output_kernel, padding=output_kernel // 2)
        self.deconv_sim = nn.Conv1d(2 * similarity, motifs, output_kernel, padding=output_kernel // 2)
        self.deconv_inr = nn.ConvTranspose1d(2 * motifs, motifs, inr_kernel, padding=inr_kernel // 2)
        self.scaler = nn.Parameter(torch.ones(1))
        self.scaler2 = nn.Parameter(torch.ones(1))
        self._fft_cache = {}

    def forward(self, x):
        pro_cap_outputs = slice(4, 6)  # Select the two PRO_CAP channels used by the frozen detector.
        features = [F.softplus(torch.cat([layer(x), layer(x.flip([1, 2])).flip([2])], 1))
                    for layer in (self.conv, self.conv_sim, self.conv_inr)]
        outputs = []
        cache = self._fft_cache if not torch.is_grad_enabled() else None
        for feature, layer in zip(features[:2], (self.deconv, self.deconv_sim)):
            weight, bias = layer.weight[pro_cap_outputs], layer.bias[pro_cap_outputs]
            outputs.append(fft_conv(feature, weight, bias, cache))
        inr = F.conv_transpose1d(features[2], self.deconv_inr.weight[:, pro_cap_outputs],
                                 self.deconv_inr.bias[pro_cap_outputs], padding=self.deconv_inr.padding[0])
        return F.softplus(outputs[0] + outputs[1] + inr)

def encode_window(sequence, start, stop):
    encoded = np.zeros((1, BASE_COUNT, stop - start), dtype=np.float32)
    left, right = max(0, start), min(len(sequence), stop)
    bases = calculate_plain_bases(sequence[left:right])
    valid = bases < BASE_COUNT
    encoded[0, bases[valid], np.flatnonzero(valid) + left - start] = 1
    return torch.from_numpy(encoded)

@torch.inference_mode()
def predict_chunk(model, sequence, start, stop):
    # Puffin's widest convolution needs 325 bases of context for each output edge.
    halo = 325
    x = encode_window(sequence, start - halo, stop + halo)
    prediction = model(torch.cat([x, x.flip([1, 2])], 0))
    prediction = (prediction[0] + prediction[1].flip([0, 1])) * 0.5
    return prediction[:, halo:-halo].numpy().copy()

@torch.inference_mode()
def puffin_features(model, sequence, start, stop, core=False):
    # Allow the widest Puffin receptive field plus the furthest shifted output track.
    halo, length = 335, stop - start
    prediction_offsets = (-10, -5, -2, -1, 0, 1, 2, 5, 10)
    sequence_offsets = range(-100, 51) if core else (-1, 0, 1)
    x = encode_window(sequence, start - halo, stop + halo)
    x = torch.cat((x, x.flip([1, 2])), 0)
    predictions = model(x)
    predictions = (predictions + predictions.flip([0, 1, 2])) * 0.5
    motifs = torch.cat((F.softplus(model.conv(x)), F.softplus(model.conv_inr(x))), 1)
    missing_window = 651  # Match the 325-base Puffin context on both sides.
    missing = F.avg_pool1d((x.sum(1, keepdim=True) == 0).float(), missing_window,
                           stride=1, padding=missing_window // 2)
    result = []
    for strand in range(2):
        tracks = [torch.log1p(predictions[strand, :, halo + offset:halo + length + offset])
                  for offset in prediction_offsets]
        tracks += [torch.log1p(motifs[strand, :, halo:halo + length]),
                   torch.log1p(motifs[1 - strand].flip(-1)[:, halo:halo + length])]
        tracks += [x[strand, :, halo + offset:halo + length + offset]
                   for offset in sequence_offsets]
        tracks += [missing[strand, :, halo:halo + length]]
        values = torch.cat(tracks, 0).T.numpy()
        result.append(values if strand == 0 else values[::-1])
    return np.stack(result)

def load_puffin(directory):
    path = directory / "puffin.pth"
    model = Puffin().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model

##### Borzoi pretrained model
def load_borzoi(directory):
    os.environ["HF_HOME"] = str(PROJECT_DIR / "data/hf-home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import borzoi_pytorch
    from safetensors.torch import load_file
    targets = Path(borzoi_pytorch.__file__).parent / "precomputed/targets.txt"
    with targets.open() as stream:
        tracks = [row for row in csv.DictReader(stream, delimiter="\t") if row["description"].startswith("CAGE:")]
    indices = tuple([int(row[""]) for row in tracks if row["identifier"].endswith(strand)] for strand in ("+", "-"))
    model = borzoi_pytorch.Borzoi.from_hparams(**json.loads((directory / "config.json").read_text()))
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    return model.requires_grad_(False).eval(), indices

##### DNABERT pretrained model
def load_dnabert(directory):
    os.environ["HF_HOME"] = str(PROJECT_DIR / "data/hf-home")
    os.environ["HF_MODULES_CACHE"] = str(PROJECT_DIR / "data/hf-home/modules")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=True)
    base = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=True)
    return tokenizer, base

#################################################################################

def encode_case_sequence(sequence):
    lookup = np.full(256, 8, dtype=np.uint8)
    for code, bases in enumerate((b"Aa", b"Cc", b"Gg", b"Tt")):
        lookup[bases[0]] = code
        lookup[bases[1]] = code + 4
    return lookup[np.frombuffer(sequence, dtype=np.uint8)]

def calculate_plain_bases(sequence):
    return np.where(sequence < 8, sequence % BASE_COUNT, UNKNOWN_BASE).astype(np.uint8)

def encode_sequence(sequence):
    byte_values = 256  # FASTA input is read as raw bytes before base lookup.
    lookup = np.full(byte_values, UNKNOWN_BASE, dtype=np.uint8)
    for code, bases in enumerate((b"Aa", b"Cc", b"Gg", b"Tt")):
        lookup[np.frombuffer(bases, dtype=np.uint8)] = code
    return lookup[np.frombuffer(sequence, dtype=np.uint8)]

def load_fasta(path, preserve_case=False):
    sequences = {}
    name = None
    chunks = []
    def store_sequence():
        if name is None:
            return
        if name in sequences:
            raise ValueError(f"duplicate FASTA sequence {name!r}")
        sequences[name] = (encode_case_sequence if preserve_case else encode_sequence)(b"".join(chunks))
    with gzip.open(path, "rb") as fasta:
        for line_number, raw_line in enumerate(fasta, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                store_sequence()
                name = line[1:].split(maxsplit=1)[0].decode("ascii")
                if not name:
                    raise ValueError(f"{path}:{line_number}: empty FASTA name")
                chunks = []
            elif name is None:
                raise ValueError(f"{path}:{line_number}: sequence before FASTA header")
            else:
                chunks.append(line)
    store_sequence()
    if not sequences:
        raise ValueError(f"{path}: no FASTA sequences")
    return sequences

def encode_kmers(sequence, start, stop, strand):
    if start < 0 or stop < start or stop > len(sequence):
        raise ValueError(f"invalid interval [{start}, {stop}) for length {len(sequence)}")
    missing = BASE_COUNT**K
    codes = np.full(stop - start, missing, dtype=np.uint16)
    if strand == "+":
        valid_start = max(start, K - 1)
        if valid_start < stop:
            values = np.zeros(stop - valid_start, dtype=np.uint16)
            valid = np.ones(stop - valid_start, dtype=np.bool_)
            window_start = valid_start - K + 1
            for offset in range(K):
                bases = sequence[window_start + offset : stop - K + 1 + offset]
                valid &= bases < BASE_COUNT
                values = values * BASE_COUNT + bases
            target = codes[valid_start - start :]
            target[valid] = values[valid]
        return codes
    if strand == "-":
        valid_stop = min(stop, len(sequence) - K + 1)
        if start < valid_stop:
            values = np.zeros(valid_stop - start, dtype=np.uint16)
            valid = np.ones(valid_stop - start, dtype=np.bool_)
            for offset in range(K - 1, -1, -1):
                bases = sequence[start + offset : valid_stop + offset]
                valid &= bases < BASE_COUNT
                values = values * BASE_COUNT + (BASE_COUNT - 1 - bases)
            target = codes[: valid_stop - start]
            target[valid] = values[valid]
        return codes
    raise ValueError(f"unsupported strand: {strand!r}")

def oriented_bases(sequence, start, stop, strand, offset):
    positions = np.arange(start, stop)
    coordinates = positions + offset if strand == "+" else positions - offset
    codes = np.full(stop - start, UNKNOWN_BASE, dtype=np.uint8)
    valid = (coordinates >= 0) & (coordinates < len(sequence))
    codes[valid] = sequence[coordinates[valid]]
    if strand == "-":
        valid = codes < BASE_COUNT
        codes[valid] = BASE_COUNT - 1 - codes[valid]
    elif strand != "+":
        raise ValueError(f"unsupported strand: {strand!r}")
    return codes

def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()

def read_bed_rows(path):
    bed_fields, strand_field = 6, 5  # BED6 stores strand in its sixth column.
    with open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < bed_fields:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), fields[strand_field]

def read_bed_files(paths):
    for path in paths:
        yield from read_bed_rows(path)

def fit_model(sequences, template_path, positive_paths, dataset_name):
    category_count = BASE_COUNT**K
    pseudocount = 1  # Laplace smoothing keeps unseen k-mers and flanks finite.
    totals = np.zeros(category_count, dtype=np.int64)
    background = np.zeros(BASE_COUNT, dtype=np.int64)
    background_count = sum(1 for _ in read_bed_rows(template_path))

    rows = tqdm(read_bed_rows(template_path), total=background_count,
        desc=f"{dataset_name}: Fitting background", ascii=True)
    for chrom, start, stop, strand in rows:
        try:
            sequence = sequences[chrom]
        except KeyError as error:
            raise ValueError(f"template references unknown sequence {chrom!r}") from error
        codes = encode_kmers(sequence, start, stop, strand)
        totals += np.bincount(codes[codes < category_count], minlength=category_count)
        bases = oriented_bases(sequence, start, stop, strand, 0)
        background += np.bincount(bases[bases < BASE_COUNT], minlength=BASE_COUNT)

    positive_sites = set()
    rows = tqdm(read_bed_files(positive_paths),
                desc=f"{dataset_name}: Collecting positives", ascii=True)
    for chrom, start, stop, strand in rows:
        if stop <= start:
            raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
        positive_sites.update((chrom, position, strand) for position in range(start, stop))
    positives = np.zeros(category_count, dtype=np.int64)
    flank_counts = np.zeros((len(FLANK_OFFSETS), BASE_COUNT), dtype=np.int64)

    rows = tqdm(positive_sites, desc=f"{dataset_name}: Fitting positives", ascii=True)
    for chrom, position, strand in rows:
        try:
            code = int(encode_kmers(sequences[chrom], position, position + 1, strand)[0])
        except KeyError as error:
            raise ValueError(f"positive site references unknown sequence {chrom!r}") from error
        if code < category_count:
            positives[code] += 1
        sequence = sequences[chrom]
        for index, offset in enumerate(FLANK_OFFSETS):
            base = int(oriented_bases(sequence, position, position + 1, strand, offset)[0])
            if base < BASE_COUNT:
                flank_counts[index, base] += 1
    core_scores = np.log((positives + pseudocount) / (positives.sum() + pseudocount * category_count))
    core_scores -= np.log((totals + pseudocount) / (totals.sum() + pseudocount * category_count))
    positive_base_rates = (flank_counts + pseudocount) / (flank_counts.sum(axis=1, keepdims=True)
                                                    + pseudocount * BASE_COUNT)
    background_rates = (background + pseudocount) / (background.sum() + pseudocount * BASE_COUNT)
    return core_scores, np.log(positive_base_rates / background_rates)

def write_predictions(sequences, template_path, core_scores, flank_scores, output_path):
    category_count = BASE_COUNT**K
    chunk_size = 1_000_000  # Bound temporary score arrays while streaming long BED intervals.
    logit_limit = 30  # Sigmoid is effectively saturated beyond this range.
    expected_lines = sum(stop - start for _, start, stop, _ in read_bed_rows(template_path))
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.int32, shape=(expected_lines,))
    with tqdm(total=expected_lines, desc="Predicting", unit="positions", ascii=True) as progress:
        for chrom, start, stop, strand in read_bed_rows(template_path):
            try:
                sequence = sequences[chrom]
            except KeyError as error:
                raise ValueError(f"template references unknown sequence {chrom!r}") from error
            for chunk_start in range(start, stop, chunk_size):
                chunk_stop = min(chunk_start + chunk_size, stop)
                codes = encode_kmers(sequence, chunk_start, chunk_stop, strand)
                scores = np.zeros(chunk_stop - chunk_start, dtype=np.float64)
                valid = codes < category_count
                scores[valid] = core_scores[codes[valid]]
                for index, offset in enumerate(FLANK_OFFSETS):
                    bases = oriented_bases(sequence, chunk_start, chunk_stop, strand, offset)
                    valid = bases < BASE_COUNT
                    scores[valid] += flank_scores[index, bases[valid]]
                probabilities = 1 / (1 + np.exp(-np.clip(scores, -logit_limit, logit_limit)))
                values = np.rint(probabilities * SCORE_SCALE).astype(np.int32)
                output[line_count:line_count + len(values)] = values
                line_count += len(values)
                progress.update(len(values))
    output.flush()
    return line_count

def training_samples(participants, chrom, length, rows, rng, negative_samples=60000, positive_samples=30000,
                     replicate_rows=None):
    signals = []
    for index, path in enumerate(find_replicate_paths(participants)):
        signal = np.zeros((2, length), dtype=np.float64)
        if replicate_rows is None:
            with open_text(path) as stream:
                for line in stream:
                    c, a, b, _, count, strand = line.split()[:6]
                    if c == chrom:
                        signal[int(strand == "-"), int(a):int(b)] += float(count)
        else:
            for a, b, count, strand in replicate_rows[index].get(chrom, ()):
                signal[int(strand == "-"), a:b] += count
        signals.append(signal)
    replicate_values = [np.concatenate([signal[int(s == "-"), a:b] for c, a, b, s in rows]) for signal in signals]
    truth = replicate_values[0] + replicate_values[1]
    indices = np.sort(np.concatenate([rng.choice(v, min(limit, len(v)), replace=False)
        for v, limit in ((np.flatnonzero(truth > 0), len(truth) if positive_samples is None else positive_samples),
                         (np.flatnonzero(truth == 0), negative_samples))]))
    lengths = np.array([b - a for c, a, b, s in rows])
    boundaries = np.concatenate(([0], np.cumsum(lengths)))
    intervals = np.searchsorted(boundaries[1:], indices, side="right")
    positions = np.array([a for c, a, b, s in rows])[intervals] + indices - boundaries[intervals]
    strands = np.array([s == "-" for c, a, b, s in rows], dtype=np.int8)[intervals]
    replicated = (replicate_values[0][indices] > 0) & (replicate_values[1][indices] > 0)
    return positions, strands, truth[indices], replicated

def fit_probe(sequences, participants, model, assembly):
    rows = list(read_bed_rows(participants / "template.train.bed.gz"))
    contigs = PROFILE_RUNS[assembly]["probe_contigs"]
    if not set(contigs) <= {c for c, a, b, s in rows}:
        raise ValueError("missing probe training contigs")
    rng, all_x, all_y = np.random.default_rng(0), [], []
    for chrom in tqdm(contigs, desc=f"{assembly}: Training probe", ascii=True):
        selected = [r for r in rows if r[0] == chrom]
        positions, strands, y, _ = training_samples(participants, chrom, len(sequences[chrom]), selected, rng)
        x = np.empty((len(y), PUFFIN_FEATURES), dtype=np.float32)
        starts = np.unique(positions // CHUNK * CHUNK)
        for start in tqdm(starts, desc=f"{assembly}: {chrom} features", ascii=True, leave=False):
            chosen = (positions >= start) & (positions < start + CHUNK)
            values = puffin_features(model, sequences[chrom], int(start),
                                     min(int(start) + CHUNK, len(sequences[chrom])))
            x[chosen] = values[strands[chosen], positions[chosen] - start]
        all_x.append(x)
        all_y.append(y)
    print(f"{assembly}: Combining probe features...", flush=True)
    x, y = np.concatenate(all_x), np.concatenate(all_y)
    print(f"{assembly}: Probe matrix ready: {len(y):,} samples, {x.shape[1]} features, {x.nbytes / 2**30:.2f} GB.",
          flush=True)
    parameters = dict(learning_rate=0.1, min_samples_leaf=100, max_bins=63, l2_regularization=10,
                      random_state=0, early_stopping=False, verbose=1)
    occurrence = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, class_weight="balanced", **parameters)
    strength = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, **parameters)
    print(f"{assembly}: Fitting occurrence model...", flush=True)
    occurrence.fit(x, y > 0)
    print(f"{assembly}: Fitting strength model on {(y > 0).sum():,} positive samples...", flush=True)
    strength.fit(x[y > 0], np.log1p(y[y > 0]))
    print(f"{assembly}: Probe training complete.", flush=True)
    return occurrence, strength, float(np.log1p(y.max()))

# Profile CNN: bug and dogfish
class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.projection = nn.Conv1d(channels, channels, 1)
    def forward(self, x):
        return x + self.projection(F.gelu(self.conv(F.gelu(x))))

class DilatedProfileCNN(nn.Module):
    def __init__(self):
        super().__init__()
        stem_channels, stem_kernel, dilation_levels = 48, 21, 10
        # Cover the full receptive field of the stem and all dilated blocks.
        self.radius = stem_kernel // 2 + sum(2**power for power in range(dilation_levels))
        self.stem = nn.Conv1d(4, stem_channels, stem_kernel, padding=stem_kernel // 2)
        self.blocks = nn.ModuleList(ResidualDilatedBlock(stem_channels, 2**power) for power in range(dilation_levels))
        self.output = nn.Conv1d(stem_channels, 2, 1)
    def forward(self, x, return_features=False, return_multidepth=False):
        x = self.stem(x)
        intermediate = []
        for index, block in enumerate(self.blocks):
            x = block(x)
            if return_multidepth and index in (2, 5, 8):
                intermediate.append(F.gelu(x))
        features = F.gelu(x)
        logits = self.output(features)
        if return_multidepth:
            return features, logits, torch.cat(intermediate, dim=1)
        return (features, logits) if return_features else logits

class MultiScaleResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.first = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.first_norm = nn.BatchNorm1d(channels)
        self.second = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.second_norm = nn.BatchNorm1d(channels)
    def forward(self, x):
        return F.gelu(x + self.second_norm(self.second(F.gelu(self.first_norm(self.first(x))))))

class MultiScaleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        local_channels = 64
        self.stem = nn.Sequential(nn.Conv1d(6, local_channels, 11, padding=5),
                                  nn.BatchNorm1d(local_channels), nn.GELU())
        self.local = nn.Sequential(MultiScaleResidualBlock(local_channels, 1),
                                   MultiScaleResidualBlock(local_channels, 2))
        self.down = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.up = nn.ModuleList()
        previous = local_channels
        for channels in (96, 128, 160, 192):
            self.down.append(nn.Sequential(nn.Conv1d(previous, channels, 9, stride=4, padding=4),
                                           nn.BatchNorm1d(channels), nn.GELU()))
            self.blocks.append(nn.Sequential(MultiScaleResidualBlock(channels, 1),
                                             MultiScaleResidualBlock(channels, 3)))
            self.up.append(nn.Conv1d(channels, local_channels, 1))
            previous = channels
        self.head = nn.Sequential(nn.Conv1d(local_channels, local_channels, 1), nn.GELU(),
                                  nn.Conv1d(local_channels, 1, 1))
        nn.init.constant_(self.head[-1].bias, -8)
    def forward(self, x):
        length = x.shape[-1]
        local = self.local(self.stem(x))
        fused = local
        hidden = local
        for down, blocks, up in zip(self.down, self.blocks, self.up):
            hidden = blocks(down(hidden))
            fused = fused + F.interpolate(up(hidden), size=length, mode="linear", align_corners=False)
        return self.head(fused).squeeze(1)

def calculate_multiscale_code_table(device):
    table = torch.zeros(9, 6, device=device)
    for base in range(4):
        table[base, base] = table[base + 4, base] = 1
        table[base + 4, 4] = 1
    table[8, 5] = 1
    return table

def reverse_complement_multiscale(encoded):
    return encoded[:, [3, 2, 1, 0, 4, 5], :].flip(-1)

def calculate_multiscale_window(sequence, counts, mask, start, length=MULTISCALE_LENGTH):
    codes = np.full(length, 8, dtype=np.uint8)
    targets = np.zeros((2, length), dtype=np.float32)
    valid = np.zeros((2, length), dtype=np.bool_)
    left, right = max(start, 0), min(start + length, len(sequence))
    if right > left:
        dest = slice(left - start, right - start)
        codes[dest] = sequence[left:right]
        if counts is not None:
            targets[:, dest] = counts[:, left:right]
        if mask is not None:
            valid[:, dest] = mask[:, left:right]
    return codes, targets, valid

def load_checkpoint(path, device):
    if not path.is_file():
        print_warning(f"Missing checkpoint: {path}")
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DilatedProfileCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    print_success(f"Found checkpoint: {path}")
    return model.to(device).eval()

def encode_profile_examples(sequences, chroms, positions, strands, radius):
    width = radius * 2 + 1
    encoded = np.zeros((len(positions), BASE_COUNT, width), dtype=np.float32)
    for index, (chrom, position, reverse) in enumerate(zip(chroms, positions, strands)):
        sequence = sequences[str(chrom)]
        start, stop = int(position) - radius, int(position) + radius + 1
        left, right = max(0, start), min(len(sequence), stop)
        bases = calculate_plain_bases(sequence[left:right])
        valid = bases < BASE_COUNT
        encoded[index, bases[valid], np.flatnonzero(valid) + left - start] = 1
        if reverse:
            encoded[index] = encoded[index, ::-1, ::-1]
    return encoded

def calculate_profile_loss(outputs, counts, replicated, max_log):
    center = outputs.shape[-1] // 2
    logits, strength = outputs[:, 0, center], outputs[:, 1, center]
    positive = counts > 0
    weights = torch.ones_like(counts)
    replicate_bonus = 2  # Sites seen in both replicates receive three times the occurrence weight.
    weights[positive] = 1 + replicate_bonus * replicated[positive].float()
    occurrence = (F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none") * weights).mean()
    if not positive.any():
        return occurrence
    target = torch.log1p(counts[positive]) / max_log
    strength_weight = 0.5  # Keep occurrence as the primary training objective.
    return occurrence + strength_weight * F.smooth_l1_loss(torch.sigmoid(strength[positive]), target)

def calculate_checkpoint_recipe(name):
    assembly = next(a for a, run in PROFILE_RUNS.items() if name in run.values())
    assemblies = tuple(PROFILE_RUNS) if name == PROFILE_RUNS["sSquSuc5.hap2"]["dnabert"] else (assembly,)
    train = {}
    for a in assemblies:
        participants = PROJECT_DIR / "data/extracted" / a / "for_participants"
        train[a] = list(dict.fromkeys(row[0] for row in read_bed_rows(participants / "template.train.bed.gz")))
        test = {row[0] for row in read_bed_rows(participants / "template.test.bed.gz")}
        if not train[a] or set(train[a]) & test:
            raise ValueError("training and test contigs overlap or training is empty")
    recipe = {"version": PROFILE_RUNS[assembly]["version"], "checkpoint": name, "seed": 0, "epochs": 1,
              "train": train}
    if name == PROFILE_RUNS[assembly].get("multiscale"):
        recipe.update(batch_size=4, length=MULTISCALE_LENGTH, crop=MULTISCALE_CROP,
                      minimum_steps=(64000 if assembly in ("Ofas_2.0", "sSquSuc5.hap2") else
                                     24000 if assembly == "ilPloInte3.2" else 12000),
                      learning_rate=0.002, weight_decay=0.01)
    elif name == PROFILE_RUNS[assembly].get("dnabert"):
        # Divide the shared sample budget across all training contigs; cap small assemblies at 500 per contig.
        oyster_sample_budget = 1500
        other_sample_budget = 3000
        max_samples_per_contig = 500
        min_samples_per_contig = 1
        samples = {}
        for a in assemblies:
            sample_budget = oyster_sample_budget if a == "cgigas_uk_roslin_v1" else other_sample_budget
            samples[a] = min(max_samples_per_contig, max(min_samples_per_contig, sample_budget // len(train[a])))
        recipe.update(positives=samples, negatives=samples, batch_size=8, window=1025,
                      encoder_learning_rate=0.00001, head_learning_rate=0.001, weight_decay=0.01,
                      pretrained=DNABERT_HASHES)
    else:
        moth_run = PROFILE_RUNS["ilPloInte3.2"]
        strength = name == moth_run.get("strength")
        # These equivalent-contig budgets limit training time across differently sized species.
        contig_budgets = {"ASM119413v2": 12, "Ofas_2.0": 36, "ilPloInte3.2": 21, "sSquSuc5.hap2": 6}
        fallback_contig_budget = 6
        budget = (fallback_contig_budget if name == moth_run.get("fallback")
                  else contig_budgets[assembly])
        count = len(train[assembly])
        positive_samples_per_contig = 30000
        negative_samples_per_contig = 120000
        min_samples_per_contig = 1
        recipe.update(positives=None if assembly == "ilPloInte3.2" else min(positive_samples_per_contig,
                      max(min_samples_per_contig, positive_samples_per_contig * budget // count)),
                      negatives=0 if strength else min(negative_samples_per_contig,
                      max(min_samples_per_contig, negative_samples_per_contig * budget // count)), batch_size=128,
                      learning_rate=0.00003 if strength else 0.0003, weight_decay=0.0001,
                      flank_mask=assembly in ("ASM119413v2", "Ofas_2.0"), strength_rank=strength)
        if strength:
            recipe["parent"] = verify_checkpoint(PROJECT_DIR / "data/checkpoints" / moth_run["cnn"])
    return recipe

def verify_checkpoint(path):
    if not path.is_file():
        raise ValueError(f"missing trained checkpoint: {path}")
    return path.name

def save_checkpoint(path, model, recipe):
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = {"recipe": recipe, "torch": str(torch.__version__)}
    if len(recipe["train"]) == 1:
        identity["train"] = next(iter(recipe["train"].values()))
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as temporary:
        temporary_path = Path(temporary) / "model.pt"
        torch.save({"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    "identity": identity}, temporary_path)
        metadata = Path(temporary) / "model.json"
        metadata.write_text(json.dumps({"recipe": recipe}, sort_keys=True))
        metadata.replace(path.with_suffix(".json"))
        temporary_path.replace(path)

def calculate_multiscale_device(length=MULTISCALE_LENGTH):
    if not torch.backends.mps.is_available():
        return "cuda" if torch.cuda.is_available() else "cpu"
    times = {}
    for device in ("cpu", "mps"):
        model = MultiScaleCNN().to(device).eval()
        x = torch.zeros(4, 6, length, device=device)
        with torch.inference_mode():
            for _ in range(2):
                model(x)
            if device == "mps":
                torch.mps.synchronize()
            started = time.perf_counter()
            model(x)
            if device == "mps":
                torch.mps.synchronize()
        times[device] = time.perf_counter() - started
        del model, x
        if device == "mps":
            torch.mps.empty_cache()
    return min(times, key=times.get)

def calculate_multiscale_device_drift(model, table, sequence, length=MULTISCALE_LENGTH):
    codes, _, _ = calculate_multiscale_window(sequence, None, None, 0, length)
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    cpu_x = calculate_multiscale_code_table("cpu")[torch.from_numpy(codes).long()].T[None]
    x = table[torch.from_numpy(codes).to(next(model.parameters()).device).long()].T[None]
    with torch.inference_mode():
        cpu = cpu_model(torch.cat((cpu_x, reverse_complement_multiscale(cpu_x))))
        accelerated = model(torch.cat((x, reverse_complement_multiscale(x))))
    return float((cpu - accelerated.float().cpu()).abs().max())

def calculate_multiscale_training_blocks(rows, sequences, masks, stride=MULTISCALE_STRIDE):
    blocks = {}
    for chrom, start, stop, strand in rows:
        if chrom not in sequences or strand not in ("+", "-") or not 0 <= start < stop <= len(sequences[chrom]):
            raise ValueError("invalid multiscale training interval")
        for position in range(start // stride * stride, stop, stride):
            if masks[chrom][:, position:position + stride].any():
                blocks[chrom, position] = None
    return list(blocks)

def collect_multiscale_training_data(sequences, participants):
    rows = list(read_bed_rows(participants / "template.train.bed.gz"))
    contigs = list(dict.fromkeys(chrom for chrom, _, _, _ in rows))
    counts = {chrom: np.zeros((2, len(sequences[chrom])), dtype=np.float32) for chrom in contigs}
    masks = {chrom: np.zeros((2, len(sequences[chrom])), dtype=np.bool_) for chrom in contigs}
    for chrom, start, stop, strand in rows:
        masks[chrom][int(strand == "-"), start:stop] = True
    for path in find_replicate_paths(participants):
        with open_text(path) as stream:
            for line in stream:
                chrom, start, stop, _, count, strand = line.split()[:6]
                if chrom in counts:
                    counts[chrom][int(strand == "-"), int(start):int(stop)] += float(count)
    blocks = calculate_multiscale_training_blocks(rows, sequences, masks)
    positives = [(chrom, int(position)) for chrom in contigs
                 for position in np.flatnonzero(((counts[chrom] > 0) & masks[chrom]).any(axis=0))]
    if not blocks or not positives:
        raise ValueError("multiscale training needs labeled intervals and positive sites")
    return counts, masks, blocks, positives

def calculate_multiscale_loss(log_rate, counts, mask):
    rate = log_rate.float().clamp(-20, 15)
    valid = mask.float()
    return ((torch.exp(rate) - counts.float() * rate) * valid).sum() / valid.sum().clamp_min(1)

def train_multiscale_checkpoint(path, sequences, participants, device):
    recipe = calculate_checkpoint_recipe(path.name)
    counts, masks, blocks, positives = collect_multiscale_training_data(sequences, participants)
    rng = np.random.default_rng(recipe["seed"])
    rng.shuffle(blocks)
    recipe["steps"] = max(recipe["minimum_steps"], (len(blocks) + 1) // 2)
    recipe["device"] = str(device)
    torch.manual_seed(recipe["seed"])
    model = MultiScaleCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=recipe["learning_rate"],
                                                    total_steps=recipe["steps"], pct_start=0.05)
    resume = path.with_suffix(".resume.pt")
    completed = 0
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError("multiscale resume recipe differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = json.loads(saved["rng_state"])
        completed = saved["completed"]
    table = calculate_multiscale_code_table(device)
    model.train()
    for step in tqdm(range(completed, recipe["steps"]), desc=f"{path.stem}", ascii=True):
        selected = [blocks[(step * 2 + index) % len(blocks)] for index in range(2)]
        selected += [(chrom, max(0, position - MULTISCALE_STRIDE // 2))
                     for chrom, position in (positives[rng.integers(len(positives))] for _ in range(2))]
        batch = [calculate_multiscale_window(sequences[chrom], counts[chrom], masks[chrom], start - MULTISCALE_CROP)
                 for chrom, start in selected]
        codes, targets, valid = (np.stack([item[index] for item in batch]) for index in range(3))
        x = table[torch.from_numpy(codes).to(device).long()].permute(0, 2, 1)
        y = torch.from_numpy(targets).to(device)
        mask = torch.from_numpy(valid).to(device)
        plus = model(x)[:, MULTISCALE_CROP:-MULTISCALE_CROP]
        minus = model(reverse_complement_multiscale(x)).flip(-1)[:, MULTISCALE_CROP:-MULTISCALE_CROP]
        loss = (calculate_multiscale_loss(plus, y[:, 0, MULTISCALE_CROP:-MULTISCALE_CROP],
                                          mask[:, 0, MULTISCALE_CROP:-MULTISCALE_CROP]) +
                calculate_multiscale_loss(minus, y[:, 1, MULTISCALE_CROP:-MULTISCALE_CROP],
                                          mask[:, 1, MULTISCALE_CROP:-MULTISCALE_CROP])) * 0.5
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite multiscale training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 500 == 0:
            temporary = resume.with_suffix(".partial.pt")
            torch.save({"recipe": recipe, "completed": step + 1, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng_state": json.dumps(rng.bit_generator.state)}, temporary)
            temporary.replace(resume)
    save_checkpoint(path, model, recipe)
    resume.unlink(missing_ok=True)

def collect_training_samples(sequences, participants, contigs, positives, negatives):
    rows_by_chrom = {}
    for row in read_bed_rows(participants / "template.train.bed.gz"):
        rows_by_chrom.setdefault(row[0], []).append(row)
    test = {row[0] for row in read_bed_rows(participants / "template.test.bed.gz")}
    if set(rows_by_chrom) & test:
        raise ValueError("training and test contigs overlap")
    if not contigs or not set(contigs) <= rows_by_chrom.keys() or not set(contigs) <= sequences.keys():
        raise ValueError("missing recipe training contigs")
    replicate_rows = []
    for replicate in find_replicate_paths(participants):
        by_chrom = {}
        with open_text(replicate) as stream:
            for line in stream:
                chrom, a, b, _, count, strand = line.split()[:6]
                if chrom in contigs:
                    by_chrom.setdefault(chrom, []).append((int(a), int(b), float(count), strand))
        replicate_rows.append(by_chrom)
    rng = np.random.default_rng(0)
    chroms, positions, strands, counts, replicated = [], [], [], [], []
    for chrom in tqdm(contigs, desc="Collecting training examples", ascii=True):
        position, strand, count, shared = training_samples(
            participants, chrom, len(sequences[chrom]), rows_by_chrom[chrom], rng, negatives, positives, replicate_rows
        )
        chroms.append(np.repeat(chrom, len(count)))
        positions.append(position)
        strands.append(strand)
        counts.append(count.astype(np.float32))
        replicated.append(shared)
    result = tuple(map(np.concatenate, (chroms, positions, strands, counts, replicated)))
    if not len(result[3]) or not (result[3] > 0).any():
        raise ValueError("no positive training examples")
    return result

def calculate_moth_tree_recipe(participants):
    template = participants / "template.train.bed.gz"
    contigs = list(dict.fromkeys(chrom for chrom, _, _, _ in read_bed_rows(template)))
    test = {chrom for chrom, _, _, _ in read_bed_rows(participants / "template.test.bed.gz")}
    if not contigs or set(contigs) & test:
        raise ValueError("moth tree training overlaps test or is empty")
    sources = [template, *find_replicate_paths(participants)]
    checksums = {}
    for source in sources:
        with source.open("rb") as stream:
            checksums[source.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    backbone = verify_checkpoint(PROJECT_DIR / "data/checkpoints" / PROFILE_RUNS["ilPloInte3.2"]["cnn"])
    return {"version": PROFILE_RUNS["ilPloInte3.2"]["version"], "train": contigs, "sources": checksums,
            "backbone": backbone,
            "target": "all-positive pooled log1p count", "features": "48 final CNN plus 2 raw logits plus 144 intermediate CNN",
            "tree": {"n_estimators": 128, "min_samples_leaf": 25, "max_features": 0.5,
                     "n_jobs": 4, "random_state": 0},
            "feature_version": 2}

def train_moth_tree(path, sequences, participants, device):
    recipe = calculate_moth_tree_recipe(participants)
    if path.is_file():
        verify_checkpoint(path)
        return
    model = load_checkpoint(path.with_name(PROFILE_RUNS["ilPloInte3.2"]["cnn"]), device)
    cache = path.with_suffix(".features")
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "identity.json"
    identity = {"recipe": recipe, "device": str(device)}
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise ValueError("moth tree feature cache differs")
    stamp.write_text(json.dumps(identity, sort_keys=True))
    chroms, positions, strands, counts, _ = collect_training_samples(
        sequences, participants, recipe["train"], positives=None, negatives=0)
    feature_count = 194  # Final 48 CNN channels, two raw logits, and 144 intermediate channels.
    matrices = []
    for chrom in tqdm(recipe["train"], desc="Moth: Count-tree features", ascii=True):
        selected = np.flatnonzero(chroms == chrom)
        p, s = positions[selected], strands[selected]
        saved = cache / f"{chrom}.npz"
        checksum = saved.with_suffix(".sha256")
        if saved.exists() and checksum.exists():
            verify_file(saved, checksum.read_text())
            with np.load(saved, allow_pickle=False) as values:
                x = values["x"]
                if not np.array_equal(values["counts"], counts[selected]):
                    raise ValueError(f"moth tree cached labels differ: {chrom}")
        else:
            x = np.empty((len(selected), feature_count), dtype=np.float32)
            order = np.argsort(p)
            sorted_positions = p[order]
            for start in np.unique(sorted_positions // PROFILE_BLOCK * PROFILE_BLOCK):
                chosen = order[np.searchsorted(sorted_positions, start):
                               np.searchsorted(sorted_positions, start + PROFILE_BLOCK)]
                _, local, raw, intermediate = calculate_profile_scores(
                    model, sequences[chrom], int(start), min(int(start) + PROFILE_BLOCK, len(sequences[chrom])),
                    return_multidepth=True)
                x[chosen] = np.column_stack((local[s[chosen], p[chosen] - start],
                                             raw[s[chosen], p[chosen] - start],
                                             intermediate[s[chosen], p[chosen] - start]))
                if str(device) == "mps":
                    torch.mps.empty_cache()
            partial = cache / f"{chrom}.partial.npz"
            np.savez(partial, x=x, counts=counts[selected])
            partial.replace(saved)
            with saved.open("rb") as stream:
                checksum.write_text(hashlib.file_digest(stream, "sha256").hexdigest())
        matrices.append(x)
    x = np.concatenate(matrices)
    y = np.log1p(counts) / np.log1p(counts.max())
    tree = ExtraTreesRegressor(**recipe["tree"])
    tree.fit(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.joblib")
    joblib.dump(tree, partial)
    path.with_suffix(".json").write_text(json.dumps({"recipe": recipe, "positive_sites": len(counts),
                                                    "device": str(device)},
                                                   sort_keys=True))
    partial.replace(path)

def mask_flanks(encoded, step):
    width = encoded.shape[-1]
    protected_center = 129  # Keep the signal neighborhood visible while masking distant context.
    masked_width = 512
    mask_probability = 0.5
    flank = (width - protected_center) // 2
    rng = np.random.default_rng([0, step])
    selected = np.flatnonzero(rng.random(len(encoded)) < mask_probability)
    starts = rng.integers(0, flank - masked_width + 1, len(selected))
    right = rng.integers(0, 2, len(selected)).astype(bool)
    starts = np.where(right, width - masked_width - starts, starts)
    for index, start in zip(selected, starts):
        encoded[index, :, start:start + masked_width] = 0

def calculate_strength_targets(chroms, counts):
    from scipy.stats import rankdata
    targets = np.empty(len(counts), dtype=np.float32)
    groups = np.empty(len(counts), dtype=np.int64)
    for group, chrom in enumerate(np.unique(chroms)):
        selected = chroms == chrom
        targets[selected] = rankdata(counts[selected], method="average") / selected.sum()
        groups[selected] = group
    return targets, groups

def calculate_strength_loss(predictions, targets, groups):
    magnitude = F.smooth_l1_loss(torch.sigmoid(predictions), targets)
    differences = targets[:, None] - targets[None, :]
    selected = (groups[:, None] == groups[None, :]) & (differences != 0)
    if not selected.any():
        return magnitude
    predicted = predictions[:, None] - predictions[None, :]
    return magnitude + F.softplus(-differences.sign()[selected] * predicted[selected]).mean()

def train_checkpoint(path, sequences, participants, device, species="Moth"):
    if any(path.name in run.values() for run in PROFILE_RUNS.values()):
        recipe = calculate_checkpoint_recipe(path.name)
    else:
        contigs = list(dict.fromkeys(row[0] for row in read_bed_rows(participants / "template.train.bed.gz")))
        negative_sample_budget = 720000  # Bound a locally trained occurrence run across all contigs.
        recipe = {"train": {species: contigs}, "positives": None,
                  "negatives": max(1, negative_sample_budget // max(1, len(contigs))),
                  "strength_rank": False, "flank_mask": False, "batch_size": 128,
                  "learning_rate": 0.0003, "weight_decay": 0.0001}
    contigs = next(iter(recipe["train"].values()))
    chroms, positions, strands, counts, replicated = collect_training_samples(
        sequences, participants, contigs, recipe["positives"], recipe["negatives"]
    )
    max_log = float(np.log1p(counts.max()))
    torch.manual_seed(0)
    if recipe["strength_rank"]:
        parent = path.with_name(PROFILE_RUNS["ilPloInte3.2"]["cnn"])
        verify_checkpoint(parent)
        model = load_checkpoint(parent, device)
        targets, groups = calculate_strength_targets(chroms, counts)
    else:
        model = DilatedProfileCNN().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    permutation = np.random.default_rng(0).permutation(len(counts))
    batch_size = recipe["batch_size"]
    log_interval = 250  # Avoid logging every small training batch.
    for step, start in enumerate(tqdm(range(0, len(counts), batch_size), desc=f"{species}: {path.stem}", ascii=True)):
        indices = permutation[start:start + batch_size]
        encoded = encode_profile_examples(sequences, chroms[indices], positions[indices],
                                          strands[indices], model.radius)
        if recipe["flank_mask"]:
            mask_flanks(encoded, step + 1)
        raw = model(torch.from_numpy(encoded).to(device))
        if recipe["strength_rank"]:
            loss = calculate_strength_loss(raw[:, 1, model.radius], torch.from_numpy(targets[indices]).to(device),
                                           torch.from_numpy(groups[indices]).to(device))
        else:
            loss = calculate_profile_loss(raw, torch.from_numpy(counts[indices]).to(device),
                                          torch.from_numpy(replicated[indices]).to(device), max_log)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite profile training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % log_interval == 0:
            tqdm.write(f"{species}: step {step}, loss {float(loss.detach().cpu()):.6f}")
    save_checkpoint(path, model, recipe)

@torch.inference_mode()
def predict_moth(model, sequence, start, stop):
    return np.rint(calculate_profile_scores(model, sequence, start, stop)[0] * SCORE_SCALE).astype(np.int32)

@torch.inference_mode()
def calculate_profile_scores(model, sequence, start, stop, strength_model=None, return_features=False,
                             return_multidepth=False):
    radius = model.radius
    encoded = np.zeros((1, BASE_COUNT, stop - start + 2 * radius), dtype=np.float32)
    left, right = max(0, start - radius), min(len(sequence), stop + radius)
    bases = calculate_plain_bases(sequence[left:right])
    valid = bases < BASE_COUNT
    encoded[0, bases[valid], np.flatnonzero(valid) + left - (start - radius)] = 1
    x = torch.from_numpy(encoded).to(next(model.parameters()).device)
    x = torch.cat((x, x.flip([1, 2])), 0)
    if return_features or return_multidepth:
        if return_multidepth:
            hidden, logits, intermediate = model(x, return_multidepth=True)
        else:
            hidden, logits = model(x, return_features=True)
        local = hidden[:, :, radius:radius + stop - start].transpose(1, 2).cpu().numpy()
        raw_features = logits[:, :, radius:radius + stop - start].transpose(1, 2).cpu().numpy()
        local, raw_features = [np.stack((values[0], values[1, ::-1])) for values in (local, raw_features)]
        if return_multidepth:
            intermediate = intermediate[:, :, radius:radius + stop - start].transpose(1, 2).cpu().numpy()
            intermediate = np.stack((intermediate[0], intermediate[1, ::-1]))
        raw = logits[:, :, radius:radius + stop - start]
    else:
        raw = model(x)[:, :, radius:radius + stop - start]
    strength = raw if strength_model is None else strength_model(x)[:, :, radius:radius + stop - start]
    occurrence = torch.sigmoid(raw[:, 0])
    scores = torch.stack((occurrence, occurrence * torch.sigmoid(strength[:, 1]))).cpu().numpy()
    scores[:, 1] = scores[:, 1, ::-1]
    if return_multidepth:
        return scores, local, raw_features, intermediate
    return (scores, local, raw_features) if return_features else scores

# Cached file verification
def verify_file(path, checksum):
    if not path.is_file():
        raise ValueError(f"missing cached file: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != checksum:
        raise ValueError(f"cached file checksum mismatch: {path}")

def calculate_cage_activity(forward, reverse):
    values = (forward + reverse[::-1, :, ::-1]) * 0.5
    if values.ndim != 3 or values.shape[0] != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("invalid CAGE strand/assay/bin predictions")
    return -np.expm1(-np.log1p(values).mean(axis=1, dtype=np.float64))

@torch.inference_mode()
def predict_cage(model, indices, sequence, start, stop, cache):
    cache.mkdir(parents=True, exist_ok=True)
    scores = np.empty((2, stop - start), dtype=np.float64)
    device = next(model.parameters()).device
    output_span = 196608  # Borzoi emits 6144 bins at 32 bases per bin.
    input_span = 524288
    left_context = 163840
    bin_width = 32
    output_bins = output_span // bin_width
    for a in range(start // output_span * output_span, stop, output_span):
        index = a // output_span
        path = cache / f"{index // 10 * 10}-{index // 10 * 10 + 9}.npy"
        group = np.load(path, allow_pickle=False) if path.exists() else np.full((10, 2, output_bins), np.nan)
        if group.shape != (10, 2, output_bins):
            raise ValueError(f"invalid CAGE prediction cache: {path}")
        slot = index % 10
        old = cache / f"{a}.npy"
        if np.isfinite(group[slot]).all():
            activity = group[slot]
        elif old.exists():
            activity = np.load(old, allow_pickle=False)
        else:
            left = a - left_context
            encoded = np.zeros((1, BASE_COUNT, input_span), dtype=np.float32)
            lo, hi = max(0, left), min(len(sequence), left + input_span)
            bases = calculate_plain_bases(sequence[lo:hi])
            valid = bases < BASE_COUNT
            encoded[0, bases[valid], np.flatnonzero(valid) + lo - left] = 1
            x = torch.from_numpy(encoded).to(device)
            forward = model(x)[0, indices[0] + indices[1]].cpu().numpy().reshape(2, len(indices[0]), output_bins)
            reverse = model(x.flip([1, 2]))[0, indices[0] + indices[1]].cpu().numpy().reshape(forward.shape)
            activity = calculate_cage_activity(forward, reverse)
        if not np.isfinite(group[slot]).all():
            if activity.shape != (2, output_bins):
                raise ValueError(f"invalid CAGE prediction cache: {old}")
            group[slot] = activity
            partial = path.with_suffix(".partial.npy")
            np.save(partial, group, allow_pickle=False)
            partial.replace(path)
        old.unlink(missing_ok=True)
        old.with_suffix(".sha256").unlink(missing_ok=True)
        lo, hi = max(start, a), min(stop, a + output_span)
        scores[:, lo - start:hi - start] = activity[:, np.arange(lo - a, hi - a) // bin_width]
    return scores

def calculate_dnabert_records(tokenizer, sequences, samples):
    chroms, positions, strands = samples[:3]
    records = []
    context_radii = (512, 254)  # Shorter fallback keeps the center token when full context exceeds 512 tokens.
    for chrom, position, reverse in zip(chroms, positions, strands):
        sequence = sequences[str(chrom)]
        for radius in context_radii:
            start, stop = int(position) - radius, int(position) + radius + 1
            left, right = max(0, start), min(len(sequence), stop)
            bases = np.minimum(calculate_plain_bases(sequence[left:right]), BASE_COUNT)
            bases = bases.tobytes().translate(BASE_TRANSLATION)
            text = "N" * (left - start) + bases.decode() + "N" * (stop - right)
            if reverse:
                text = text.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
            tokens = tokenizer(text, truncation=True, max_length=DNABERT_TOKEN_LIMIT, return_offsets_mapping=True)
            center = next((i for i, (a, b) in enumerate(tokens.pop("offset_mapping")) if a <= radius < b), -1)
            if center >= 0:
                records.append((tokens, center))
                break
        else:
            raise ValueError("tokenizer truncated a sampled center after short-context fallback")
    return records

def train_dnabert_checkpoint(path, assembly, sequences, device):
    recipe = calculate_checkpoint_recipe(path.name)
    torch.manual_seed(0)
    directory = PROJECT_DIR / "data/pretrained/dnabert2-7bce263"
    if len(recipe["train"]) > 1:
        # The shared reference run initialized one evaluation CNN per species before loading DNABERT.
        for _ in recipe["train"]:
            DilatedProfileCNN()
    tokenizer, base = load_dnabert(directory)
    records, samples = {}, {}
    for name, contigs in recipe["train"].items():
        dataset = get_dataset(PROJECT_DIR / "data", name)
        genome = sequences if name == assembly else load_fasta(dataset / "genome/genome.fa.gz")
        samples[name] = collect_training_samples(genome, dataset / "for_participants", contigs,
                                                 recipe["positives"][name], recipe["negatives"][name])
        records[name] = calculate_dnabert_records(tokenizer, genome, samples[name])
        del genome
    model = nn.Module()
    model.add_module("base", base)
    shared = len(recipe["train"]) > 1
    if shared:
        model.add_module("heads", nn.ModuleDict({a.replace(".", "_"): nn.Linear(DNABERT_HIDDEN, 2) for a in samples}))
        heads = model.heads
    else:
        model.add_module("head", nn.Linear(DNABERT_HIDDEN, 2))
        heads = {assembly.replace(".", "_"): model.head}
    model.to(device).train()
    parameters = model.heads.parameters() if shared else model.head.parameters()
    optimizer = torch.optim.AdamW([{"params": model.base.parameters(), "lr": recipe["encoder_learning_rate"]},
                                   {"params": parameters, "lr": recipe["head_learning_rate"]}],
                                  weight_decay=recipe["weight_decay"])
    rng = np.random.default_rng(0)
    orders = {a: rng.permutation(len(sample[3])) for a, sample in samples.items()}
    max_log = {a: float(np.log1p(sample[3].max())) for a, sample in samples.items()}
    batch = recipe["batch_size"]
    total = sum((len(order) + batch - 1) // batch for order in orders.values())
    log_interval = 100  # Limit progress output during long shared-model training.
    with tqdm(total=total, desc=f"Training {path.stem}", ascii=True) as progress:
        for begin in range(0, max(map(len, orders.values())), batch):
            for name, order in orders.items():
                indices = order[begin:begin + batch]
                if not len(indices):
                    continue
                tokens = tokenizer.pad([records[name][i][0] for i in indices], return_tensors="pt").to(device)
                centers = torch.tensor([records[name][i][1] for i in indices], device=device)
                hidden = model.base(**tokens)[0]
                raw = heads[name.replace(".", "_")](hidden[torch.arange(len(indices), device=device), centers])
                counts, replicated = samples[name][3:5]
                loss = calculate_profile_loss(raw[:, :, None], torch.from_numpy(counts[indices]).to(device),
                                              torch.from_numpy(replicated[indices]).to(device), max_log[name])
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite DNABERT training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                progress.update(1)
                if progress.n % log_interval == 1 or progress.n == total:
                    tqdm.write(f"{path.stem}: step {progress.n}, loss {float(loss.detach().cpu()):.6f}")
    save_checkpoint(path, model, recipe)

def prepare_checkpoints(run, assembly, sequences, participants, device):
    for key in ("cnn", "strength", "fallback", "dnabert", "multiscale"):
        if key not in run:
            continue
        path = PROJECT_DIR / "data/checkpoints" / run[key]
        if not path.is_file():
            print(f"Training missing {path.name} on {device}...", flush=True)
            torch.set_num_threads(4)
            if key == "multiscale":
                train_multiscale_checkpoint(path, sequences, participants, device)
            elif key == "dnabert":
                train_dnabert_checkpoint(path, assembly, sequences, device)
            else:
                train_checkpoint(path, sequences, participants, device, run["species"].title())
        verify_checkpoint(path)
    if "tree" in run:
        path = PROJECT_DIR / "data/checkpoints" / run["tree"]
        if not path.is_file():
            print(f"Training missing {path.name} on {device}...", flush=True)
            train_moth_tree(path, sequences, participants, device)
        verify_checkpoint(path)

def load_fusion(run, assembly, device):
    data = PROJECT_DIR / "data"
    for key in ("cnn", "dnabert", "strength", "fallback"):
        if key in run:
            verify_checkpoint(data / "checkpoints" / run[key])
    tokenizer, base = load_dnabert(data / "pretrained/dnabert2-7bce263")
    saved = torch.load(data / "checkpoints" / run["dnabert"], map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    base.load_state_dict({k.removeprefix("base."): v for k, v in state.items() if k.startswith("base.")})
    prefix = "head." if run["species"] == "moth" else f'heads.{assembly.replace(".", "_")}.'
    head = nn.Linear(DNABERT_HIDDEN, 2)
    head.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    print_success(f'Found checkpoint: {data / "checkpoints" / run["dnabert"]}')
    models = {"bert": SimpleNamespace(base=base.to(device).eval(), head=head.to(device).eval()),
              "tokenizer": tokenizer}
    for key in ("cnn", "strength", "fallback"):
        if key in run:
            models[key] = load_checkpoint(data / "checkpoints" / run[key], device)
    if "tree" in run:
        verify_checkpoint(data / "checkpoints" / run["tree"])
        models["tree"] = joblib.load(data / "checkpoints" / run["tree"])
    if run["species"] == "dogfish":
        models["puffin"] = load_puffin(data / "pretrained")
    return models

@torch.inference_mode()
def predict_dnabert(model, tokenizer, sequence, start, stop, device):
    dense = np.full((2, 2, stop - start), np.nan, dtype=np.float32)
    batch_size = 8  # Bound DNABERT activation memory during dense inference.
    blocks = [(strand, a, min(a + DNABERT_BLOCK, len(sequence))) for strand in (0, 1)
              for a in range(start // DNABERT_BLOCK * DNABERT_BLOCK, stop, DNABERT_BLOCK)]
    for begin in range(0, len(blocks), batch_size):
        batch = blocks[begin:begin + batch_size]
        windows = []
        for strand, a, b in batch:
            left, right = max(0, a - DNABERT_BLOCK), min(len(sequence), b + DNABERT_BLOCK)
            bases = np.minimum(calculate_plain_bases(sequence[left:right]), BASE_COUNT)
            bases = bases.tobytes().translate(BASE_TRANSLATION)
            text = "N" * (left - a + DNABERT_BLOCK) + bases.decode() + "N" * (b + DNABERT_BLOCK - right)
            windows.append(text.translate(str.maketrans("ACGTN", "TGCAN"))[::-1] if strand else text)
        tokens = tokenizer(windows, padding="max_length", truncation=True, max_length=DNABERT_TOKEN_LIMIT,
                           return_offsets_mapping=True, return_tensors="pt")
        offsets = tokens.pop("offset_mapping").tolist()
        values = torch.sigmoid(model.head(model.base(**tokens.to(device))[0])).cpu().numpy()
        for index, (strand, a, b) in enumerate(batch):
            scores = np.full((2, b - a), np.nan, dtype=np.float32)
            for (left, right), value in zip(offsets[index], values[index]):
                lo, hi = max(left, DNABERT_BLOCK), min(right, DNABERT_BLOCK + b - a)
                if lo < hi:
                    scores[:, lo - DNABERT_BLOCK:hi - DNABERT_BLOCK] = value[:, None]
            if np.isnan(scores).any():
                continue
            scores[1] *= scores[0]
            if strand:
                scores = scores[:, ::-1]
            lo, hi = max(a, start), min(b, stop)
            dense[:, strand, lo - start:hi - start] = scores[:, lo - a:hi - a]
    return dense

# Species-specific score fusion
def quantize_scores(values):
    return np.rint(np.clip(values, 0, 1) * SCORE_SCALE).astype(np.int32) / SCORE_SCALE

# Octopus: DNABERT occurrence and CNN strength
def calculate_octopus_fusion(cnn, bert):
    # Research fused float32 token outputs before the final five-decimal write.
    reference = quantize_scores(cnn).astype(np.float32)
    min_occurrence = 1e-6  # Avoid dividing by zero at sites with no CNN occurrence signal.
    return np.sqrt(bert[0] * reference[0]) * np.clip(reference[1] / np.maximum(reference[0], min_occurrence), 0, 1)

# Moth: balanced CNN strength and DNABERT occurrence
def calculate_balanced_scores(original, refined):
    occurrence, joint = quantize_scores(original)
    refined_joint = quantize_scores(refined)[1]
    first = np.divide(joint, occurrence, out=np.zeros_like(joint), where=occurrence > 0)
    second = np.divide(refined_joint, occurrence, out=np.zeros_like(joint), where=occurrence > 0)
    return quantize_scores((quantize_scores(occurrence * np.clip(first, 0, 1)**2) +
                            quantize_scores(occurrence * np.clip(second, 0, 1)**2)) / 2)

def calculate_moth_fusion(bert, balanced):
    occurrence = quantize_scores(bert)[0]
    return np.sqrt(balanced * occurrence)

def calculate_moth_tree_scores(detector, local, raw, intermediate, fitted):
    local_channels, raw_channels, intermediate_channels = 48, 2, 144  # Match the frozen CNN tree feature recipe.
    score_step = 10  # Coarse scores reduce submission size without altering the learned detector.
    x = np.column_stack((local.reshape(-1, local_channels), raw.reshape(-1, raw_channels),
                         intermediate.reshape(-1, intermediate_channels)))
    strength = np.clip(fitted.predict(x), 0, 1)
    scores = np.rint(detector.reshape(-1) * strength**2).astype(np.int32)
    return (np.rint(scores / score_step).astype(np.int32) * score_step).reshape(detector.shape)

# Dogfish: Puffin, CNN, and DNABERT
def calculate_dogfish_fusion(cnn, bert, puffin):
    occurrence, joint = quantize_scores(bert)
    strength = np.divide(joint, occurrence, out=np.zeros_like(joint), where=occurrence > 0)
    cross = quantize_scores(np.sqrt(quantize_scores(cnn[0]) * occurrence) * np.clip(strength, 0, 1))
    return np.sqrt(puffin * cross)

def calculate_dogfish_blend(fusion, direct):
    return np.rint(np.sqrt(fusion.astype(np.float64) * direct)).astype(np.int32)

def calculate_fusion(cnn, bert, species, puffin=None, balanced=None):
    missing = np.isnan(bert[0])
    bert = bert.copy()
    bert[:, missing] = quantize_scores(cnn).astype(np.float32)[:, missing]
    if species == "octopus":
        values = calculate_octopus_fusion(cnn, bert)
    elif species == "moth":
        values = calculate_moth_fusion(bert, balanced)
    else:
        values = calculate_dogfish_fusion(cnn, bert, puffin)
    return np.rint(np.clip(values, 0, 1) * SCORE_SCALE).astype(np.int32)

# Bug and octopus: profile CNN occurrence
def calculate_occurrence_block(models, sequence, start, stop):
    return predict_moth(models["cnn"], sequence, start, stop)

# Octopus: optional CNN and DNABERT fusion path
def calculate_octopus_block(models, sequence, start, stop, device):
    cnn = calculate_profile_scores(models["cnn"], sequence, start, stop)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    return calculate_fusion(cnn, bert, "octopus", None, None)

# Oyster: Puffin initiation
def calculate_oyster_block(models, sequence, start, stop):
    puffin = predict_chunk(models["puffin"], sequence, start, stop).astype(np.float64)
    return np.rint(quantize_scores(puffin / (1 + puffin)) * SCORE_SCALE).astype(np.int32)

# Moth: separate strength and fallback CNN checkpoints
def calculate_moth_block(models, sequence, start, stop, device):
    cnn, local, raw, intermediate = calculate_profile_scores(models["cnn"], sequence, start, stop,
                                                              return_multidepth=True)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    refined = calculate_profile_scores(models["cnn"], sequence, start, stop, models["strength"])
    balanced = calculate_balanced_scores(cnn, refined)
    fallback = calculate_profile_scores(models["fallback"], sequence, start, stop)
    detector = calculate_fusion(fallback, bert, "moth", None, balanced)
    return calculate_moth_tree_scores(detector, local, raw, intermediate, models["tree"])

# Dogfish: profile CNN, DNABERT, and Puffin
def calculate_dogfish_block(models, sequence, start, stop, device):
    cnn = calculate_profile_scores(models["cnn"], sequence, start, stop)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    puffin = predict_chunk(models["puffin"], sequence, start, stop).astype(np.float64)
    puffin = quantize_scores(puffin / (1 + puffin))
    return calculate_fusion(cnn, bert, "dogfish", puffin, None)

@torch.inference_mode()
def calculate_multiscale_block(models, run, sequence, start, stop, device):
    length = run.get("inference_length", MULTISCALE_LENGTH)
    crop = run.get("inference_crop", MULTISCALE_CROP)
    codes, _, _ = calculate_multiscale_window(sequence, None, None, start - crop, length)
    x = models["table"][torch.from_numpy(codes).to(device).long()].T[None]
    model = models["multiscale"]
    plus = model(x)[0, crop:crop + stop - start].float().cpu().numpy()
    minus = model(reverse_complement_multiscale(x))[0].flip(-1)[
        crop:crop + stop - start].float().cpu().numpy()
    values = np.stack((plus, minus))
    unknown = sequence[start:stop] == 8
    if not np.isfinite(values[:, ~unknown]).all():
        raise ValueError("non-finite multiscale prediction")
    if run.get("rank_power"):
        values[:, unknown] = np.nan
        return values
    scores = np.rint(SCORE_SCALE / (1 + np.exp(-np.clip(values, -20, 15)))).astype(np.int32)
    scores[:, unknown] = 0
    return scores

def write_rank_power_scores(source, output_path, alpha, chunk_size=1_000_000):
    rates = np.load(source, mmap_mode="r", allow_pickle=False)
    count = len(rates)
    sorted_path = output_path.with_suffix(".sorted.npy")
    sorted_rates = np.lib.format.open_memmap(sorted_path, mode="w+", dtype=np.float32, shape=(count,))
    valid_count = 0
    for start in range(0, count, chunk_size):
        values = rates[start:start + chunk_size]
        sorted_rates[start:start + len(values)] = values
        valid_count += int(np.isfinite(values).sum())
    sorted_rates.sort()
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.int32, shape=(count,))
    def rank_chunk(start):
        values = rates[start:start + chunk_size]
        valid = np.isfinite(values)
        scores = np.zeros(len(values), dtype=np.int32)
        if valid.any():
            left = np.searchsorted(sorted_rates, values[valid], side="left")
            right = np.searchsorted(sorted_rates, values[valid], side="right")
            midrank = valid_count - right + (right - left + 1) / 2
            scores[valid] = np.rint(SCORE_SCALE * np.power(midrank, -alpha)).astype(np.int32)
        return start, scores
    workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch in tqdm(range(0, count, chunk_size * workers), desc="Ranking", ascii=True):
            starts = range(batch, min(batch + chunk_size * workers, count), chunk_size)
            for start, scores in executor.map(rank_chunk, starts):
                output[start:start + len(scores)] = scores
    output.flush()
    del output, sorted_rates
    sorted_path.unlink()

# Shared block selection and optional dogfish Borzoi CAGE
def calculate_block_scores(models, run, sequence, start, stop, device, cache):
    if "multiscale" in run and run["species"] != "dogfish":
        return calculate_multiscale_block(models, run, sequence, start, stop, device)
    if "cnn" in run and "dnabert" not in run:
        scores = calculate_occurrence_block(models, sequence, start, stop)
    elif run["species"] == "octopus":
        scores = calculate_octopus_block(models, sequence, start, stop, device)
    elif run["species"] == "oyster":
        scores = calculate_oyster_block(models, sequence, start, stop)
    elif run["species"] == "moth":
        scores = calculate_moth_block(models, sequence, start, stop, device)
    else:
        scores = calculate_dogfish_block(models, sequence, start, stop, device)
    if run.get("borzoi"):
        activity = predict_cage(*models["borzoi"], sequence, start, stop, cache)
        scores = np.rint(np.sqrt(scores / SCORE_SCALE * activity) * SCORE_SCALE).astype(np.int32)
    if run["species"] == "dogfish" and "multiscale" in run:
        scores = calculate_dogfish_blend(scores, calculate_multiscale_block(models, run, sequence, start, stop, device))
    return scores

# Prediction output and resume cache
def write_fusion(sequences, rows, models, run, output_path, ignore_script_hash=False):
    model_key = "multiscale" if "multiscale" in models else "cnn" if "cnn" in models else "puffin"
    device = next(models[model_key].parameters()).device
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache = output_path.with_suffix(".blocks")
    cache.mkdir(exist_ok=True)
    identity = {"run": run, "rows": rows,
                "code": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                "sequences": {c: hashlib.sha256(sequences[c]).hexdigest() for c in {r[0] for r in rows}}}
    if "multiscale" in run:
        identity["device"] = str(device)
    if run.get("borzoi"):
        identity["borzoi"] = BORZOI_HASHES
        identity["cage_targets"] = BORZOI_TARGETS_SHA256
    identity = json.dumps(identity, sort_keys=True)
    stamp = cache / "identity.json"
    if stamp.exists() and stamp.read_text() != identity:
        previous = json.loads(stamp.read_text())
        if ignore_script_hash:
            previous["code"] = json.loads(identity)["code"]
        if json.dumps(previous, sort_keys=True) != identity:
            raise ValueError(f"prediction resume identity differs: {cache}")
    if not ignore_script_hash or not stamp.exists():
        stamp.write_text(identity)
    count = sum(b - a for _, a, b, _ in rows)
    rank_power = run.get("rank_power")
    partial = output_path.with_suffix(".rates.npy" if rank_power else ".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32 if rank_power else np.int32,
                                       shape=(count,))
    block_size = (run.get("inference_length", MULTISCALE_LENGTH) - 2 * run.get("inference_crop", MULTISCALE_CROP)
                  if "multiscale" in run else PROFILE_BLOCK)
    blocks = {}
    offset = 0
    for chrom, start, stop, strand in rows:
        if strand not in ("+", "-") or not 0 <= start < stop <= len(sequences[chrom]):
            raise ValueError(f"invalid template interval: {chrom}:{start}-{stop}:{strand}")
        for a in range(start // block_size * block_size, stop, block_size):
            lo, hi = max(start, a), min(stop, a + block_size)
            blocks.setdefault((chrom, a), []).append((offset, int(strand == "-"), lo - a, hi - a))
            offset += hi - lo
    items = list(blocks.items())
    for first in tqdm(range(0, len(items), 10), desc="Predicting", ascii=True):
        group = items[first:first + 10]
        lengths = [min(a + block_size, len(sequences[chrom])) - a for (chrom, a), _ in group]
        path = cache / f"{first}-{first + len(group) - 1}.npy"
        if path.exists():
            packed = np.load(path, allow_pickle=False)
        else:
            values = []
            for index, ((chrom, a), _), length in zip(range(first, first + len(group)), group, lengths):
                old = cache / f"{index}.npy"
                scores = (np.load(old, allow_pickle=False) if old.exists() else
                          calculate_block_scores(models, run, sequences[chrom], a, a + length, device, cache / chrom))
                if scores.shape != (2, length):
                    raise ValueError(f"invalid prediction cache: {old}")
                values.append(scores)
            packed = np.concatenate(values, axis=1)
            temporary = path.with_suffix(".partial.npy")
            np.save(temporary, packed, allow_pickle=False)
            temporary.replace(path)
        if packed.shape != (2, sum(lengths)):
            raise ValueError(f"invalid prediction cache: {path}")
        position = 0
        for ((chrom, a), segments), length in zip(group, lengths):
            for offset, strand, lo, hi in segments:
                output[offset:offset + hi - lo] = packed[strand, position + lo:position + hi]
            position += length
        for index in range(first, first + len(group)):
            old = cache / f"{index}.npy"
            old.unlink(missing_ok=True)
            old.with_suffix(".sha256").unlink(missing_ok=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    output.flush()
    del output
    if rank_power:
        finished = output_path.with_suffix(".partial.npy")
        write_rank_power_scores(partial, finished, rank_power)
        finished.replace(output_path)
        partial.unlink()
    else:
        partial.replace(output_path)
    return count

def predict_chunk_scores(sequence, start, stop, model, probe, assembly, selected=None):
    if isinstance(model, DilatedProfileCNN):
        return predict_moth(model, sequence, start, stop)
    if probe is None:
        scores = predict_chunk(model, sequence, start, stop).astype(np.float64)
        scores /= 1 + scores
        return np.rint(scores * SCORE_SCALE).astype(np.int32)
    occurrence, strength, upper = probe
    x = puffin_features(model, sequence, start, stop).reshape(-1, PUFFIN_FEATURES)
    if selected is not None:
        x = x[selected.reshape(-1)]
    scores = occurrence.predict_proba(x)[:, 1]
    scores *= np.expm1(np.clip(strength.predict(x), 0, upper))
    scores /= 1 + scores
    scores = np.rint(scores * SCORE_SCALE).astype(np.int32)
    if selected is None:
        return scores.reshape(2, stop - start)
    values = np.zeros((2, stop - start), dtype=np.int32)
    values[selected] = scores
    return values

def write_puffin(sequences, rows, model, probe, assembly, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_count = sum(b - a for c, a, b, s in rows)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.int32, shape=(expected_count,))
    probe_chunk = 15000  # Probe and CNN features use more memory than direct Puffin predictions.
    chunk = probe_chunk if probe is not None or isinstance(model, DilatedProfileCNN) else CHUNK
    blocks = {}
    count = 0
    for chrom, start, stop, strand in rows:
        if strand not in ("+", "-") or not 0 <= start < stop <= len(sequences[chrom]):
            raise ValueError(f"invalid template interval: {chrom}:{start}-{stop}:{strand}")
        for a in range(start // chunk * chunk, stop, chunk):
            b = min(a + chunk, len(sequences[chrom]))
            lo, hi = max(start, a), min(stop, b)
            blocks.setdefault((chrom, a), []).append((count, int(strand == "-"), lo - a, hi - a))
            count += hi - lo
    with tqdm(total=expected_count, desc="Predicting", unit="positions", ascii=True) as bar:
        for (chrom, a), segments in blocks.items():
            b = min(a + chunk, len(sequences[chrom]))
            selected = np.zeros((2, b - a), dtype=np.bool_)
            for offset, strand, lo, hi in segments:
                selected[strand, lo:hi] = True
            scores = predict_chunk_scores(sequences[chrom], a, b, model, probe, assembly, selected)
            for offset, strand, lo, hi in segments:
                output[offset:offset + hi - lo] = scores[strand, lo:hi]
                bar.update(hi - lo)
    output.flush()
    return count

# Model loading for the current species run
def load_run_models(run, assembly, device):
    if "multiscale" in run:
        path = PROJECT_DIR / "data/checkpoints" / run["multiscale"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = MultiScaleCNN()
        model.load_state_dict(saved["state_dict"], strict=True)
        models = {"multiscale": model.to(device).eval(), "table": calculate_multiscale_code_table(device)}
        if "dnabert" in run:
            models.update(load_fusion(run, assembly, device))
    elif "dnabert" in run:
        models = load_fusion(run, assembly, device)
    elif "cnn" in run:
        checkpoint = PROJECT_DIR / "data/checkpoints" / run["cnn"]
        verify_checkpoint(checkpoint)
        models = {"cnn": load_checkpoint(checkpoint, device)}
    else:
        models = {"puffin": load_puffin(PROJECT_DIR / "data/pretrained")}
    if run.get("borzoi"):
        model, indices = load_borzoi(PROJECT_DIR / "data/pretrained/borzoi")
        models["borzoi"] = model.to(device), indices
    return models

# Shared context baseline
def run_context_baseline(sequences, participants, assembly, output_path):
    core_scores, flank_scores = fit_model(
        sequences, participants / "template.train.bed.gz", find_replicate_paths(participants), assembly
    )
    print(f"Writing {assembly} predictions...", flush=True)
    return write_predictions(
        sequences, participants / "template.test.bed.gz", core_scores, flank_scores, output_path
    )

# Training and prediction dispatch for all five species
def run_model(dataset, output_path, ignore_script_hash=False):
    assembly = dataset.name
    run = PROFILE_RUNS.get(assembly)
    participants = dataset / "for_participants"
    print(f"Loading {assembly} genome...", flush=True)
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz", preserve_case=bool(run and "multiscale" in run))
    print(f"Loaded {assembly} genome: {len(sequences):,} sequences.", flush=True)
    if run:
        rows = list(read_bed_rows(participants / "template.test.bed.gz"))
        train = {c for c, a, b, s in read_bed_rows(participants / "template.train.bed.gz")}
        if train & {c for c, a, b, s in rows}:
            raise ValueError("training and test contigs overlap")
        device = (calculate_multiscale_device(run.get("inference_length", MULTISCALE_LENGTH))
                  if "multiscale" in run and "dnabert" not in run else
                  "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        print(f"{assembly}: Using {device}.", flush=True)
        prepare_checkpoints(run, assembly, sequences, participants, device)
        models = load_run_models(run, assembly, device)
        if run["species"] in ("bug", "dogfish") and device == "mps":
            drift = calculate_multiscale_device_drift(models["multiscale"], models["table"],
                                                      sequences[rows[0][0]], run.get("inference_length", MULTISCALE_LENGTH))
            if drift > 0.0002:
                raise ValueError(f"multiscale CPU/MPS log-rate drift: {drift}")
            print(f"{assembly}: Multiscale CPU/MPS log-rate drift {drift:.6f}.", flush=True)
        if ignore_script_hash:
            return write_fusion(sequences, rows, models, run, output_path, True)
        return write_fusion(sequences, rows, models, run, output_path)
    return run_context_baseline(sequences, participants, assembly, output_path)

def get_dataset(data_root, assembly):
    dataset = data_root / "extracted" / assembly
    if not check_dataset(dataset):
        raise ValueError(f"missing or incomplete prepared dataset: {dataset}; run prepare.py")
    return dataset

def build_predictions(data_root, assemblies=ASSEMBLIES, ignore_script_hash=False):
    for assembly in assemblies:
        run_tag = calculate_run_tag(PROFILE_RUNS[assembly]) if assembly in PROFILE_RUNS else f"{assembly}-v1"
        output_path = data_root / "predictions" / f"{run_tag}.{assembly}.predictions.npy"
        dataset = get_dataset(data_root, assembly)
        line_count = run_model(dataset, output_path, True) if ignore_script_hash else run_model(dataset, output_path)
        print(f"{assembly}\t{line_count}\t{output_path}\n")

def train_models(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ignore_script_hash = "--ignore-script-hash" in argv
    species = [argument.title() for argument in argv if argument != "--ignore-script-hash"]
    if len(species) > 1 or species and species[0] not in SPECIES_ASSEMBLIES:
        print_error(f"usage: train.py [{'|'.join(SPECIES_ASSEMBLIES)}] [--ignore-script-hash]")
        return 2
    assemblies = ASSEMBLIES if not species else (SPECIES_ASSEMBLIES[species[0]],)
    data_root = PROJECT_DIR / "data"
    try:
        build_predictions(data_root, assemblies, ignore_script_hash=ignore_script_hash)
    except (OSError, ValueError, RuntimeError) as error:
        print_error(error)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(train_models())
