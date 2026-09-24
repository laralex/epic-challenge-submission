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

import csv
import gzip
import hashlib
import json
import os
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from tqdm import tqdm

from common import (BORZOI_HASHES, BORZOI_TARGETS_SHA256, CHECKPOINT_HASHES, DNABERT_HASHES, PROFILE_RUNS,
                    PROJECT_DIR, SPECIES_ASSEMBLIES, TRAINING_CONTIGS, calculate_run_tag, print_error)
from prepare import ASSEMBLIES, check_dataset, find_replicate_paths

K = 6
FLANK_OFFSETS = tuple(range(-20, -5))
CHUNK = 32768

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
        self.conv = nn.Conv1d(4, 10, 51, padding=25)
        self.conv_inr = nn.Conv1d(4, 10, 15, padding=7)
        self.conv_sim = nn.Conv1d(4, 32, 3, padding=1)
        self.deconv = nn.Conv1d(20, 10, 601, padding=300)
        self.deconv_sim = nn.Conv1d(64, 10, 601, padding=300)
        self.deconv_inr = nn.ConvTranspose1d(20, 10, 15, padding=7)
        self.scaler = nn.Parameter(torch.ones(1))
        self.scaler2 = nn.Parameter(torch.ones(1))
        self._fft_cache = {}

    def forward(self, x):
        features = [F.softplus(torch.cat([layer(x), layer(x.flip([1, 2])).flip([2])], 1))
                    for layer in (self.conv, self.conv_sim, self.conv_inr)]
        outputs = []
        cache = self._fft_cache if not torch.is_grad_enabled() else None
        for feature, layer in zip(features[:2], (self.deconv, self.deconv_sim)):
            weight, bias = layer.weight[4:6], layer.bias[4:6]
            outputs.append(fft_conv(feature, weight, bias, cache))
        inr = F.conv_transpose1d(features[2], self.deconv_inr.weight[:, 4:6], self.deconv_inr.bias[4:6], padding=7)
        return F.softplus(outputs[0] + outputs[1] + inr)

def encode_window(sequence, start, stop):
    encoded = np.zeros((1, 4, stop - start), dtype=np.float32)
    left, right = max(0, start), min(len(sequence), stop)
    bases = sequence[left:right]
    valid = bases < 4
    encoded[0, bases[valid], np.flatnonzero(valid) + left - start] = 1
    return torch.from_numpy(encoded)

@torch.inference_mode()
def predict_chunk(model, sequence, start, stop):
    x = encode_window(sequence, start - 325, stop + 325)
    prediction = model(torch.cat([x, x.flip([1, 2])], 0))
    prediction = (prediction[0] + prediction[1].flip([0, 1])) * 0.5
    return prediction[:, 325:-325].numpy().copy()

@torch.inference_mode()
def puffin_features(model, sequence, start, stop, core=False):
    halo, length = 335, stop - start
    x = encode_window(sequence, start - halo, stop + halo)
    x = torch.cat((x, x.flip([1, 2])), 0)
    predictions = model(x)
    predictions = (predictions + predictions.flip([0, 1, 2])) * 0.5
    motifs = torch.cat((F.softplus(model.conv(x)), F.softplus(model.conv_inr(x))), 1)
    missing = F.avg_pool1d((x.sum(1, keepdim=True) == 0).float(), 651, stride=1, padding=325)
    result = []
    for strand in range(2):
        tracks = [torch.log1p(predictions[strand, :, halo + offset:halo + length + offset])
                  for offset in (-10, -5, -2, -1, 0, 1, 2, 5, 10)]
        tracks += [torch.log1p(motifs[strand, :, halo:halo + length]),
                   torch.log1p(motifs[1 - strand].flip(-1)[:, halo:halo + length])]
        tracks += [x[strand, :, halo + offset:halo + length + offset]
                   for offset in (range(-100, 51) if core else (-1, 0, 1))]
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

def encode_sequence(sequence):
    lookup = np.full(256, 255, dtype=np.uint8)
    for code, bases in enumerate((b"Aa", b"Cc", b"Gg", b"Tt")):
        lookup[np.frombuffer(bases, dtype=np.uint8)] = code
    return lookup[np.frombuffer(sequence, dtype=np.uint8)]

def load_fasta(path):
    sequences = {}
    name = None
    chunks = []
    def store_sequence():
        if name is None:
            return
        if name in sequences:
            raise ValueError(f"duplicate FASTA sequence {name!r}")
        sequences[name] = encode_sequence(b"".join(chunks))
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
    missing = 4**K
    codes = np.full(stop - start, missing, dtype=np.uint16)
    if strand == "+":
        valid_start = max(start, K - 1)
        if valid_start < stop:
            values = np.zeros(stop - valid_start, dtype=np.uint16)
            valid = np.ones(stop - valid_start, dtype=np.bool_)
            window_start = valid_start - K + 1
            for offset in range(K):
                bases = sequence[window_start + offset : stop - K + 1 + offset]
                valid &= bases < 4
                values = values * 4 + bases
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
                valid &= bases < 4
                values = values * 4 + (3 - bases)
            target = codes[: valid_stop - start]
            target[valid] = values[valid]
        return codes
    raise ValueError(f"unsupported strand: {strand!r}")

def oriented_bases(sequence, start, stop, strand, offset):
    positions = np.arange(start, stop)
    coordinates = positions + offset if strand == "+" else positions - offset
    codes = np.full(stop - start, 255, dtype=np.uint8)
    valid = (coordinates >= 0) & (coordinates < len(sequence))
    codes[valid] = sequence[coordinates[valid]]
    if strand == "-":
        valid = codes < 4
        codes[valid] = 3 - codes[valid]
    elif strand != "+":
        raise ValueError(f"unsupported strand: {strand!r}")
    return codes

def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()

def read_bed_rows(path):
    with open_text(path) as rows:
        for line_number, line in enumerate(rows, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise ValueError(f"{path}:{line_number}: expected six BED fields")
            yield fields[0], int(fields[1]), int(fields[2]), fields[5]

def read_bed_files(paths):
    for path in paths:
        yield from read_bed_rows(path)

def fit_model(sequences, template_path, positive_paths, dataset_name):
    category_count = 4**K
    totals = np.zeros(category_count, dtype=np.int64)
    background = np.zeros(4, dtype=np.int64)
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
        background += np.bincount(bases[bases < 4], minlength=4)

    positive_sites = set()
    rows = tqdm(read_bed_files(positive_paths),
                desc=f"{dataset_name}: Collecting positives", ascii=True)
    for chrom, start, stop, strand in rows:
        if stop <= start:
            raise ValueError(f"positive interval must be non-empty: {chrom}:{start}-{stop}")
        positive_sites.update((chrom, position, strand) for position in range(start, stop))
    positives = np.zeros(category_count, dtype=np.int64)
    flank_counts = np.zeros((len(FLANK_OFFSETS), 4), dtype=np.int64)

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
            if base < 4:
                flank_counts[index, base] += 1
    core_scores = np.log((positives + 1) / (positives.sum() + category_count))
    core_scores -= np.log((totals + 1) / (totals.sum() + category_count))
    positive_base_rates = (flank_counts + 1) / (flank_counts.sum(axis=1, keepdims=True) + 4)
    background_rates = (background + 1) / (background.sum() + 4)
    return core_scores, np.log(positive_base_rates / background_rates)

def write_predictions(sequences, template_path, core_scores, flank_scores, output_path):
    category_count = 4**K
    expected_lines = sum(stop - start for _, start, stop, _ in read_bed_rows(template_path))
    line_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.int32, shape=(expected_lines,))
    with tqdm(total=expected_lines, desc="Writing predictions", unit="positions", ascii=True) as progress:
        for chrom, start, stop, strand in read_bed_rows(template_path):
            try:
                sequence = sequences[chrom]
            except KeyError as error:
                raise ValueError(f"template references unknown sequence {chrom!r}") from error
            for chunk_start in range(start, stop, 1_000_000):
                chunk_stop = min(chunk_start + 1_000_000, stop)
                codes = encode_kmers(sequence, chunk_start, chunk_stop, strand)
                scores = np.zeros(chunk_stop - chunk_start, dtype=np.float64)
                valid = codes < category_count
                scores[valid] = core_scores[codes[valid]]
                for index, offset in enumerate(FLANK_OFFSETS):
                    bases = oriented_bases(sequence, chunk_start, chunk_stop, strand, offset)
                    valid = bases < 4
                    scores[valid] += flank_scores[index, bases[valid]]
                probabilities = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
                values = np.rint(probabilities * 100_000).astype(np.int32)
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
        x = np.empty((len(y), 71), dtype=np.float32)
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

# Profile CNN: moth, bug, octopus, and dogfish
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
        self.radius = 1033
        self.stem = nn.Conv1d(4, 48, 21, padding=10)
        self.blocks = nn.ModuleList(ResidualDilatedBlock(48, 2**power) for power in range(10))
        self.output = nn.Conv1d(48, 2, 1)
    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.output(F.gelu(x))

def load_checkpoint(path, checksum, device):
    if not path.is_file():
        print(f"\033[38;5;208mCheckpoint not found: {path}\033[0m", flush=True)
        return None
    if checksum is not None:
        verify_checkpoint(path) if path.name in CHECKPOINT_HASHES else verify_file(path, checksum)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DilatedProfileCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    print(f"Loaded checkpoint: {path}", flush=True)
    return model.to(device).eval()

def encode_profile_examples(sequences, chroms, positions, strands, radius):
    width = radius * 2 + 1
    encoded = np.zeros((len(positions), 4, width), dtype=np.float32)
    for index, (chrom, position, reverse) in enumerate(zip(chroms, positions, strands)):
        sequence = sequences[str(chrom)]
        start, stop = int(position) - radius, int(position) + radius + 1
        left, right = max(0, start), min(len(sequence), stop)
        bases = sequence[left:right]
        valid = bases < 4
        encoded[index, bases[valid], np.flatnonzero(valid) + left - start] = 1
        if reverse:
            encoded[index] = encoded[index, ::-1, ::-1]
    return encoded

def calculate_profile_loss(outputs, counts, replicated, max_log):
    center = outputs.shape[-1] // 2
    logits, strength = outputs[:, 0, center], outputs[:, 1, center]
    positive = counts > 0
    weights = torch.ones_like(counts)
    weights[positive] = 1 + 2 * replicated[positive].float()
    occurrence = (F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none") * weights).mean()
    if not positive.any():
        return occurrence
    target = torch.log1p(counts[positive]) / max_log
    return occurrence + 0.5 * F.smooth_l1_loss(torch.sigmoid(strength[positive]), target)

def calculate_checkpoint_recipe(name):
    assembly = next(a for a, run in PROFILE_RUNS.items() if name in run.values())
    assemblies = tuple(PROFILE_RUNS) if name == "dnabert-shared-v1.pt" else (assembly,)
    full = "masked" in name or name in ("moth-occurrence-v1.pt", "moth-strength-v1.pt")
    recipe = {"version": 1, "checkpoint": name, "seed": 0, "epochs": 1,
              "train": {a: list(TRAINING_CONTIGS[a] if full else TRAINING_CONTIGS[a][:6]) for a in assemblies}}
    if name.startswith("dnabert"):
        recipe.update(positives=500, negatives=500, batch_size=8, window=1025,
                      encoder_learning_rate=0.00001, head_learning_rate=0.001, weight_decay=0.01,
                      pretrained=DNABERT_HASHES)
    else:
        strength = name == "moth-strength-v1.pt"
        recipe.update(positives=30000, negatives=0 if strength else 120000, batch_size=128,
                      learning_rate=0.00003 if strength else 0.0003, weight_decay=0.0001,
                      flank_mask="masked" in name, strength_rank=strength)
        if strength:
            recipe["parent"] = verify_checkpoint(PROJECT_DIR / "data/checkpoints/moth-occurrence-v1.pt")
    return recipe

def verify_checkpoint(path):
    if not path.is_file():
        raise ValueError(f"missing trained checkpoint: {path}")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != CHECKPOINT_HASHES[path.name]:
        metadata = path.with_suffix(".json")
        if not metadata.is_file():
            raise ValueError(f"checkpoint checksum mismatch: {path}")
        saved = json.loads(metadata.read_text())
        if saved.get("sha256") != checksum:
            raise ValueError(f"checkpoint checksum mismatch: {path}")
        if saved.get("recipe") != calculate_checkpoint_recipe(path.name):
            raise ValueError(f"checkpoint recipe differs: {path}")
    return checksum

def save_checkpoint(path, model, recipe):
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = {"recipe": recipe, "torch": str(torch.__version__)}
    if len(recipe["train"]) == 1:
        identity["train"] = next(iter(recipe["train"].values()))
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as temporary:
        temporary_path = Path(temporary) / "model.pt"
        torch.save({"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    "identity": identity}, temporary_path)
        with temporary_path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata = Path(temporary) / "model.json"
        metadata.write_text(json.dumps({"sha256": checksum, "recipe": recipe}, sort_keys=True))
        metadata.replace(path.with_suffix(".json"))
        temporary_path.replace(path)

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

def mask_flanks(encoded, step):
    width = encoded.shape[-1]
    flank = (width - 129) // 2
    rng = np.random.default_rng([0, step])
    selected = np.flatnonzero(rng.random(len(encoded)) < 0.5)
    starts = rng.integers(0, flank - 512 + 1, len(selected))
    right = rng.integers(0, 2, len(selected)).astype(bool)
    starts = np.where(right, width - 512 - starts, starts)
    for index, start in zip(selected, starts):
        encoded[index, :, start:start + 512] = 0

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
    if path.name in CHECKPOINT_HASHES:
        recipe = calculate_checkpoint_recipe(path.name)
    else:
        contigs = list(dict.fromkeys(row[0] for row in read_bed_rows(participants / "template.train.bed.gz")))
        recipe = {"train": {species: contigs}, "positives": None, "negatives": max(1, 720000 // max(1, len(contigs))),
                  "strength_rank": False, "flank_mask": False, "batch_size": 128,
                  "learning_rate": 0.0003, "weight_decay": 0.0001}
    contigs = next(iter(recipe["train"].values()))
    chroms, positions, strands, counts, replicated = collect_training_samples(
        sequences, participants, contigs, recipe["positives"], recipe["negatives"]
    )
    max_log = float(np.log1p(counts.max()))
    torch.manual_seed(0)
    if recipe["strength_rank"]:
        model = load_checkpoint(path.with_name("moth-occurrence-v1.pt"),
                                CHECKPOINT_HASHES["moth-occurrence-v1.pt"], device)
        targets, groups = calculate_strength_targets(chroms, counts)
    else:
        model = DilatedProfileCNN().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    permutation = np.random.default_rng(0).permutation(len(counts))
    batch_size = recipe["batch_size"]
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
        if step % 250 == 0:
            tqdm.write(f"{species}: step {step}, loss {float(loss.detach().cpu()):.6f}")
    save_checkpoint(path, model, recipe)

@torch.inference_mode()
def predict_moth(model, sequence, start, stop):
    return np.rint(calculate_profile_scores(model, sequence, start, stop)[0] * 100000).astype(np.int32)

@torch.inference_mode()
def calculate_profile_scores(model, sequence, start, stop, strength_model=None):
    radius = model.radius
    encoded = np.zeros((1, 4, stop - start + 2 * radius), dtype=np.float32)
    left, right = max(0, start - radius), min(len(sequence), stop + radius)
    bases = sequence[left:right]
    valid = bases < 4
    encoded[0, bases[valid], np.flatnonzero(valid) + left - (start - radius)] = 1
    x = torch.from_numpy(encoded).to(next(model.parameters()).device)
    x = torch.cat((x, x.flip([1, 2])), 0)
    raw = model(x)[:, :, radius:radius + stop - start]
    strength = raw if strength_model is None else strength_model(x)[:, :, radius:radius + stop - start]
    occurrence = torch.sigmoid(raw[:, 0])
    scores = torch.stack((occurrence, occurrence * torch.sigmoid(strength[:, 1]))).cpu().numpy()
    scores[:, 1] = scores[:, 1, ::-1]
    return scores

# Shared checkpoint verification
def verify_file(path, checksum):
    if not path.is_file():
        raise ValueError(f"missing pinned model file: {path}; place the file with SHA-256 {checksum} there")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != checksum:
        raise ValueError(f"checkpoint checksum mismatch: {path}")

def calculate_cage_activity(forward, reverse):
    values = (forward + reverse[::-1, :, ::-1]) * 0.5
    if values.ndim != 3 or values.shape[0] != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("invalid CAGE strand/assay/bin predictions")
    return -np.expm1(-np.log1p(values).mean(axis=1, dtype=np.float64))

@torch.inference_mode()
def predict_cage(model, indices, sequence, start, stop, cache):
    cache.mkdir(parents=True, exist_ok=True)
    scores = np.empty((2, stop - start), dtype=np.float64)
    for a in range(start // 196608 * 196608, stop, 196608):
        path = cache / f"{a}.npy"
        checksum = path.with_suffix(".sha256")
        if path.exists() and checksum.exists():
            verify_file(path, checksum.read_text())
            activity = np.load(path, allow_pickle=False)
        else:
            left = a - 163840
            encoded = np.zeros((1, 4, 524288), dtype=np.float32)
            lo, hi = max(0, left), min(len(sequence), left + 524288)
            bases = sequence[lo:hi]
            valid = bases < 4
            encoded[0, bases[valid], np.flatnonzero(valid) + lo - left] = 1
            x = torch.from_numpy(encoded)
            forward = model(x)[0, indices[0] + indices[1]].numpy().reshape(2, len(indices[0]), 6144)
            reverse = model(x.flip([1, 2]))[0, indices[0] + indices[1]].numpy().reshape(forward.shape)
            activity = calculate_cage_activity(forward, reverse)
            partial = path.with_suffix(".partial.npy")
            np.save(partial, activity, allow_pickle=False)
            partial.replace(path)
            checksum.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
        lo, hi = max(start, a), min(stop, a + 196608)
        scores[:, lo - start:hi - start] = activity[:, np.arange(lo - a, hi - a) // 32]
    return scores

def calculate_dnabert_records(tokenizer, sequences, samples):
    chroms, positions, strands = samples[:3]
    records = []
    for chrom, position, reverse in zip(chroms, positions, strands):
        sequence = sequences[str(chrom)]
        for radius in (512, 254):
            start, stop = int(position) - radius, int(position) + radius + 1
            left, right = max(0, start), min(len(sequence), stop)
            bases = np.minimum(sequence[left:right], 4).tobytes().translate(bytes.maketrans(bytes(range(5)), b"ACGTN"))
            text = "N" * (left - start) + bases.decode() + "N" * (stop - right)
            if reverse:
                text = text.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
            tokens = tokenizer(text, truncation=True, max_length=512, return_offsets_mapping=True)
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
                                                 recipe["positives"], recipe["negatives"])
        records[name] = calculate_dnabert_records(tokenizer, genome, samples[name])
        del genome
    model = nn.Module()
    model.add_module("base", base)
    shared = len(recipe["train"]) > 1
    if shared:
        model.add_module("heads", nn.ModuleDict({a.replace(".", "_"): nn.Linear(768, 2) for a in samples}))
        heads = model.heads
    else:
        model.add_module("head", nn.Linear(768, 2))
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
                if progress.n % 100 == 1 or progress.n == total:
                    tqdm.write(f"{path.stem}: step {progress.n}, loss {float(loss.detach().cpu()):.6f}")
    save_checkpoint(path, model, recipe)

def prepare_checkpoints(run, assembly, sequences, participants, device):
    for key in ("cnn", "strength", "fallback", "dnabert"):
        if key not in run:
            continue
        path = PROJECT_DIR / "data/checkpoints" / run[key]
        if not path.is_file():
            print(f"Training missing {path.name} on {device}...", flush=True)
            torch.set_num_threads(4)
            if key == "dnabert":
                train_dnabert_checkpoint(path, assembly, sequences, device)
            else:
                train_checkpoint(path, sequences, participants, device, run["species"].title())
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
    head = nn.Linear(768, 2)
    head.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    print(f'Loaded checkpoint: {data / "checkpoints" / run["dnabert"]}', flush=True)
    models = {"bert": SimpleNamespace(base=base.to(device).eval(), head=head.to(device).eval()),
              "tokenizer": tokenizer}
    for key in ("cnn", "strength", "fallback"):
        if key in run:
            models[key] = load_checkpoint(data / "checkpoints" / run[key], CHECKPOINT_HASHES[run[key]], device)
    if run["species"] == "dogfish":
        models["puffin"] = load_puffin(data / "pretrained")
    return models

@torch.inference_mode()
def predict_dnabert(model, tokenizer, sequence, start, stop, device):
    dense = np.full((2, 2, stop - start), np.nan, dtype=np.float32)
    blocks = [(strand, a, min(a + 512, len(sequence))) for strand in (0, 1)
              for a in range(start // 512 * 512, stop, 512)]
    for begin in range(0, len(blocks), 8):
        batch = blocks[begin:begin + 8]
        windows = []
        for strand, a, b in batch:
            left, right = max(0, a - 512), min(len(sequence), b + 512)
            bases = np.minimum(sequence[left:right], 4).tobytes().translate(bytes.maketrans(bytes(range(5)), b"ACGTN"))
            text = "N" * (left - a + 512) + bases.decode() + "N" * (b + 512 - right)
            windows.append(text.translate(str.maketrans("ACGTN", "TGCAN"))[::-1] if strand else text)
        tokens = tokenizer(windows, padding="max_length", truncation=True, max_length=512,
                           return_offsets_mapping=True, return_tensors="pt")
        offsets = tokens.pop("offset_mapping").tolist()
        values = torch.sigmoid(model.head(model.base(**tokens.to(device))[0])).cpu().numpy()
        for index, (strand, a, b) in enumerate(batch):
            scores = np.full((2, b - a), np.nan, dtype=np.float32)
            for (left, right), value in zip(offsets[index], values[index]):
                lo, hi = max(left, 512), min(right, 512 + b - a)
                if lo < hi:
                    scores[:, lo - 512:hi - 512] = value[:, None]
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
    return np.rint(np.clip(values, 0, 1) * 100000).astype(np.int32) / 100000

# Octopus: DNABERT occurrence and CNN strength
def calculate_octopus_fusion(cnn, bert):
    # Research fused float32 token outputs before the final five-decimal write.
    reference = quantize_scores(cnn).astype(np.float32)
    return np.sqrt(bert[0] * reference[0]) * np.clip(reference[1] / np.maximum(reference[0], 1e-6), 0, 1)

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

# Dogfish: Puffin, CNN, and DNABERT
def calculate_dogfish_fusion(cnn, bert, puffin):
    occurrence, joint = quantize_scores(bert)
    strength = np.divide(joint, occurrence, out=np.zeros_like(joint), where=occurrence > 0)
    cross = quantize_scores(np.sqrt(quantize_scores(cnn[0]) * occurrence) * np.clip(strength, 0, 1))
    return np.sqrt(puffin * cross)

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
    return np.rint(np.clip(values, 0, 1) * 100000).astype(np.int32)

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
    return np.rint(quantize_scores(puffin / (1 + puffin)) * 100000).astype(np.int32)

# Moth: separate strength and fallback CNN checkpoints
def calculate_moth_block(models, sequence, start, stop, device):
    cnn = calculate_profile_scores(models["cnn"], sequence, start, stop)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    refined = calculate_profile_scores(models["cnn"], sequence, start, stop, models["strength"])
    balanced = calculate_balanced_scores(cnn, refined)
    fallback = calculate_profile_scores(models["fallback"], sequence, start, stop)
    return calculate_fusion(fallback, bert, "moth", None, balanced)

# Dogfish: profile CNN, DNABERT, and Puffin
def calculate_dogfish_block(models, sequence, start, stop, device):
    cnn = calculate_profile_scores(models["cnn"], sequence, start, stop)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    puffin = predict_chunk(models["puffin"], sequence, start, stop).astype(np.float64)
    puffin = quantize_scores(puffin / (1 + puffin))
    return calculate_fusion(cnn, bert, "dogfish", puffin, None)

# Shared block selection and optional oyster/dogfish Borzoi CAGE
def calculate_block_scores(models, run, sequence, start, stop, device, cache):
    if run.get("algorithm") == "occurrence":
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
        scores = np.rint(np.sqrt(scores / 100000 * activity) * 100000).astype(np.int32)
    return scores

# Prediction output and resume cache
def write_fusion(sequences, rows, models, run, output_path, ignore_script_hash=False):
    device = next(models["cnn" if "cnn" in models else "puffin"].parameters()).device
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache = output_path.with_suffix(".blocks")
    cache.mkdir(exist_ok=True)
    checkpoints = dict(CHECKPOINT_HASHES)
    for key in ("cnn", "strength", "fallback", "dnabert"):
        if key in run:
            checkpoints[run[key]] = verify_checkpoint(PROJECT_DIR / "data/checkpoints" / run[key])
    identity = {"run": run, "checkpoints": checkpoints, "rows": rows,
                "code": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                "sequences": {c: hashlib.sha256(sequences[c]).hexdigest() for c in {r[0] for r in rows}}}
    if run.get("borzoi"):
        identity["borzoi"] = BORZOI_HASHES
        identity["cage_targets"] = BORZOI_TARGETS_SHA256
    identity = json.dumps(identity, sort_keys=True)
    stamp = cache / "identity.json"
    if stamp.exists() and stamp.read_text() != identity:
        previous = json.loads(stamp.read_text())
        legacy = {k: v for k, v in CHECKPOINT_HASHES.items() if "masked-v2" not in k}
        if run["species"] == "moth" and previous.get("checkpoints") == legacy and previous.get("code") in (
            "06a5e5700061f7a4073367466aa5af4b83d52fc053ac861ed68eed6926c71355",
            "872a8a116128b965b769b97c9edbd611db41d6ec95d8f957d794e2a178425ac2",
        ):
            previous.update(code=json.loads(identity)["code"], checkpoints=CHECKPOINT_HASHES)
        if ignore_script_hash:
            previous["code"] = json.loads(identity)["code"]
        if json.dumps(previous, sort_keys=True) != identity:
            raise ValueError(f"prediction resume identity differs: {cache}")
    if not ignore_script_hash or not stamp.exists():
        stamp.write_text(identity)
    count = sum(b - a for _, a, b, _ in rows)
    partial = output_path.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int32, shape=(count,))
    blocks = {}
    offset = 0
    for chrom, start, stop, strand in rows:
        if strand not in ("+", "-") or not 0 <= start < stop <= len(sequences[chrom]):
            raise ValueError(f"invalid template interval: {chrom}:{start}-{stop}:{strand}")
        for a in range(start // 15360 * 15360, stop, 15360):
            lo, hi = max(start, a), min(stop, a + 15360)
            blocks.setdefault((chrom, a), []).append((offset, int(strand == "-"), lo - a, hi - a))
            offset += hi - lo
    for index, ((chrom, a), segments) in enumerate(tqdm(blocks.items(), desc=f'{run["species"]}: Fusion', ascii=True)):
        path = cache / f"{index}.npy"
        checksum = path.with_suffix(".sha256")
        if path.exists() and checksum.exists():
            verify_file(path, checksum.read_text())
            scores = np.load(path, allow_pickle=False)
        else:
            sequence = sequences[chrom]
            b = min(a + 15360, len(sequence))
            scores = calculate_block_scores(models, run, sequence, a, b, device, cache / chrom)
            temporary = path.with_suffix(".partial.npy")
            np.save(temporary, scores, allow_pickle=False)
            temporary.replace(path)
            checksum.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
        for offset, strand, lo, hi in segments:
            output[offset:offset + hi - lo] = scores[strand, lo:hi]
        if device.type == "mps":
            torch.mps.empty_cache()
    output.flush()
    del output
    partial.replace(output_path)
    return count

def predict_chunk_scores(sequence, start, stop, model, probe, assembly, selected=None):
    if isinstance(model, DilatedProfileCNN):
        return predict_moth(model, sequence, start, stop)
    if probe is None:
        scores = predict_chunk(model, sequence, start, stop).astype(np.float64)
        scores /= 1 + scores
        return np.rint(scores * 100_000).astype(np.int32)
    occurrence, strength, upper = probe
    x = puffin_features(model, sequence, start, stop).reshape(-1, 71)
    if selected is not None:
        x = x[selected.reshape(-1)]
    scores = occurrence.predict_proba(x)[:, 1]
    scores *= np.expm1(np.clip(strength.predict(x), 0, upper))
    scores /= 1 + scores
    scores = np.rint(scores * 100_000).astype(np.int32)
    if selected is None:
        return scores.reshape(2, stop - start)
    values = np.zeros((2, stop - start), dtype=np.int32)
    values[selected] = scores
    return values

def write_puffin(sequences, rows, model, probe, assembly, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_count = sum(b - a for c, a, b, s in rows)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.int32, shape=(expected_count,))
    chunk = 15000 if probe is not None or isinstance(model, DilatedProfileCNN) else CHUNK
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
    with tqdm(total=expected_count, desc="Writing predictions", unit="positions", ascii=True) as bar:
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
    if run["algorithm"] == "fusion":
        models = load_fusion(run, assembly, device)
    elif run["algorithm"] == "occurrence":
        checkpoint = PROJECT_DIR / "data/checkpoints" / run["cnn"]
        verify_checkpoint(checkpoint)
        models = {"cnn": load_checkpoint(checkpoint, CHECKPOINT_HASHES[run["cnn"]], device)}
    else:
        models = {"puffin": load_puffin(PROJECT_DIR / "data/pretrained")}
    if run.get("borzoi"):
        models["borzoi"] = load_borzoi(PROJECT_DIR / "data/pretrained/borzoi")
    return models

# Optional profile CNN training for an occurrence run without a pinned checkpoint
def run_local_occurrence(sequences, rows, participants, run, assembly, output_path, device):
    run_tag = calculate_run_tag(PROJECT_DIR / "data", run)
    checksum = run["checkpoint_hash"] if run_tag.endswith(f'-v{run["version"]}') else None
    checkpoint = PROJECT_DIR / "data" / "checkpoints" / f"{run_tag}.pt"
    model = load_checkpoint(checkpoint, checksum, device)
    if model is None:
        print(f"Training local {run_tag} on {device}...", flush=True)
        train_checkpoint(checkpoint, sequences, participants, device, species=run["species"].title())
        model = load_checkpoint(checkpoint, checksum, device)
    else:
        print(f"Loaded {run_tag} on {device} without retraining.", flush=True)
    return write_puffin(sequences, rows, model, None, assembly, output_path)

# Optional Puffin probe path
def run_puffin_probe(sequences, rows, participants, run, assembly, output_path):
    print(f"Loading Puffin checkpoint for {assembly}...", flush=True)
    model = load_puffin(PROJECT_DIR / "data" / "pretrained")
    print(f"Loaded Puffin checkpoint for {assembly}.", flush=True)
    probe = fit_probe(sequences, participants, model, assembly) if run["algorithm"] == "probe" else None
    print(f"Writing {assembly} predictions...", flush=True)
    return write_puffin(sequences, rows, model, probe, assembly, output_path)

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
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz")
    print(f"Loaded {assembly} genome: {len(sequences):,} sequences.", flush=True)
    if run and run["algorithm"] == "context":
        train = {c for c, a, b, s in read_bed_rows(participants / "template.train.bed.gz")}
        test = {c for c, a, b, s in read_bed_rows(participants / "template.test.bed.gz")}
        if train & test:
            raise ValueError("training and test contigs overlap")
    if run and run["algorithm"] != "context":
        rows = list(read_bed_rows(participants / "template.test.bed.gz"))
        train = {c for c, a, b, s in read_bed_rows(participants / "template.train.bed.gz")}
        if train & {c for c, a, b, s in rows}:
            raise ValueError("training and test contigs overlap")
        if run["algorithm"] in ("fusion", "cage") or "cnn" in run:
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            prepare_checkpoints(run, assembly, sequences, participants, device)
            models = load_run_models(run, assembly, device)
            if ignore_script_hash:
                return write_fusion(sequences, rows, models, run, output_path, True)
            return write_fusion(sequences, rows, models, run, output_path)
        if run["algorithm"] == "occurrence":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            return run_local_occurrence(sequences, rows, participants, run, assembly, output_path, device)
        return run_puffin_probe(sequences, rows, participants, run, assembly, output_path)
    return run_context_baseline(sequences, participants, assembly, output_path)

def get_dataset(data_root, assembly):
    dataset = data_root / "extracted" / assembly
    if not check_dataset(dataset):
        raise ValueError(f"missing or incomplete prepared dataset: {dataset}; run prepare.py")
    return dataset

def build_predictions(data_root, assemblies=ASSEMBLIES, ignore_script_hash=False):
    for assembly in assemblies:
        run_tag = calculate_run_tag(data_root, PROFILE_RUNS[assembly]) if assembly in PROFILE_RUNS else "context-v1"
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
