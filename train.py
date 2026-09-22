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

import gzip
import hashlib
import os
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import requests
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

from common import MOTH_RUN_TAG, MOTH_SHA256, PROFILE_RUNS, PROJECT_DIR, RUN_TAG, SPECIES_ASSEMBLIES
from prepare import ASSEMBLIES, check_dataset, find_replicate_paths

K = 6
FLANK_OFFSETS = tuple(range(-20, -5))
CHUNK = 32768
PUFFIN_REVISION = "9bc81eb922f44556879d1d2afd4c757a1d6c291e"
PUFFIN_SHA256 = "d8a3c4a3a67d99d43606544128498c03688cac17c3f4098987f3955e26627559"
PROBE_CONTIGS = {
    "ilPloInte3.2": (
        "NC_071315.1", "NC_071308.1", "NC_071298.1", "NC_071306.1", "NC_071314.1", "NC_071317.1",
        "NC_071324.2", "NC_071301.1", "NC_071318.1", "NC_071304.1", "NC_071321.1", "NC_071295.1",
        "NC_071307.1", "NC_071320.1", "NC_071311.1", "NC_071296.1", "NC_071316.1", "NC_071297.1",
        "NC_071294.1", "NC_071299.1", "NC_071305.1",
    ),
    "ASM119413v2": ("NC_069004.1", "NC_068992.1", "NC_068987.1"),
}
MOTH_TRAIN_CONTIGS = PROBE_CONTIGS["ilPloInte3.2"]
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
    if path.exists():
        data = path.read_bytes()
    else:
        print("Downloading Puffin ...", flush=True)
        url = f"https://raw.githubusercontent.com/jzhoulab/puffin/{PUFFIN_REVISION}/resources/puffin.pth"
        response = requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != PUFFIN_SHA256:
        raise ValueError("Puffin checkpoint checksum mismatch")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    model = Puffin().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model

def training_samples(participants, chrom, length, rows, rng, negative_samples=60000):
    signals = []
    for path in find_replicate_paths(participants):
        signal = np.zeros((2, length), dtype=np.float64)
        with open_text(path) as stream:
            for line in stream:
                c, a, b, _, count, strand = line.split()[:6]
                if c == chrom:
                    signal[int(strand == "-"), int(a):int(b)] += float(count)
        signals.append(signal)
    replicate_values = [np.concatenate([signal[int(s == "-"), a:b] for c, a, b, s in rows]) for signal in signals]
    truth = replicate_values[0] + replicate_values[1]
    indices = np.sort(np.concatenate([rng.choice(v, min(limit, len(v)), replace=False)
        for v, limit in ((np.flatnonzero(truth > 0), 30000), (np.flatnonzero(truth == 0), negative_samples))]))
    lengths = np.array([b - a for c, a, b, s in rows])
    boundaries = np.concatenate(([0], np.cumsum(lengths)))
    intervals = np.searchsorted(boundaries[1:], indices, side="right")
    positions = np.array([a for c, a, b, s in rows])[intervals] + indices - boundaries[intervals]
    strands = np.array([s == "-" for c, a, b, s in rows], dtype=np.int8)[intervals]
    replicated = (replicate_values[0][indices] > 0) & (replicate_values[1][indices] > 0)
    return positions, strands, truth[indices], replicated

def calculate_sample_weights(counts, replicated):
    weights = np.ones(len(counts))
    positive = counts > 0
    weights[positive] = np.log1p(counts[positive])
    weights[positive] /= weights[positive].mean()
    weights[positive] *= 1 + 2 * replicated[positive]
    weights[positive] /= weights[positive].mean()
    return weights

def fit_probe(sequences, participants, model, assembly):
    rows = list(read_bed_rows(participants / "template.train.bed.gz"))
    core = assembly == "ilPloInte3.2"
    if not set(PROBE_CONTIGS[assembly]) <= {c for c, a, b, s in rows}:
        raise ValueError("missing probe training contigs")
    rng, all_x, all_y, all_replicated = np.random.default_rng(0), [], [], []
    for chrom in tqdm(PROBE_CONTIGS[assembly], desc=f"{assembly}: Training probe", ascii=True):
        selected = [r for r in rows if r[0] == chrom]
        positions, strands, y, replicated = training_samples(
            participants, chrom, len(sequences[chrom]), selected, rng, 120000 if core else 60000
        )
        x = np.empty((len(y), 663 if core else 71), dtype=np.float32)
        starts = np.unique(positions // CHUNK * CHUNK)
        for start in tqdm(starts, desc=f"{assembly}: {chrom} features", ascii=True, leave=False):
            chosen = (positions >= start) & (positions < start + CHUNK)
            values = puffin_features(model, sequences[chrom], int(start),
                                     min(int(start) + CHUNK, len(sequences[chrom])), core)
            x[chosen] = values[strands[chosen], positions[chosen] - start]
        all_x.append(x)
        all_y.append(y)
        all_replicated.append(replicated)
    print(f"{assembly}: Combining probe features...", flush=True)
    x, y, replicated = np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_replicated)
    print(f"{assembly}: Probe matrix ready: {len(y):,} samples, {x.shape[1]} features, {x.nbytes / 2**30:.2f} GB.",
          flush=True)
    parameters = dict(learning_rate=0.1, min_samples_leaf=100, max_bins=63, l2_regularization=10,
                      random_state=0, early_stopping=False, verbose=1)
    occurrence = HistGradientBoostingClassifier(max_iter=360 if core else 120, max_leaf_nodes=127 if core else 15,
                                               class_weight=None if core else "balanced", **parameters)
    strength = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, **parameters)
    fit_options = {}
    if core:
        occurrence = make_pipeline(ColumnTransformer([("local", "passthrough", list(range(58, x.shape[1])))]),
                                   occurrence)
        strength = make_pipeline(ColumnTransformer([("local", "passthrough", list(range(58, x.shape[1])))]), strength)
        fit_options["histgradientboostingclassifier__sample_weight"] = calculate_sample_weights(y, replicated)
    print(f"{assembly}: Fitting occurrence model...", flush=True)
    occurrence.fit(x, y > 0, **fit_options)
    print(f"{assembly}: Fitting strength model on {(y > 0).sum():,} positive samples...", flush=True)
    strength.fit(x[y > 0], np.log1p(y[y > 0]))
    print(f"{assembly}: Probe training complete.", flush=True)
    return occurrence, strength, float(np.log1p(y.max()))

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
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"checkpoint checksum mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DilatedProfileCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()

def load_moth(path, device, checksum=MOTH_SHA256):
    return load_checkpoint(path, checksum, device)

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

def train_checkpoint(path, sequences, participants, device):
    rows = list(read_bed_rows(participants / "template.train.bed.gz"))
    if not set(MOTH_TRAIN_CONTIGS) <= {chrom for chrom, start, stop, strand in rows}:
        raise ValueError("missing Moth training contigs")
    rng = np.random.default_rng(0)
    chroms, positions, strands, counts, replicated = [], [], [], [], []
    for chrom in tqdm(MOTH_TRAIN_CONTIGS, desc="Moth: Collecting training examples", ascii=True):
        selected = [row for row in rows if row[0] == chrom]
        position, strand, count, shared = training_samples(
            participants, chrom, len(sequences[chrom]), selected, rng, 120000
        )
        chroms.append(np.repeat(chrom, len(count)))
        positions.append(position)
        strands.append(strand)
        counts.append(count.astype(np.float32))
        replicated.append(shared)
    chroms, positions, strands, counts, replicated = map(
        np.concatenate, (chroms, positions, strands, counts, replicated)
    )
    max_log = float(np.log1p(counts.max()))
    torch.manual_seed(0)
    model = DilatedProfileCNN().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    permutation = np.random.default_rng(0).permutation(len(counts))
    batch_size = 128
    for step, start in enumerate(tqdm(range(0, len(counts), batch_size), desc="Moth: Training", ascii=True)):
        indices = permutation[start:start + batch_size]
        x = torch.from_numpy(encode_profile_examples(
            sequences, chroms[indices], positions[indices], strands[indices], model.radius
        )).to(device)
        y = torch.from_numpy(counts[indices]).to(device)
        shared = torch.from_numpy(replicated[indices]).to(device)
        loss = calculate_profile_loss(model(x), y, shared, max_log)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 250 == 0:
            tqdm.write(f"Moth: step {step}, loss {float(loss.detach().cpu()):.6f}")
    identity = {
        "code_sha256": "43add830c2b50aab65ad10ed174232630b0f3c3b0073b5962c21c37fc0e599e8",
        "train": list(MOTH_TRAIN_CONTIGS), "validation": "NC_071322.1", "audit": "NC_071313.1",
        "seed": 0, "epochs": 1, "batch_size": batch_size, "channels": 48,
        "dilations": [2**power for power in range(10)], "receptive_field": 2067,
        "architecture": "residual-dilated-profile", "torch": str(torch.__version__),
        "manifest": "dac63ee887b0e8e6f6e92f1609cdb6c7b97acb2b5db49eea09cd760ff5e8cbef",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as temporary:
        temporary_path = os.path.join(temporary, "model.pt")
        torch.save({"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    "identity": identity}, temporary_path)
        os.replace(temporary_path, path)

@torch.inference_mode()
def predict_moth(model, sequence, start, stop):
    radius = model.radius
    encoded = np.zeros((1, 4, stop - start + 2 * radius), dtype=np.float32)
    left, right = max(0, start - radius), min(len(sequence), stop + radius)
    bases = sequence[left:right]
    valid = bases < 4
    encoded[0, bases[valid], np.flatnonzero(valid) + left - (start - radius)] = 1
    x = torch.from_numpy(encoded).to(next(model.parameters()).device)
    raw = model(torch.cat((x, x.flip([1, 2])), 0))[:, 0, radius:radius + stop - start]
    scores = torch.sigmoid(raw).cpu().numpy()
    return np.rint(np.stack((scores[0], scores[1, ::-1])) * 100000).astype(np.int32)

def predict_chunk_scores(sequence, start, stop, model, probe, assembly, selected=None):
    if isinstance(model, DilatedProfileCNN):
        return predict_moth(model, sequence, start, stop)
    if probe is None:
        scores = predict_chunk(model, sequence, start, stop).astype(np.float64)
        scores /= 1 + scores
        return np.rint(scores * 100_000).astype(np.int32)
    occurrence, strength, upper = probe
    core = assembly == "ilPloInte3.2"
    x = puffin_features(model, sequence, start, stop, core).reshape(-1, 663 if core else 71)
    if selected is not None:
        x = x[selected.reshape(-1)]
    scores = occurrence.predict_proba(x)[:, 1]
    if not core:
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

def run_model(dataset, output_path):
    dataset_name = dataset.name
    participants = dataset / "for_participants"
    print(f"Loading {dataset_name} genome...", flush=True)
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz")
    print(f"Loaded {dataset_name} genome: {len(sequences):,} sequences.", flush=True)
    if dataset_name in PROFILE_RUNS or dataset_name in PROBE_CONTIGS or dataset_name in (
            "cgigas_uk_roslin_v1", "sSquSuc5.hap2"):
        rows = list(read_bed_rows(participants / "template.test.bed.gz"))
        train = {c for c, a, b, s in read_bed_rows(participants / "template.train.bed.gz")}
        if train & {c for c, a, b, s in rows}:
            raise ValueError("training and test contigs overlap")
        if dataset_name in PROFILE_RUNS:
            run_tag, checksum = PROFILE_RUNS[dataset_name]
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            checkpoint = PROJECT_DIR / "data" / "checkpoints" / f"{run_tag}.pt"
            model = load_moth(checkpoint, device, checksum)
            if model is None:
                print(f"Training pinned {run_tag} on {device}...", flush=True)
                train_checkpoint(checkpoint, sequences, participants, device)
                model = load_moth(checkpoint, device, checksum)
            else:
                print(f"Loaded pinned {run_tag} on {device} without retraining.", flush=True)
            return write_puffin(sequences, rows, model, None, dataset_name, output_path)
        print(f"Loading Puffin checkpoint for {dataset_name}...", flush=True)
        model = load_puffin(PROJECT_DIR / "data" / "pretrained")
        print(f"Loaded Puffin checkpoint for {dataset_name}.", flush=True)
        probe = fit_probe(sequences, participants, model, dataset_name) if dataset_name in PROBE_CONTIGS else None
        print(f"Writing {dataset_name} predictions...", flush=True)
        return write_puffin(sequences, rows, model, probe, dataset_name, output_path)
    core_scores, flank_scores = fit_model(
        sequences, participants / "template.train.bed.gz", find_replicate_paths(participants), dataset_name
    )
    print(f"Writing {dataset_name} predictions...", flush=True)
    return write_predictions(
        sequences, participants / "template.test.bed.gz", core_scores, flank_scores, output_path
    )

def get_dataset(data_root, assembly):
    dataset = data_root / "extracted" / assembly
    if not check_dataset(dataset):
        raise ValueError(f"missing or incomplete prepared dataset: {dataset}; run prepare.py")
    return dataset

def build_predictions(data_root, output_dir, assemblies=ASSEMBLIES):
    for assembly in assemblies:
        destination = data_root / "predictions" / PROFILE_RUNS[assembly][0] if assembly in PROFILE_RUNS else output_dir
        output_path = destination / f"{assembly}.predictions.npy"
        line_count = run_model(get_dataset(data_root, assembly), output_path)
        print(f"{assembly}\t{line_count}\t{output_path}\n")

def train_models(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1 or argv and argv[0] not in SPECIES_ASSEMBLIES:
        print(f"usage: train.py [{'|'.join(SPECIES_ASSEMBLIES)}]", file=sys.stderr)
        return 2
    assemblies = ASSEMBLIES if not argv else (SPECIES_ASSEMBLIES[argv[0]],)
    data_root = PROJECT_DIR / "data"
    try:
        torch.set_num_threads(4)
        build_predictions(data_root, data_root / "predictions" / RUN_TAG, assemblies)
    except (OSError, ValueError, requests.RequestException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(train_models())
