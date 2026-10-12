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
from sklearn.ensemble import HistGradientBoostingRegressor
from tqdm import tqdm

from common import (BORZOI_HASHES, BORZOI_TARGETS_SHA256, DNABERT_HASHES, PROFILE_RUNS,
                    PROJECT_DIR, SPECIES_ASSEMBLIES, calculate_run_tag, print_error, print_success, print_warning)
from prepare import ASSEMBLIES, check_dataset, find_replicate_paths

BASE_COUNT = 4  # A, C, G, and T are the encoded bases; larger codes mean unknown.
UNKNOWN_BASE = 255  # Preserve unknown bases outside the valid four-code alphabet.
BASE_TRANSLATION = bytes.maketrans(bytes(range(BASE_COUNT + 1)), b"ACGTN")  # Unknown bases become N for DNABERT.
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

def load_fasta(path, preserve_case=False, contigs=None):
    sequences = {}
    seen = set()
    name = None
    chunks = []
    def store_sequence():
        if name is None:
            return
        if name in seen:
            raise ValueError(f"duplicate FASTA sequence {name!r}")
        seen.add(name)
        if contigs is None or name in contigs:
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
            elif contigs is None or name in contigs:
                chunks.append(line)
    store_sequence()
    if not sequences:
        raise ValueError(f"{path}: no FASTA sequences")
    return sequences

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

# Profile CNN: dogfish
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
    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.output(F.gelu(x))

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
    def __init__(self, local_channels=64, tower=(96, 128, 160, 192)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(6, local_channels, 11, padding=5),
                                  nn.BatchNorm1d(local_channels), nn.GELU())
        self.local = nn.Sequential(MultiScaleResidualBlock(local_channels, 1),
                                   MultiScaleResidualBlock(local_channels, 2))
        self.down = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.up = nn.ModuleList()
        previous = local_channels
        for channels in tower:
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

class RegionalAttentionBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels)
        self.pointwise = nn.Conv1d(channels, channels, 1)
        self.norm = nn.GroupNorm(8, channels)
    def forward(self, x):
        return F.gelu(x + self.norm(self.pointwise(self.depthwise(x))))

class SinusoidalAttentionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = MultiScaleCNN()
        self.regional = nn.Sequential(nn.Conv1d(6, 32, 15, stride=16, padding=7), nn.GroupNorm(8, 32), nn.GELU(),
                                      nn.Conv1d(32, 64, 9, stride=4, padding=4), nn.GroupNorm(8, 64), nn.GELU(),
                                      nn.Conv1d(64, 96, 9, stride=4, padding=4), nn.GroupNorm(8, 96), nn.GELU(),
                                      nn.Conv1d(96, 96, 9, padding=4), nn.GroupNorm(8, 96), nn.GELU(),
                                      *(RegionalAttentionBlock(96, d) for d in (1, 2, 4, 8, 16, 32, 64, 128)))
        self.context = nn.Conv1d(96, 128, 1)
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)
        self.query = nn.Conv1d(64, 96, 1)
        self.attention = nn.MultiheadAttention(96, 4, batch_first=True)
        self.normalization = nn.LayerNorm(96)
        self.register_buffer("key_position", calculate_center_positions(512))
        self.register_buffer("query_position", calculate_center_positions(32))
    def forward(self, local, broad):
        hidden = self.local.local(self.local.stem(local))
        fused = hidden
        for down, blocks, up in zip(self.local.down, self.local.blocks, self.local.up):
            hidden = blocks(down(hidden))
            fused = fused + F.interpolate(up(hidden), size=8192, mode="linear", align_corners=False)
        keys = self.regional(broad).transpose(1, 2) + self.key_position
        queries = self.query(F.avg_pool1d(fused, 256, stride=256)).transpose(1, 2) + self.query_position
        known = F.avg_pool1d(broad[:, :4].sum(1, keepdim=True), 256, stride=256)[:, 0] > 0
        known[:, 240:272] = True
        retrieved, _ = self.attention(queries, keys, keys, key_padding_mask=~known, need_weights=False)
        center = self.normalization(retrieved + keys[:, 240:272]).transpose(1, 2)
        scale, shift = self.context(F.interpolate(center, size=8192, mode="linear", align_corners=False)).chunk(2, 1)
        return self.local.head(fused * (1 + scale.tanh()) + shift)[:, 0, 512:-512]

def calculate_center_positions(tokens):
    offsets = torch.arange(tokens, dtype=torch.float32) - (tokens - 1) / 2
    angles = offsets[:, None] * 10000 ** (-torch.arange(0, 96, 2, dtype=torch.float32) / 96)
    values = torch.empty(1, tokens, 96)
    values[0, :, 0::2], values[0, :, 1::2] = angles.sin(), angles.cos()
    return values

class ProfileCoverageCNN(MultiScaleCNN):
    def __init__(self, local_channels=64, tower=(96, 128, 160, 192)):
        super().__init__(local_channels, tower)
        self.crop = MULTISCALE_CROP
        self.coverage = nn.Sequential(nn.Linear(2 * local_channels + 1, local_channels), nn.GELU(),
                                      nn.Linear(local_channels, 1))
        nn.init.zeros_(self.coverage[-1].weight)
        nn.init.zeros_(self.coverage[-1].bias)
    def encode(self, x):
        length = x.shape[-1]
        local = self.local(self.stem(x))
        fused = local
        hidden = local
        for down, blocks, up in zip(self.down, self.blocks, self.up):
            hidden = blocks(down(hidden))
            fused = fused + F.interpolate(up(hidden), size=length, mode="linear", align_corners=False)
        return fused, self.head(fused).squeeze(1)
    def forward(self, x, mask, return_summary=False):
        if mask.shape != (x.shape[0], 2, x.shape[-1] - 2 * MULTISCALE_CROP) or not mask.flatten(1).any(dim=1).all():
            raise ValueError("profile mask must cover at least one output site per window")
        plus_features, plus_logits = self.encode(x)
        minus_features, minus_logits = self.encode(reverse_complement_multiscale(x))
        segment = slice(MULTISCALE_CROP, -MULTISCALE_CROP)
        features = torch.stack((plus_features[:, :, segment], minus_features.flip(-1)[:, :, segment]), dim=1)
        logits = torch.stack((plus_logits[:, segment], minus_logits.flip(-1)[:, segment]), dim=1)
        masked_logits = logits.masked_fill(~mask, -torch.inf)
        base_total = torch.logsumexp(masked_logits.flatten(1), dim=1)
        pooled = (features * mask[:, :, None]).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)[:, :, None]
        coverage_input = torch.cat((pooled.flatten(1), torch.log1p(mask.sum(dim=(1, 2)).float())[:, None]), dim=1)
        residual = self.coverage(coverage_input).squeeze(1)
        log_total = base_total + residual
        log_rate = masked_logits + residual[:, None, None]
        if return_summary:
            summary = torch.cat((coverage_input, base_total[:, None], residual[:, None],
                                 F.softplus(log_total)[:, None]), dim=1)
            return log_rate, log_total, summary
        return log_rate, log_total

class HierarchicalProfileCNN(ProfileCoverageCNN):
    def __init__(self):
        super().__init__()
        self.bin_head = nn.Sequential(nn.Linear(129, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.bin_head[-1].weight)
        nn.init.zeros_(self.bin_head[-1].bias)
    def forward(self, x, mask, return_summary=False, return_bins=False):
        length = x.shape[-1] - 2 * MULTISCALE_CROP
        if mask.shape != (x.shape[0], 2, length) or length % 256 or not mask.flatten(1).any(dim=1).all():
            raise ValueError("hierarchical profile requires observed sites and complete bins")
        plus_features, plus_logits = self.encode(x)
        minus_features, minus_logits = self.encode(reverse_complement_multiscale(x))
        segment = slice(MULTISCALE_CROP, -MULTISCALE_CROP)
        features = torch.stack((plus_features[:, :, segment], minus_features.flip(-1)[:, :, segment]), dim=1)
        logits = torch.stack((plus_logits[:, segment], minus_logits.flip(-1)[:, segment]), dim=1)
        masked_logits = logits.masked_fill(~mask, -torch.inf)
        batch, _, channels, _ = features.shape
        bins = length // 256
        grouped_mask = mask.reshape(batch, 2, bins, 256)
        grouped_features = features.reshape(batch, 2, channels, bins, 256)
        pooled = ((grouped_features * grouped_mask[:, :, None]).sum(dim=-1) /
                  grouped_mask.sum(dim=-1).clamp_min(1)[:, :, None])
        pooled = pooled.permute(0, 3, 1, 2).reshape(batch, bins, 2 * channels)
        bin_input = torch.cat((pooled, torch.log1p(grouped_mask.sum(dim=(1, 3)).float())[:, :, None]), dim=-1)
        correction = self.bin_head(bin_input).squeeze(-1)
        bin_logits = masked_logits.reshape(batch, 2, bins, 256).permute(0, 2, 1, 3)
        base_bin_total = torch.logsumexp(bin_logits.reshape(batch, bins, 512), dim=-1)
        base_total = torch.logsumexp(base_bin_total, dim=1)
        normalization = torch.logsumexp(base_bin_total + correction, dim=1) - base_total
        bin_adjustment = correction - normalization[:, None]
        global_pooled = ((features * mask[:, :, None]).sum(dim=-1) /
                         mask.sum(dim=-1).clamp_min(1)[:, :, None])
        coverage_input = torch.cat((global_pooled.flatten(1),
                                    torch.log1p(mask.sum(dim=(1, 2)).float())[:, None]), dim=1)
        residual = self.coverage(coverage_input).squeeze(1)
        log_total = base_total + residual
        log_rate = masked_logits + bin_adjustment.repeat_interleave(256, dim=1)[:, None] + residual[:, None, None]
        if return_bins:
            return log_rate, log_total, base_bin_total + bin_adjustment + residual[:, None]
        if return_summary:
            summary = torch.cat((coverage_input, base_total[:, None], residual[:, None],
                                 F.softplus(log_total)[:, None]), dim=1)
            return log_rate, log_total, summary
        return log_rate, log_total

def calculate_profile_coverage_loss(log_rate, log_total, counts, mask):
    total_counts = counts.float().sum(dim=(1, 2))
    log_profile = torch.where(mask, log_rate - log_total[:, None, None], 0)
    profile_per_window = -(counts.float() * log_profile).sum(dim=(1, 2)) / total_counts.clamp_min(1)
    positive = total_counts > 0
    profile = profile_per_window[positive].mean() if positive.any() else log_total.sum() * 0
    coverage = F.smooth_l1_loss(F.softplus(log_total), torch.log1p(total_counts))
    return profile + coverage

def calculate_hierarchical_profile_loss(log_rate, log_total, bin_log_total, counts, mask):
    profile = calculate_profile_coverage_loss(log_rate, log_total, counts, mask)
    grouped = counts.reshape(counts.shape[0], 2, -1, 256)
    bin_counts = grouped.sum(dim=(1, 3))
    observed = mask.reshape(mask.shape[0], 2, -1, 256).any(dim=(1, 3))
    total_counts = bin_counts.sum(dim=1)
    log_shape = torch.where(observed, bin_log_total - log_total[:, None], 0)
    per_window = -(bin_counts * log_shape).sum(dim=1) / total_counts.clamp_min(1)
    positive = total_counts > 0
    bin_profile = per_window[positive].mean() if positive.any() else log_total.sum() * 0
    bin_coverage = F.smooth_l1_loss(F.softplus(bin_log_total[observed]), torch.log1p(bin_counts[observed]))
    return profile + 0.5477659726 * bin_profile + 1.2437190791 * bin_coverage

def create_multiscale_model(profile, wide=False):
    if wide:
        return (ProfileCoverageCNN(128, (192, 256, 320, 384)) if profile else
                MultiScaleCNN(128, (192, 256, 320, 384)))
    return HierarchicalProfileCNN() if profile else MultiScaleCNN()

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
    if name in (PROFILE_RUNS[assembly].get("multiscale"), PROFILE_RUNS[assembly].get("profile"),
                PROFILE_RUNS[assembly].get("wide_multiscale"), PROFILE_RUNS[assembly].get("wide_profile"),
                PROFILE_RUNS[assembly].get("attention")):
        recipe.update(batch_size=4, length=MULTISCALE_LENGTH, crop=MULTISCALE_CROP,
                      minimum_steps=(24000 if name in (PROFILE_RUNS[assembly].get("profile"),
                                                        PROFILE_RUNS[assembly].get("wide_profile"),
                                                        PROFILE_RUNS[assembly].get("wide_multiscale")) else
                                     64000 if assembly in ("Ofas_2.0", "sSquSuc5.hap2") else
                                     24000 if assembly == "ilPloInte3.2" else 12000),
                      learning_rate=0.002, weight_decay=0.01)
        if name in (PROFILE_RUNS[assembly].get("profile"), PROFILE_RUNS[assembly].get("wide_profile")):
            parent = "wide_multiscale" if name == PROFILE_RUNS[assembly].get("wide_profile") else "multiscale"
            recipe["parent"] = verify_checkpoint(PROJECT_DIR / "data/checkpoints" /
                                                 PROFILE_RUNS[assembly][parent])
        if name == PROFILE_RUNS[assembly].get("attention"):
            recipe.update(broad_length=131072, position_encoding="sinusoidal", minimum_steps=24000)
        if name == PROFILE_RUNS[assembly].get("wide_profile"):
            recipe["positive_jitter"] = 2048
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
        budget = 6
        count = len(train[assembly])
        positive_samples_per_contig = 30000
        negative_samples_per_contig = 120000
        min_samples_per_contig = 1
        recipe.update(positives=min(positive_samples_per_contig,
                      max(min_samples_per_contig, positive_samples_per_contig * budget // count)),
                      negatives=min(negative_samples_per_contig,
                      max(min_samples_per_contig, negative_samples_per_contig * budget // count)), batch_size=128,
                      learning_rate=0.0003, weight_decay=0.0001, flank_mask=False, strength_rank=False)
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

def calculate_multiscale_device(length=MULTISCALE_LENGTH, profile=False, wide=False, attention=False):
    if not torch.backends.mps.is_available():
        return "cuda" if torch.cuda.is_available() else "cpu"
    times = {}
    for device in ("cpu", "mps"):
        model = (SinusoidalAttentionCNN() if attention else create_multiscale_model(profile, wide)).to(device).eval()
        x = torch.zeros(4, 6, length, device=device)
        mask = torch.ones(4, 2, length - 2 * MULTISCALE_CROP, dtype=torch.bool, device=device)
        broad = None
        if attention:
            broad = calculate_multiscale_code_table(device)[torch.arange(131072, device=device) % 9].T[None]
            broad = broad.repeat(4, 1, 1)
            x = broad[:, :, 61440:69632]
        with torch.inference_mode():
            for _ in range(2):
                model(x, broad) if attention else model(x, mask) if profile else model(x)
            if device == "mps":
                torch.mps.synchronize()
            started = time.perf_counter()
            model(x, broad) if attention else model(x, mask) if profile else model(x)
            if device == "mps":
                torch.mps.synchronize()
        times[device] = time.perf_counter() - started
        del model, x, mask, broad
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
    profile = any(path.name in (run.get("profile"), run.get("wide_profile")) for run in PROFILE_RUNS.values())
    wide = any(path.name in (run.get("wide_multiscale"), run.get("wide_profile")) for run in PROFILE_RUNS.values())
    attention = any(path.name == run.get("attention") for run in PROFILE_RUNS.values())
    counts, masks, blocks, positives = collect_multiscale_training_data(sequences, participants)
    rng = np.random.default_rng(recipe["seed"])
    rng.shuffle(blocks)
    recipe["steps"] = max(recipe["minimum_steps"], (len(blocks) + 1) // 2)
    recipe["device"] = str(device)
    torch.manual_seed(recipe["seed"])
    model = (SinusoidalAttentionCNN() if attention else create_multiscale_model(profile, wide)).to(device)
    if profile:
        parent = torch.load(path.with_name(recipe["parent"]), map_location="cpu", weights_only=True)
        loaded = model.load_state_dict(parent["state_dict"], strict=False)
        missing = {"coverage.0.weight", "coverage.0.bias", "coverage.2.weight", "coverage.2.bias"}
        if not wide:
            missing.update({"bin_head.0.weight", "bin_head.0.bias", "bin_head.2.weight", "bin_head.2.bias"})
        if set(loaded.missing_keys) != missing or loaded.unexpected_keys:
            raise ValueError("profile parent checkpoint differs")
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=recipe["learning_rate"],
                                                    total_steps=recipe["steps"], pct_start=0.05)
    resume = path.with_suffix(".resume.pt")
    metadata = resume.with_suffix(".json")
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
        metadata.write_text(json.dumps({"recipe": recipe, "completed": completed}, sort_keys=True))
    table = calculate_multiscale_code_table(device)
    model.train()
    for step in tqdm(range(completed, recipe["steps"]), desc=f"{path.stem}", ascii=True):
        selected = [blocks[(step * 2 + index) % len(blocks)] for index in range(2)]
        selected += [(chrom, max(0, position - MULTISCALE_STRIDE // 2 +
                                  (rng.integers(-2048, 2049) if "positive_jitter" in recipe else 0)))
                     for chrom, position in (positives[rng.integers(len(positives))] for _ in range(2))]
        length = 131072 if attention else MULTISCALE_LENGTH
        crop = (length - MULTISCALE_STRIDE) // 2
        batch = [calculate_multiscale_window(sequences[chrom], counts[chrom], masks[chrom], start - crop, length)
                 for chrom, start in selected]
        codes, targets, valid = (np.stack([item[index] for item in batch]) for index in range(3))
        x = table[torch.from_numpy(codes).to(device).long()].permute(0, 2, 1)
        y = torch.from_numpy(targets).to(device)
        mask = torch.from_numpy(valid).to(device)
        if attention:
            local = x[:, :, 61440:69632]
            plus = model(local, x)
            minus = model(reverse_complement_multiscale(local), reverse_complement_multiscale(x)).flip(-1)
            loss = 0.5 * (calculate_multiscale_loss(plus, y[:, 0, crop:-crop], mask[:, 0, crop:-crop]) +
                          calculate_multiscale_loss(minus, y[:, 1, crop:-crop], mask[:, 1, crop:-crop]))
        elif profile:
            valid = mask[:, :, MULTISCALE_CROP:-MULTISCALE_CROP]
            targets = y[:, :, MULTISCALE_CROP:-MULTISCALE_CROP] * valid
            if wide:
                log_rate, log_total = model(x, valid)
                loss = calculate_profile_coverage_loss(log_rate, log_total, targets, valid)
            else:
                log_rate, log_total, bin_log_total = model(x, valid, return_bins=True)
                loss = calculate_hierarchical_profile_loss(log_rate, log_total, bin_log_total, targets, valid)
        else:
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
        if (step + 1) % 5000 == 0:
            temporary = resume.with_suffix(".partial.pt")
            torch.save({"recipe": recipe, "completed": step + 1, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng_state": json.dumps(rng.bit_generator.state)}, temporary)
            temporary.replace(resume)
            partial_metadata = metadata.with_suffix(".partial.json")
            partial_metadata.write_text(json.dumps({"recipe": recipe, "completed": step + 1}, sort_keys=True))
            partial_metadata.replace(metadata)
    save_checkpoint(path, model, recipe)
    resume.unlink(missing_ok=True)
    metadata.unlink(missing_ok=True)
    metadata.with_suffix(".partial.json").unlink(missing_ok=True)

@torch.inference_mode()
def calculate_profile_tile(model, table, sequence, mask, start, device):
    valid = np.zeros((1, 2, MULTISCALE_STRIDE), dtype=np.bool_)
    size = min(MULTISCALE_STRIDE, len(sequence) - start)
    left, right = max(0, start), min(start + size, len(sequence))
    valid[0, :, left - start:right - start] = mask[:, left:right]
    codes, _, _ = calculate_multiscale_window(sequence, None, None, start - MULTISCALE_CROP)
    x = table[torch.from_numpy(codes).to(device).long()].T[None]
    rate, total, summary = model(x, torch.from_numpy(valid).to(device), return_summary=True)
    return rate[0, :, :size].float().cpu().numpy(), float(total[0]), summary[0].float().cpu().numpy()

def calculate_profile_device_drift(model, table, tree, sequence, mask, device):
    start = next(start for start in range(0, len(sequence), MULTISCALE_STRIDE)
                 if mask[:, start:start + MULTISCALE_STRIDE].any())
    cpu = calculate_profile_tile(copy.deepcopy(model).cpu(), calculate_multiscale_code_table("cpu"),
                                 sequence, mask, start, "cpu")
    accelerated = calculate_profile_tile(model, table, sequence, mask, start, device)
    valid = mask[:, start:start + cpu[0].shape[-1]]
    corrected = [calculate_adjusted_profile_rate(rate, total, summary, tree.predict(summary[None])[0])
                 if tree is not None else rate for rate, total, summary in (cpu, accelerated)]
    scores = [np.rint(SCORE_SCALE / (1 + np.exp(-np.clip(rate[valid], -20, 15)))).astype(np.int32)
              for rate in corrected]
    return max(float(np.max(np.abs(cpu[0][valid] - accelerated[0][valid]))),
               float(np.max(np.abs(cpu[2] - accelerated[2]))),
               float(np.max(np.abs(scores[0] - scores[1]))) / SCORE_SCALE)

def calculate_adjusted_profile_rate(rate, total, summary, correction):
    corrected = max(float(summary[-1]) + float(correction), 0.01)
    adjusted_total = corrected + np.log1p(-np.exp(-corrected))
    return rate + adjusted_total - total

def train_moth_regional_tree(path, sequences, participants, device):
    train = list(dict.fromkeys(chrom for chrom, _, _, _ in
                               read_bed_rows(participants / "template.train.bed.gz")))
    test = {chrom for chrom, _, _, _ in read_bed_rows(participants / "template.test.bed.gz")}
    if not train or set(train) & test:
        raise ValueError("moth regional tree training overlaps test or is empty")
    counts, masks, blocks, _ = collect_multiscale_training_data(sequences, participants)
    if set(chrom for chrom, _ in blocks) != set(train):
        raise ValueError("moth regional tree misses a training contig")
    profile_path = path.with_name(PROFILE_RUNS["ilPloInte3.2"]["profile"])
    checkpoint = torch.load(profile_path, map_location="cpu", weights_only=True)
    model = create_multiscale_model(True).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    table = calculate_multiscale_code_table(device)
    features, labels = [], []
    for chrom, start in tqdm(blocks, desc="Moth: Regional tree features", ascii=True):
        _, _, summary = calculate_profile_tile(model, table, sequences[chrom], masks[chrom], start, device)
        observed = (counts[chrom][:, start:start + MULTISCALE_STRIDE] *
                    masks[chrom][:, start:start + MULTISCALE_STRIDE]).sum()
        features.append(summary)
        labels.append(np.log1p(float(observed)) - float(summary[-1]))
    parameters = {"max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 50,
                  "learning_rate": 0.05, "l2_regularization": 10, "early_stopping": False, "random_state": 41}
    tree = HistGradientBoostingRegressor(**parameters)
    tree.fit(np.stack(features), np.asarray(labels, dtype=np.float32))
    recipe = {"version": PROFILE_RUNS["ilPloInte3.2"]["version"], "checkpoint": path.name,
              "parent": profile_path.name, "train": train,
              "tiles": len(blocks), "tree": parameters, "device": str(device)}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.joblib")
    joblib.dump(tree, partial)
    path.with_suffix(".json").write_text(json.dumps({"recipe": recipe}, sort_keys=True))
    partial.replace(path)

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

def train_checkpoint(path, sequences, participants, device, species):
    recipe = calculate_checkpoint_recipe(path.name)
    contigs = next(iter(recipe["train"].values()))
    chroms, positions, strands, counts, replicated = collect_training_samples(
        sequences, participants, contigs, recipe["positives"], recipe["negatives"]
    )
    max_log = float(np.log1p(counts.max()))
    torch.manual_seed(0)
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
        raw = model(torch.from_numpy(encoded).to(device))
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
def calculate_profile_scores(model, sequence, start, stop):
    radius = model.radius
    encoded = np.zeros((1, BASE_COUNT, stop - start + 2 * radius), dtype=np.float32)
    left, right = max(0, start - radius), min(len(sequence), stop + radius)
    bases = calculate_plain_bases(sequence[left:right])
    valid = bases < BASE_COUNT
    encoded[0, bases[valid], np.flatnonzero(valid) + left - (start - radius)] = 1
    x = torch.from_numpy(encoded).to(next(model.parameters()).device)
    x = torch.cat((x, x.flip([1, 2])), 0)
    raw = model(x)[:, :, radius:radius + stop - start]
    occurrence = torch.sigmoid(raw[:, 0])
    scores = torch.stack((occurrence, occurrence * torch.sigmoid(raw[:, 1]))).cpu().numpy()
    scores[:, 1] = scores[:, 1, ::-1]
    return scores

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

def check_checkpoints(run):
    return all((PROJECT_DIR / "data/checkpoints" / run[key]).is_file()
               for key in ("cnn", "dnabert", "multiscale", "profile", "regional_tree", "wide_multiscale",
                           "wide_profile", "attention") if key in run)

def prepare_checkpoints(run, assembly, sequences, participants, device):
    for key in ("cnn", "dnabert", "multiscale", "profile", "wide_multiscale", "wide_profile", "attention"):
        if key not in run:
            continue
        path = PROJECT_DIR / "data/checkpoints" / run[key]
        if not path.is_file():
            training_device = (calculate_multiscale_device(attention=True) if key == "attention" else
                               calculate_multiscale_device(wide=True) if key == "wide_multiscale" else device)
            print(f"Training missing {path.name} on {training_device}...", flush=True)
            torch.set_num_threads(4)
            if key in ("multiscale", "profile", "wide_multiscale", "wide_profile", "attention"):
                train_multiscale_checkpoint(path, sequences, participants, training_device)
            elif key == "dnabert":
                train_dnabert_checkpoint(path, assembly, sequences, training_device)
            else:
                train_checkpoint(path, sequences, participants, training_device, run["species"].title())
        verify_checkpoint(path)
    if "regional_tree" in run:
        path = PROJECT_DIR / "data/checkpoints" / run["regional_tree"]
        if not path.is_file():
            print(f"Training missing {path.name} on {device}...", flush=True)
            train_moth_regional_tree(path, sequences, participants, device)
        verify_checkpoint(path)

def load_fusion(run, assembly, device):
    data = PROJECT_DIR / "data"
    for key in ("cnn", "dnabert"):
        verify_checkpoint(data / "checkpoints" / run[key])
    tokenizer, base = load_dnabert(data / "pretrained/dnabert2-7bce263")
    saved = torch.load(data / "checkpoints" / run["dnabert"], map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    base.load_state_dict({k.removeprefix("base."): v for k, v in state.items() if k.startswith("base.")})
    prefix = f'heads.{assembly.replace(".", "_")}.'
    head = nn.Linear(DNABERT_HIDDEN, 2)
    head.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    print_success(f'Found checkpoint: {data / "checkpoints" / run["dnabert"]}')
    models = {"bert": SimpleNamespace(base=base.to(device).eval(), head=head.to(device).eval()),
              "tokenizer": tokenizer, "cnn": load_checkpoint(data / "checkpoints" / run["cnn"], device),
              "puffin": load_puffin(data / "pretrained")}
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
        tokens = tokenizer(windows, padding="longest", truncation=True, max_length=DNABERT_TOKEN_LIMIT,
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

def calculate_score_bins(values, step):
    return np.rint(values / step).astype(np.int32) * step if step > 1 else values

# Dogfish: Puffin, CNN, and DNABERT
def calculate_dogfish_fusion(cnn, bert, puffin):
    missing = np.isnan(bert[0])
    bert = bert.copy()
    bert[:, missing] = quantize_scores(cnn).astype(np.float32)[:, missing]
    occurrence, joint = quantize_scores(bert)
    strength = np.divide(joint, occurrence, out=np.zeros_like(joint), where=occurrence > 0)
    cross = quantize_scores(np.sqrt(quantize_scores(cnn[0]) * occurrence) * np.clip(strength, 0, 1))
    return np.rint(np.clip(np.sqrt(puffin * cross), 0, 1) * SCORE_SCALE).astype(np.int32)

def calculate_dogfish_blend(fusion, direct):
    return np.rint(np.sqrt(fusion.astype(np.float64) * direct)).astype(np.int32)

# Dogfish: profile CNN, DNABERT, and Puffin
def calculate_dogfish_block(models, sequence, start, stop, device):
    cnn = calculate_profile_scores(models["cnn"], sequence, start, stop)
    bert = predict_dnabert(models["bert"], models["tokenizer"], sequence, start, stop, device)
    puffin = predict_chunk(models["puffin"], sequence, start, stop).astype(np.float64)
    puffin = quantize_scores(puffin / (1 + puffin))
    return calculate_dogfish_fusion(cnn, bert, puffin)

@torch.inference_mode()
def calculate_multiscale_block(models, run, sequence, start, stop, device, mask=None):
    if "profile" in run:
        if mask is None:
            raise ValueError("profile requires the complete template mask")
        rate, total, summary = calculate_profile_tile(models["multiscale"], models["table"], sequence, mask,
                                                       start, device)
        observed = np.zeros((2, stop - start), dtype=np.bool_)
        left, right = max(0, start), min(stop, len(sequence))
        observed[:, left - start:right - start] = mask[:, left:right]
        unknown = np.ones(stop - start, dtype=np.bool_)
        unknown[left - start:right - start] = sequence[left:right] == 8
        if not np.isfinite(rate[observed]).all():
            raise ValueError("non-finite profile prediction")
        adjusted = (calculate_adjusted_profile_rate(rate, total, summary,
                                                    models["regional_tree"].predict(summary[None])[0])
                    if "regional_tree" in models else rate)
        if run.get("rank_power"):
            adjusted[~observed] = np.nan
            adjusted[:, unknown] = np.nan
            return adjusted
        scores = np.rint(SCORE_SCALE / (1 + np.exp(-np.clip(adjusted, -20, 15)))).astype(np.int32)
        scores[~observed] = 0
        scores[:, unknown] = 0
        return scores
    if "attention" in run:
        return calculate_attention_block(models, sequence, start, stop, device)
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

@torch.inference_mode()
def calculate_attention_block(models, sequence, start, stop, device):
    device = next(models["attention"].parameters()).device
    codes, _, _ = calculate_multiscale_window(sequence, None, None, start - 61952, 131072)
    broad = calculate_multiscale_code_table(device)[torch.from_numpy(codes).to(device).long()].T[None]
    local = broad[:, :, 61440:69632]
    model = models["attention"]
    plus = model(local, broad)[0, :stop - start].float().cpu().numpy()
    minus = model(reverse_complement_multiscale(local), reverse_complement_multiscale(broad))[0].flip(-1)[
        :stop - start].float().cpu().numpy()
    values = np.stack((plus, minus))
    if not np.isfinite(values).all():
        raise ValueError("non-finite attention prediction")
    values[:, sequence[start:stop] == 8] = np.nan
    return values

def write_rank_power_scores(source, output_path, alpha, chunk_size=1_000_000, score_step=1):
    rates = np.load(source, mmap_mode="r", allow_pickle=False)
    count = len(rates)
    sorted_path = output_path.with_suffix(".sorted.npy")
    sorted_rates = np.lib.format.open_memmap(sorted_path, mode="w+", dtype=rates.dtype, shape=(count,))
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
            scores[valid] = calculate_score_bins(scores[valid], score_step)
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

# Shared block selection and dogfish Borzoi CAGE
def calculate_block_scores(models, run, sequence, start, stop, device, cache, mask=None):
    if run["species"] != "dogfish":
        return calculate_multiscale_block(models, run, sequence, start, stop, device, mask)
    scores = calculate_dogfish_block(models, sequence, start, stop, device)
    activity = predict_cage(*models["borzoi"], sequence, start, stop, cache)
    scores = np.rint(np.sqrt(scores / SCORE_SCALE * activity) * SCORE_SCALE).astype(np.int32)
    blended = calculate_dogfish_blend(scores, calculate_multiscale_block(models, run, sequence, start, stop, device))
    return calculate_score_bins(blended, run.get("score_step", 1))

# Prediction output and resume cache
def write_fusion(sequences, rows, models, run, output_path, ignore_script_hash=False):
    device = next(models["attention" if "attention" in run else "multiscale"].parameters()).device
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache = output_path.with_suffix(".blocks")
    cache.mkdir(exist_ok=True)
    identity = {"run": run, "rows": rows,
                "code": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                "sequences": {c: hashlib.sha256(sequences[c]).hexdigest() for c in {r[0] for r in rows}}}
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
    raw_rates = run.get("raw_rates", False)
    partial = output_path.with_suffix(".rates.npy" if rank_power else ".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32 if rank_power else np.int32,
                                       shape=(count,))
    block_size = run.get("inference_length", MULTISCALE_LENGTH) - 2 * run.get("inference_crop", MULTISCALE_CROP)
    masks = ({chrom: np.zeros((2, len(sequences[chrom])), dtype=np.bool_) for chrom in {row[0] for row in rows}}
             if "profile" in run else {})
    blocks = {}
    offset = 0
    for chrom, start, stop, strand in rows:
        if strand not in ("+", "-") or not 0 <= start < stop <= len(sequences[chrom]):
            raise ValueError(f"invalid template interval: {chrom}:{start}-{stop}:{strand}")
        if masks:
            masks[chrom][int(strand == "-"), start:stop] = True
        shift = run.get("grid_shift", 0)
        for a in range((start + shift) // block_size * block_size - shift, stop, block_size):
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
                          calculate_block_scores(models, run, sequences[chrom], a, a + length, device, cache / chrom,
                                                 masks.get(chrom)))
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
    if rank_power and not raw_rates:
        finished = output_path.with_suffix(".partial.npy")
        write_rank_power_scores(partial, finished, rank_power, score_step=run.get("score_step", 1))
        finished.replace(output_path)
        partial.unlink()
    else:
        partial.replace(output_path)
    return count

def calculate_moth_blend(tree, profile, attention):
    base = calculate_score_bins(np.rint((tree.astype(np.float64) + profile) / 2).astype(np.int32), 10)
    return (np.rint((0.95 * base.astype(np.float64) + 0.05 * attention) / 10) * 10).astype(np.int32)

def write_moth_predictions(sequences, rows, models, run, output_path, ignore_script_hash=False):
    paths = {name: output_path.with_name(f"{output_path.stem}.{name}.npy")
             for name in ("tree", "grid0", "grid2048", "two-grid-rates", "two-grid-rank", "attention")}
    tree_run = {key: value for key, value in run.items() if key not in ("wide_multiscale", "wide_profile", "attention")}
    tree_run["score_step"] = 1
    write_fusion(sequences, rows, models, tree_run, paths["tree"], ignore_script_hash)
    wide_run = {"species": "moth", "version": run["version"], "multiscale": run["wide_multiscale"],
                "profile": run["wide_profile"], "rank_power": run["rank_power"], "raw_rates": True}
    wide_models = {"multiscale": models["wide_profile"], "table": models["table"]}
    for shift, name in ((0, "grid0"), (2048, "grid2048")):
        write_fusion(sequences, rows, wide_models, {**wide_run, "grid_shift": shift}, paths[name],
                     ignore_script_hash)
    original = np.load(paths["grid0"], mmap_mode="r", allow_pickle=False)
    shifted = np.load(paths["grid2048"], mmap_mode="r", allow_pickle=False)
    if original.shape != shifted.shape:
        raise ValueError("moth inference grids differ")
    count = len(original)
    averaged = np.lib.format.open_memmap(paths["two-grid-rates"], mode="w+", dtype=np.float64, shape=(count,))
    for start in range(0, count, 1_000_000):
        first, second = original[start:start + 1_000_000], shifted[start:start + 1_000_000]
        if not np.array_equal(np.isfinite(first), np.isfinite(second)):
            raise ValueError("moth inference grids cover different positions")
        averaged[start:start + len(first)] = (first.astype(np.float64) + second.astype(np.float64)) / 2
    averaged.flush()
    del averaged, original, shifted
    write_rank_power_scores(paths["two-grid-rates"], paths["two-grid-rank"], run["rank_power"])
    attention_run = {"species": "moth", "version": run["version"], "attention": run["attention"],
                     "rank_power": run["rank_power"]}
    write_fusion(sequences, rows, models, attention_run, paths["attention"], ignore_script_hash)
    tree = np.load(paths["tree"], mmap_mode="r", allow_pickle=False)
    profile = np.load(paths["two-grid-rank"], mmap_mode="r", allow_pickle=False)
    attention = np.load(paths["attention"], mmap_mode="r", allow_pickle=False)
    if tree.shape != profile.shape or tree.shape != attention.shape:
        raise ValueError("moth blend sources differ")
    partial = output_path.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int32, shape=(count,))
    for start in range(0, count, 1_000_000):
        end = min(start + 1_000_000, count)
        output[start:end] = calculate_moth_blend(tree[start:end], profile[start:end], attention[start:end])
    output.flush()
    del output, tree, profile, attention
    partial.replace(output_path)
    for path in paths.values():
        path.unlink()
    return count

# Model loading for the current species run
def load_run_models(run, assembly, device):
    path = PROJECT_DIR / "data/checkpoints" / run.get("profile", run["multiscale"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = create_multiscale_model("profile" in run)
    model.load_state_dict(saved["state_dict"], strict=True)
    models = {"multiscale": model.to(device).eval(), "table": calculate_multiscale_code_table(device)}
    print_success(f"Found checkpoint: {path}")
    if "regional_tree" in run:
        tree_path = PROJECT_DIR / "data/checkpoints" / run["regional_tree"]
        models["regional_tree"] = joblib.load(tree_path)
        print_success(f"Found checkpoint: {tree_path}")
    for key in ("wide_multiscale", "wide_profile"):
        if key in run:
            wide_path = PROJECT_DIR / "data/checkpoints" / run[key]
            saved = torch.load(wide_path, map_location="cpu", weights_only=True)
            wide = create_multiscale_model(key == "wide_profile", wide=True)
            wide.load_state_dict(saved["state_dict"], strict=True)
            models[key] = wide.to(device).eval()
            print_success(f"Found checkpoint: {wide_path}")
    if "attention" in run:
        path = PROJECT_DIR / "data/checkpoints" / run["attention"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = SinusoidalAttentionCNN()
        model.load_state_dict(saved["state_dict"], strict=True)
        attention_device = calculate_multiscale_device(attention=True)
        if attention_device == "mps":
            cpu = {"attention": model.eval(), "table": calculate_multiscale_code_table("cpu")}
            sequence = np.tile(np.arange(9, dtype=np.uint8), 15000)
            reference = calculate_attention_block(cpu, sequence, 0, 7168, torch.device("cpu"))
            accelerated = {"attention": copy.deepcopy(model).to("mps").eval(),
                           "table": calculate_multiscale_code_table("mps")}
            values = calculate_attention_block(accelerated, sequence, 0, 7168, torch.device("mps"))
            drift = float(np.nanmax(np.abs(reference - values)))
            if drift > 0.0002:
                attention_device = "cpu"
            print(f"Attention CPU/MPS drift {drift:.6f}; using {attention_device}.", flush=True)
        models["attention"] = model.to(attention_device).eval()
        print_success(f"Found checkpoint: {path}")
    if "dnabert" in run:
        models.update(load_fusion(run, assembly, device))
    if run.get("borzoi"):
        model, indices = load_borzoi(PROJECT_DIR / "data/pretrained/borzoi")
        models["borzoi"] = model.to(device), indices
    return models

# Training and prediction dispatch for all five species
def run_model(dataset, output_path, ignore_script_hash=False):
    assembly = dataset.name
    run = PROFILE_RUNS[assembly]
    species = run["species"].title()
    participants = dataset / "for_participants"
    rows = list(read_bed_rows(participants / "template.test.bed.gz"))
    train_bed = participants / "template.train.bed.gz"
    if train_bed.is_file():
        train = {c for c, a, b, s in read_bed_rows(train_bed)}
        if train & {c for c, a, b, s in rows}:
            raise ValueError("training and test contigs overlap")
    device = (calculate_multiscale_device(run.get("inference_length", MULTISCALE_LENGTH), "profile" in run,
                                          "wide_profile" in run)
              if "dnabert" not in run else
              "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"{species} ({assembly}): Using {device}.", flush=True)
    models = load_run_models(run, assembly, device) if check_checkpoints(run) else None
    selected = {c for c, a, b, s in rows} if models is not None else None
    print(f"Reading {species} genome{' (retaining test contigs)' if selected is not None else ''}...", flush=True)
    sequences = load_fasta(dataset / "genome" / "genome.fa.gz", preserve_case=True, contigs=selected)
    print(f"Loaded {species}: {len(sequences):,} "
          f"{'test contigs' if selected is not None else 'sequences'}.", flush=True)
    if models is None:
        prepare_checkpoints(run, assembly, sequences, participants, device)
        models = load_run_models(run, assembly, device)
    if run["species"] in ("bug", "dogfish") and not run.get("profile") and device == "mps":
        drift = calculate_multiscale_device_drift(models["multiscale"], models["table"],
                                                  sequences[rows[0][0]], run.get("inference_length", MULTISCALE_LENGTH))
        if drift > 0.0002:
            raise ValueError(f"multiscale CPU/MPS log-rate drift: {drift}")
        print(f"{species}: Multiscale CPU/MPS log-rate drift {drift:.6f}.", flush=True)
    if run.get("profile") and device == "mps":
        chrom = rows[0][0]
        mask = np.zeros((2, len(sequences[chrom])), dtype=np.bool_)
        for name, start, stop, strand in rows:
            if name == chrom:
                mask[int(strand == "-"), start:stop] = True
        drift = calculate_profile_device_drift(models["multiscale"], models["table"],
                                               models.get("regional_tree"), sequences[chrom], mask, device)
        if drift > 0.0002:
            raise ValueError(f"profile CPU/MPS log-rate drift: {drift}")
        print(f"{species}: Profile CPU/MPS log-rate drift {drift:.6f}.", flush=True)
        if "wide_profile" in run:
            wide_drift = calculate_profile_device_drift(models["wide_profile"], models["table"], None,
                                                        sequences[chrom], mask, device)
            if wide_drift > 0.0002:
                raise ValueError(f"wide profile CPU/MPS log-rate drift: {wide_drift}")
            print(f"{species}: Wide profile CPU/MPS log-rate drift {wide_drift:.6f}.", flush=True)
            wide_cnn_drift = calculate_multiscale_device_drift(models["wide_multiscale"], models["table"],
                                                               sequences[chrom])
            if wide_cnn_drift > 0.0002:
                raise ValueError(f"wide CNN CPU/MPS log-rate drift: {wide_cnn_drift}")
            print(f"{species}: Wide CNN CPU/MPS log-rate drift {wide_cnn_drift:.6f}.", flush=True)
    if "wide_profile" in run:
        return write_moth_predictions(sequences, rows, models, run, output_path, ignore_script_hash)
    return write_fusion(sequences, rows, models, run, output_path, ignore_script_hash)

def get_dataset(data_root, assembly, inference=False):
    dataset = data_root / "extracted" / assembly
    if inference and check_checkpoints(PROFILE_RUNS[assembly]):
        needed = ("genome/genome.fa.gz", "for_participants/template.test.bed.gz")
        if all((dataset / path).is_file() for path in needed):
            return dataset
    if not check_dataset(dataset):
        raise ValueError(f"missing or incomplete prepared dataset: {dataset}; run prepare.py")
    return dataset

def build_predictions(data_root, assemblies=ASSEMBLIES, ignore_script_hash=False):
    for assembly in assemblies:
        run_tag = calculate_run_tag(PROFILE_RUNS[assembly])
        output_path = data_root / "predictions" / f"{run_tag}.{assembly}.predictions.npy"
        dataset = get_dataset(data_root, assembly, inference=True)
        line_count = run_model(dataset, output_path, ignore_script_hash)
        species = PROFILE_RUNS[assembly]["species"].title()
        print(f"{species}\t{line_count}\t{output_path}\n")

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
