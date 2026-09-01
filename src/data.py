import os
import re
from itertools import product

import torch
from torch.utils.data import Dataset


def read_fasta(file_path):
    seqs = []
    seq = ""
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    seqs.append(seq.upper())
                    seq = ""
            else:
                seq += line
        if seq:
            seqs.append(seq.upper())
    return seqs


def kmer_tokenize(sequence, k):
    return [sequence[i:i + k] for i in range(len(sequence) - k + 1)]


def build_vocab(k):
    bases = ["A", "C", "G", "T"]
    kmers = ["".join(p) for p in product(bases, repeat=k)]
    vocab = {kmer: i + 1 for i, kmer in enumerate(kmers)}
    vocab["PAD"] = 0
    return vocab


def encode_and_pad(seqs, vocab, k, max_len):
    encoded = []
    for seq in seqs:
        tokens = kmer_tokenize(seq, k)
        ids = [vocab.get(t, 0) for t in tokens]
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids += [0] * (max_len - len(ids))
        encoded.append(ids)
    return encoded


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Whole-species FASTA loading -- the only data-loading path in this repo.
# Used by BOTH run_within_species.py and run_cross_species.py.
# Expected layout:
#     {data_root}/{species}_posi_samples.fa
#     {data_root}/{species}_nega_samples.fa
# ---------------------------------------------------------------------------

def load_species(data_root, species):
    pos = read_fasta(os.path.join(data_root, f"{species}_posi_samples.fa"))
    neg = read_fasta(os.path.join(data_root, f"{species}_nega_samples.fa"))
    seqs = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    return seqs, labels


def load_multiple_species(data_root, species_list):
    all_seqs, all_labels = [], []
    for species in species_list:
        seqs, labels = load_species(data_root, species)
        all_seqs.extend(seqs)
        all_labels.extend(labels)
    return all_seqs, all_labels


def discover_species(data_root):
    """Auto-detect species names from '<species>_posi_samples.fa' files in
    data_root. Used by both experiment scripts when --species isn't given
    explicitly, so nothing is hardcoded to a fixed species list.
    """
    pattern = re.compile(r"^(.+)_posi_samples\.fa$")
    species = []
    for name in sorted(os.listdir(data_root)):
        match = pattern.match(name)
        if match:
            species.append(match.group(1))
    return species
