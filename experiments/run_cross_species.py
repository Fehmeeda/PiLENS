"""
Cross-species prediction. Trains on one or more species, evaluates on a
held-out species. Every single-species direction and every pooled
(all-but-one) direction is generated automatically from whichever species
are found under --data_root -- nothing is hardcoded to a fixed species set.

Usage:
    python experiments/run_cross_species.py --data_root Datasets
    python experiments/run_cross_species.py --data_root Datasets --species Human Mouse
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoids libomp conflict on macOS/conda
import sys
import argparse
from datetime import datetime

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.data import (
    build_vocab, encode_and_pad, SequenceDataset,
    load_species, load_multiple_species, discover_species,
)
from src.models import build_model
from src.engine import train_model, evaluate_model
from src.utils import set_seed, save_json


def generate_experiments(species_list):
    """Build every (train_species_list, test_species) direction dynamically:
    each single species -> each other species, plus (for 3+ species) every
    all-but-one pooled combination -> the held-out one.
    """
    experiments = []
    for test_species in species_list:
        others = [s for s in species_list if s != test_species]
        for train_species in others:
            experiments.append(([train_species], test_species))
        if len(others) > 1:
            experiments.append((others, test_species))
    return experiments


def parse_args():
    p = argparse.ArgumentParser(description="Cross-species prediction")
    p.add_argument("--data_root", required=True,
                   help="Folder containing <species>_posi_samples.fa / <species>_nega_samples.fa")
    p.add_argument("--species", nargs="+", default=None,
                   help="Species to use. Default: auto-discover every species found under --data_root.")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--max_len", type=int, default=32, help="Fixed padding length")
    p.add_argument("--embed_dim", type=int, default=8)
    p.add_argument("--conv_channels", type=int, default=32)
    p.add_argument("--kernel_size", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_dir = args.output_dir or f"runs/cross_{run_time}"
    results_dir = os.path.join(base_dir, "results")
    summary_dir = os.path.join(base_dir, "summary")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    save_json(vars(args), os.path.join(base_dir, "config.json"))
    print(f"\nSaving everything in:\n{base_dir}")

    species_list = args.species or discover_species(args.data_root)
    if len(species_list) < 2:
        raise FileNotFoundError(
            f"Need at least 2 species under {args.data_root} for cross-species "
            f"experiments (found {species_list}). Expected files: "
            f"<species>_posi_samples.fa / <species>_nega_samples.fa"
        )
    print(f"Species: {species_list}")

    experiments = generate_experiments(species_list)
    print(f"Generated {len(experiments)} experiment directions")

    vocab = build_vocab(args.k)
    all_results = {}

    for train_species_list, test_species in experiments:
        exp_name = f"{'_'.join(train_species_list)}_to_{test_species}"
        print(f"\n==============================\n{exp_name}\n==============================")
        set_seed(args.seed)  # reset before every experiment for a fair, reproducible comparison
        fold_dir = os.path.join(results_dir, exp_name)

        train_seqs_full, train_labels_full = load_multiple_species(args.data_root, train_species_list)
        test_seqs, test_labels = load_species(args.data_root, test_species)

        idx = np.arange(len(train_seqs_full))
        train_idx, val_idx = train_test_split(
            idx, test_size=0.2, stratify=train_labels_full, random_state=args.seed
        )
        train_seqs = [train_seqs_full[i] for i in train_idx]
        val_seqs = [train_seqs_full[i] for i in val_idx]
        train_labels = [train_labels_full[i] for i in train_idx]
        val_labels = [train_labels_full[i] for i in val_idx]

        X_train = encode_and_pad(train_seqs, vocab, args.k, args.max_len)
        X_val = encode_and_pad(val_seqs, vocab, args.k, args.max_len)
        X_test = encode_and_pad(test_seqs, vocab, args.k, args.max_len)

        train_loader = DataLoader(SequenceDataset(X_train, train_labels),
                                   batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(SequenceDataset(X_val, val_labels), batch_size=args.batch_size)
        test_loader = DataLoader(SequenceDataset(X_test, test_labels), batch_size=args.batch_size)

        model = build_model(len(vocab), args.max_len, embed_dim=args.embed_dim,
                             conv_channels=args.conv_channels, kernel_size=args.kernel_size,
                             dropout=args.dropout).to(device)
        model, training_time = train_model(
            model, train_loader, val_loader, device, fold_dir,
            epochs=args.epochs, lr=args.lr, patience=args.patience
        )
        metrics = evaluate_model(model, test_loader, device, fold_dir)
        metrics["training_time_sec"] = training_time
        save_json(metrics, os.path.join(fold_dir, "metrics.json"))

        print(f"Test Metrics: {metrics}")
        all_results[exp_name] = metrics

    save_json(all_results, os.path.join(summary_dir, "cross_species_results.json"))
    print("\nDONE")


if __name__ == "__main__":
    main()
