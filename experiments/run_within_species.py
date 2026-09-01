"""
Within-species evaluation. NO k-fold cross-validation, NO pre-made splits.

For each species, this does exactly one plain split:
    1. 80% train+val / 20% test  (stratified)
    2. The 80% train+val portion is further split 80% train / 20% val
       (stratified) -- val is used only for early stopping.

Trains one PirEmbed model per species and reports its test metrics directly
(no averaging across runs -- this is a single train/test split, not CV).

Usage:
    python experiments/run_within_species.py --data_root Datasets --species Human
    python experiments/run_within_species.py --data_root Datasets   # every species found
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
from src.data import build_vocab, encode_and_pad, SequenceDataset, load_species, discover_species
from src.models import build_model
from src.engine import train_model, evaluate_model
from src.utils import set_seed, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Within-species evaluation (plain train/test split, no folds)")
    p.add_argument("--data_root", required=True,
                   help="Folder containing <species>_posi_samples.fa / <species>_nega_samples.fa")
    p.add_argument("--species", nargs="+", default=None,
                   help="Species to run. Default: auto-discover every species found under --data_root.")
    p.add_argument("--test_size", type=float, default=0.2,
                   help="Fraction of the full species dataset held out as the test set")
    p.add_argument("--val_size", type=float, default=0.2,
                   help="Fraction of the remaining train+val pool used for validation (early stopping)")
    p.add_argument("--k", type=int, default=1, help="k-mer size for tokenization")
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
    base_dir = args.output_dir or f"runs/within_{run_time}"
    results_dir = os.path.join(base_dir, "results")
    summary_dir = os.path.join(base_dir, "summary")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    save_json(vars(args), os.path.join(base_dir, "config.json"))
    print(f"\nSaving everything in:\n{base_dir}")

    species_list = args.species or discover_species(args.data_root)
    if not species_list:
        raise FileNotFoundError(
            f"No species found under {args.data_root}. "
            f"Expected files: <species>_posi_samples.fa / <species>_nega_samples.fa"
        )
    print(f"Species: {species_list}")

    vocab = build_vocab(args.k)
    all_results = {}

    for species in species_list:
        print(f"\n==============================\n{species}\n==============================")
        set_seed(args.seed)
        species_dir = os.path.join(results_dir, species)

        seqs, labels = load_species(args.data_root, species)
        idx = np.arange(len(seqs))

        # Step 1: 80% train+val / 20% test
        trainval_idx, test_idx = train_test_split(
            idx, test_size=args.test_size, stratify=labels, random_state=args.seed
        )
        trainval_labels = [labels[i] for i in trainval_idx]

        # Step 2: split train+val -> 80% train / 20% val (early stopping only)
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=args.val_size, stratify=trainval_labels, random_state=args.seed
        )

        train_seqs = [seqs[i] for i in train_idx]
        val_seqs = [seqs[i] for i in val_idx]
        test_seqs = [seqs[i] for i in test_idx]
        train_labels = [labels[i] for i in train_idx]
        val_labels = [labels[i] for i in val_idx]
        test_labels = [labels[i] for i in test_idx]
        print(f"Split: {len(train_seqs)} train / {len(val_seqs)} val / {len(test_seqs)} test")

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
            model, train_loader, val_loader, device, species_dir,
            epochs=args.epochs, lr=args.lr, patience=args.patience
        )
        metrics = evaluate_model(model, test_loader, device, species_dir)
        metrics["training_time_sec"] = training_time
        save_json(metrics, os.path.join(species_dir, "metrics.json"))

        print(f"Test Metrics: {metrics}")
        all_results[species] = metrics

    save_json(all_results, os.path.join(summary_dir, "all_results.json"))
    print("\nDONE")


if __name__ == "__main__":
    main()
