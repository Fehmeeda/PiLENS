# PiLENS: Manual for PiLENS, a Lightweight CNN for piRNA Prediction

## 1. Introduction

This repository implements piRNA prediction using **PiLENS**, a k-mer embedding-based 1D convolutional neural network (CNN).

Before running any experiment, make sure your environment has Python 3.13
and the packages listed in `requirements.txt` (torch, numpy, scikit-learn,
matplotlib).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Table 1. Model configuration (defaults)

| Index | Component                          | Default |
|-------|-------------------------------------|---------|
| M1    | k-mer size (`--k`)                  | 1       |
| M2    | Embedding dimension (`--embed_dim`) | 8       |
| M3    | Convolution channels (`--conv_channels`) | 32 |
| M4    | Convolution kernel size (`--kernel_size`) | 5 |
| M5    | Dropout (`--dropout`)               | 0.3     |
| M6    | Max sequence length (`--max_len`)   | 32      |

All defaults above match the finalized PiLENS configuration; every
experiment in this manual uses them unless a flag is explicitly overridden.

## 2. Repository layout

```
PiLENS/
├── README.md                  -- this manual
├── requirements.txt
├── .gitignore
├── src/                       -- shared library, used by every script below
│   ├── data.py                  FASTA loading, k-mer tokenization, vocabulary,
│   │                            Dataset class, species auto-discovery
│   ├── models.py                 PiLENS model definition (build_model)
│   ├── engine.py                  train_model(), evaluate_model()
│   └── utils.py                    seeding, JSON saving, curve plotting
│
├── experiments/
│   ├── run_within_species.py  -- same-species prediction, plain train/test split
│   └── run_cross_species.py   -- cross-species prediction, all combinations
│
└── Datasets/                  -- put your data here (see Section 3)
```

Encoding is handled internally by each experiment script (via `build_vocab`
and `encode_and_pad` in `src/data.py`) -- there is no separate
feature-generation step. Each script loads the FASTA files, encodes k-mers,
trains, and evaluates in one command.

## 3. Dataset

Place your whole-species FASTA files directly under `Datasets/`, one
positive and one negative file per species:

```
Datasets/{Species}_posi_samples.fa
Datasets/{Species}_nega_samples.fa
```

Species names are read directly from the filenames -- any number of
species, any names, no fixed list. Both `run_within_species.py` and
`run_cross_species.py` read from this same folder; there is no separate
splits/folds directory to prepare.

## 4. Usage

### (1) Within-species prediction

For each species, the script performs one plain split (no k-fold
cross-validation, no pre-made folds):

1. **80% train+val / 20% test**, stratified by class.
2. The 80% train+val portion is further split **80% train / 20%
   validation**, stratified. The validation split is used only for early
   stopping -- it never touches the test set.

A fresh PiLENS model is trained from scratch on the resulting train
split and evaluated once on the test split. Results are reported directly
as a single train/test outcome, not an average over multiple runs.

Run one species:
```bash
python experiments/run_within_species.py --data_root Datasets --species Human
```

Run every species found under `Datasets/`:
```bash
python experiments/run_within_species.py --data_root Datasets
```

### (2) Cross-species prediction

Trains on one or more species, evaluates on a held-out species. Every
single-species direction and every pooled (all-but-one) direction is
generated automatically from whichever species are present under
`Datasets/` -- nothing is hardcoded to a fixed species set or count.

```bash
python experiments/run_cross_species.py --data_root Datasets
```

For three species (e.g. Human, Mouse, Drosophila) this generates and runs
all nine directions in one command:
```
Human to Mouse,              Human to Drosophila,
Mouse to Human,               Mouse to Drosophila,
Drosophila to Human,          Drosophila to Mouse,
Human and Mouse to Drosophila,
Human and Drosophila to Mouse,
Mouse and Drosophila to Human
```

To restrict to specific species instead of auto-discovering all of them:
```bash
python experiments/run_cross_species.py --data_root Datasets --species Human Mouse
```

All results for every direction are written together to
`summary/cross_species_results.json` under the run's output folder.

## 5. Outputs

Every run writes to `runs/{experiment}_{timestamp}/` by default (override
with `--output_dir`):

```
runs/{experiment}_{timestamp}/
├── config.json           -- exact arguments used for the run
├── results/...             per-species/direction "model.pt", loss/error
│                            curve plots, "metrics.json", "predictions.csv"
└── summary/...              aggregated JSON summaries described above
```

