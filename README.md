# PiLENS: A Lightweight Embedding and 1D Convolutional Neural Network for piRNA Classification

![Status](https://img.shields.io/badge/status-under%20review-orange)
![Journal](https://img.shields.io/badge/journal-Computational%20Biology%20and%20Chemistry-blue)
![Python](https://img.shields.io/badge/python-3.13-green)

**Authors:** Fehmeeda Mustafa, Hyun-Myung Woo\*, and Hyundoo Jeong\*
**Affiliation:** Department of Biomedical & Robotics Engineering, Incheon National University, Incheon, Republic of Korea
**Corresponding authors:** Hyun-Myung Woo ([hmwoo@inu.ac.kr](mailto:hmwoo@inu.ac.kr)) and Hyundoo Jeong ([hdj@inu.ac.kr](mailto:hdj@inu.ac.kr))

> **Status:** This work is currently **under review** at *Computational Biology and Chemistry* (Elsevier). The code and results here may change as the manuscript is revised.

<p align="center">
  <img src="vignettes/Graphical_Abstract.png" alt="Graphical abstract of PiLENS" width="100%">
</p>
<p align="center"><em>Graphical abstract.</em></p>

## Citation

A citation will be added here once the paper is published. In the meantime, please refer to this repository and the authors listed above.

## 1. Introduction

This repository implements piRNA prediction using **PiLENS**, a k-mer
embedding-based 1D convolutional neural network (CNN).

<p align="center">
  <img src="vignettes/Model_Architecture.png" alt="PiLENS methodology and architecture" width="100%">
</p>
<p align="center"><em>Figure 1. Overview of the PiLENS methodology: sequence encoding, embedding, 1D convolution, and classification.</em></p>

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
├── check_dimensions.py        -- prints the tensor shape at every model layer
│
├── vignettes/                 -- graphical abstract and methodology figure
│   ├── Graphical_Abstract.png
│   └── Model_Architecture.png
│
├── src/                       -- shared library, used by every script below
│   ├── data.py                  FASTA loading, k-mer tokenization, vocabulary,
│   │                            Dataset class, species auto-discovery
│   ├── models.py                PiLENS model definition (build_model)
│   ├── engine.py                train_model(), evaluate_model()
│   └── utils.py                 seeding, JSON saving, curve plotting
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

A fresh PirEmbed model is trained from scratch on the resulting train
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

For three species (e.g. Human, Mouse, Fruit Fly) this generates and runs
all nine directions in one command:
```
Human to Mouse,              Human to Fruit Fly,
Mouse to Human,               Mouse to Fruit Fly,
Fruit Fly to Human,          Drosophila to Fruit Fly,
Human and Mouse to Fruit Fly,
Human and Fruit Fly to Mouse,
Mouse and Fruit Fly to Human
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

## 6. Reproducibility

Every run calls `set_seed()` from `src/utils.py` before each species
(within-species) or each experiment direction (cross-species), which seeds
Python/NumPy/PyTorch, enables deterministic CUDA/cuDNN algorithms, and
forces single-threaded CPU execution. Two independent runs of the same
command should produce identical metrics (timing fields aside).

## 7. Sanity-checking the architecture

`check_dimensions.py` prints the tensor shape after every layer of
PirEmbed using a dummy batch, without touching `src/models.py` or any
training run:

```bash
python check_dimensions.py --max_len 32 --batch_size 4
```

Useful for confirming a methodology-figure diagram (e.g. the Flatten
layer's output size) matches what the code actually produces.
