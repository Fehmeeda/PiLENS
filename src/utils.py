import os
import json
import random

import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # required for deterministic CUDA matmul/embedding ops

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Forces deterministic implementations for ops that are otherwise
    # non-deterministic on GPU (e.g. embedding backward's scatter-add).
    # warn_only=True so it prints a warning instead of crashing on any op
    # that has no deterministic implementation yet, rather than blocking your run.
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Single-threaded to remove CPU floating-point reduction-order variance
    # across runs (only matters if you're training on CPU).
    torch.set_num_threads(1)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def plot_curve(train_values, val_values, title, ylabel, save_path):
    plt.figure(figsize=(7, 5))
    plt.plot(train_values, label="Train")
    plt.plot(val_values, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
