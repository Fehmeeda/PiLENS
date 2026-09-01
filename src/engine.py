import os
import time

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
)

from .utils import plot_curve, save_json


def train_model(model, train_loader, val_loader, device, fold_dir,
                 epochs=30, lr=1e-3, patience=5):
    os.makedirs(fold_dir, exist_ok=True)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []
    train_errors, val_errors = [], []
    best_loss = float("inf")
    counter = 0

    start = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        preds_all, true_all = [], []
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            preds_all.extend((torch.sigmoid(logits) > 0.5).float().cpu().numpy())
            true_all.extend(y.cpu().numpy())
        epoch_loss /= len(train_loader)
        train_acc = accuracy_score(true_all, preds_all)

        model.eval()
        val_loss = 0.0
        vpreds, vtrue = [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = criterion(logits, y)
                val_loss += loss.item()
                vpreds.extend((torch.sigmoid(logits) > 0.5).float().cpu().numpy())
                vtrue.extend(y.cpu().numpy())
        val_loss /= len(val_loader)
        val_acc = accuracy_score(vtrue, vpreds)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        train_errors.append(1 - train_acc)
        val_errors.append(1 - val_acc)

        print(f"Epoch {epoch + 1} | Train Loss {epoch_loss:.4f} | Val Loss {val_loss:.4f} "
              f"| Train Acc {train_acc:.4f} | Val Acc {val_acc:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            torch.save(model.state_dict(), os.path.join(fold_dir, "model.pt"))
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping")
                break

    training_time = time.time() - start

    plot_curve(train_losses, val_losses, "Loss Curve", "Loss",
               os.path.join(fold_dir, "loss_curve.png"))
    plot_curve(train_errors, val_errors, "Error Curve", "Error",
               os.path.join(fold_dir, "error_curve.png"))

    model.load_state_dict(torch.load(os.path.join(fold_dir, "model.pt")))
    return model, training_time


def evaluate_model(model, test_loader, device, fold_dir):
    model.eval()
    preds, labels = [], []
    start = time.time()
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            logits = model(X)
            probs = torch.sigmoid(logits)
            preds.extend(probs.cpu().numpy())
            labels.extend(y.numpy())
    inference_time = time.time() - start

    pred_labels = [1 if p > 0.5 else 0 for p in preds]

    metrics = {
        "acc": float(accuracy_score(labels, pred_labels)),
        "auc": float(roc_auc_score(labels, preds)),
        "precision": float(precision_score(labels, pred_labels, zero_division=0)),
        "recall": float(recall_score(labels, pred_labels, zero_division=0)),
        "f1": float(f1_score(labels, pred_labels, zero_division=0)),
        "inference_time_sec": float(inference_time),
    }

    save_json(metrics, os.path.join(fold_dir, "metrics.json"))

    with open(os.path.join(fold_dir, "predictions.csv"), "w") as f:
        f.write("true_label,pred_prob,pred_label\n")
        for t, p, l in zip(labels, preds, pred_labels):
            f.write(f"{t},{p},{l}\n")

    return metrics
