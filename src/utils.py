"""Misc utilities — metrics, checkpointing, plotting, device detection.

A bit of a grab-bag. Could probably be split up at some point.
"""

import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # headless backend for servers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


# --- Metrics -----------------------------------------------------------

def compute_metrics(y_true, y_pred, y_probs=None, class_names=None):
    """Calculate a bunch of classification metrics at once.

    Returns a flat dict — easy to dump to JSON or print.
    """
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    # per-class F1
    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    if class_names:
        for name, f1 in zip(class_names, per_class):
            out[f"f1_{name}"] = float(f1)

    # AUC (one-vs-rest) — only if we have probabilities
    if y_probs is not None and y_probs.shape[1] > 1:
        try:
            out["auc_ovr"] = roc_auc_score(
                y_true, y_probs, multi_class="ovr", average="macro"
            )
        except ValueError:
            # can happen if a class has 0 samples in the split
            out["auc_ovr"] = None

    return out


def get_classification_report(y_true, y_pred, class_names):
    """Wrapper around sklearn's classification_report."""
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)


# --- Checkpointing -----------------------------------------------------

def save_checkpoint(model, optimizer, epoch, metrics, filepath, config=None):
    """Save model + optimizer state + metrics + optional config to a .pth file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    if config is not None:
        ckpt["config"] = config
    torch.save(ckpt, filepath)


def load_checkpoint(filepath, model, optimizer=None, device="cpu"):
    """Load a checkpoint. Returns the whole checkpoint dict."""
    ckpt = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


# --- Plotting ----------------------------------------------------------

def plot_confusion_matrix(cm, class_names, save_path=None,
                          normalize=False, figsize=(10, 8)):
    """Heatmap of the confusion matrix. Saves to disk if path given."""
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=figsize)
    fmt = ".2f" if normalize else "d"
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_history(history, save_path=None):
    """Train/val loss and accuracy side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history.get("train_loss", [])) + 1)

    ax1.plot(epochs, history.get("train_loss", []), "b-", label="Train")
    ax1.plot(epochs, history.get("val_loss", []), "r-", label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history.get("train_acc", []), "b-", label="Train")
    ax2.plot(epochs, history.get("val_acc", []), "r-", label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_sample_predictions(images, true_labels, pred_labels, confidences,
                            save_path=None, max_samples=16):
    """Grid of images with true vs predicted labels. Green = correct, red = wrong."""
    n = min(len(images), max_samples)
    cols = 4
    rows = (n + cols - 1) // cols

    # denormalize from ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if n > 1 else [axes]

    for i in range(n):
        img = images[i].cpu() * std + mean
        img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        axes[i].imshow(img)
        color = "green" if true_labels[i] == pred_labels[i] else "red"
        axes[i].set_title(
            f"True: {true_labels[i]}\nPred: {pred_labels[i]} ({confidences[i]:.1%})",
            fontsize=8, color=color,
        )
        axes[i].axis("off")

    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --- Helpers -----------------------------------------------------------

def set_seed(seed=42):
    """Seed everything for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # note: these make training slower but results are deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Auto-detect best device: CUDA > MPS (Apple) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # haven't tested on MPS yet but theoretically should work
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(data, filepath):
    """Dump dict to JSON, creating directories as needed."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=float)
