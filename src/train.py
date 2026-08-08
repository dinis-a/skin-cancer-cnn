"""The main training loop. This is what actually trains the model.

Usage:
    python -m src.train                          # uses config.yaml
    python -m src.train --data-dir /path/to/data  # override data dir
"""

import os
import sys
import time
import gc
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Make sure src is on the path (in case we run this file directly)
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.data_loader import create_dataloaders, SkinLesionDataset, compute_class_weights
from src.model import build_model, count_parameters
from src.utils import (
    compute_metrics, save_checkpoint, save_json,
    set_seed, get_device, plot_confusion_matrix, plot_training_history,
)
from src.evaluate import evaluate_model


# --- Early stopping ----------------------------------------------------

class EarlyStopping:
    """Stops training when val loss hasn't improved for `patience` epochs.

    Keeps track of the best score internally. Call it every epoch and
    check .early_stop afterwards.
    """

    def __init__(self, patience=10, min_delta=0.001, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


# --- Per-epoch functions -----------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, gradient_clip_norm=1.0):
    """Runs one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            # mixed precision path
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            if gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100. * correct / total:.1f}%"
        })

    return running_loss / total, correct / total if total > 0 else 0.0


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    """Runs one validation epoch. Returns (loss, acc, y_true, y_pred, y_probs)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        total += labels.size(0)

        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    loss = running_loss / total
    acc = correct / total if total > 0 else 0.0
    return loss, acc, np.array(all_labels), np.array(all_preds), np.array(all_probs)


# --- Main training function --------------------------------------------

def train(config, train_dir, test_dir=None, output_dir=None):
    """Full training pipeline.

    - loads data, builds model
    - runs training loop with early stopping + LR scheduling
    - saves best checkpoint + metrics
    - optionally evaluates on a test set at the end
    """
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    # pull out config sections
    train_cfg = config.data.get("training", {})
    model_cfg = config.data.get("model", {})
    ds_cfg = config.data.get("dataset", {})
    paths_cfg = config.data.get("paths", {})

    # set up output dirs
    output_dir = output_dir or paths_cfg.get("output_dir", "outputs")
    model_dir = paths_cfg.get("model_save_dir", "models")
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # data
    class_names = ds_cfg.get("class_names")
    loaders = create_dataloaders(
        train_dir=train_dir, test_dir=test_dir,
        config=config.data, class_names=class_names,
    )
    print(f"Train: {len(loaders['train'].dataset)} | Val: {len(loaders['val'].dataset)}", end="")
    if "test" in loaders:
        print(f" | Test: {len(loaders['test'].dataset)}")
    else:
        print()

    # model
    model = build_model(
        architecture=model_cfg.get("architecture", "efficientnet_b0"),
        num_classes=ds_cfg.get("num_classes", 9),
        pretrained=model_cfg.get("pretrained", True),
        dropout_rate=model_cfg.get("dropout_rate", 0.4),
    ).to(device)

    total_p, trainable_p = count_parameters(model)
    print(f"Model: {model_cfg.get('architecture')} "
          f"({total_p:,} params, {trainable_p:,} trainable)")

    # class weights (helps with imbalance)
    use_weights = train_cfg.get("use_class_weights", True)
    if use_weights:
        full_ds = SkinLesionDataset(train_dir, class_names=class_names)
        class_weights = compute_class_weights(full_ds).to(device)
        print(f"Class weights: {[f'{w:.2f}' for w in class_weights.tolist()]}")
    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg.get("learning_rate", 0.001),
        weight_decay=model_cfg.get("l2_reg", 0.0001),
    )

    # scheduler
    sch_type = train_cfg.get("lr_scheduler", "reduce_on_plateau")
    if sch_type == "reduce_on_plateau":
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min",
            factor=train_cfg.get("lr_factor", 0.5),
            patience=train_cfg.get("lr_patience", 5),
            min_lr=1e-7,
        )
    elif sch_type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=train_cfg.get("epochs", 50), eta_min=1e-7,
        )
    else:
        scheduler = None

    # AMP (only on CUDA, haven't tested on MPS)
    use_amp = train_cfg.get("mixed_precision", True) and device.type == "cuda"
    scaler = GradScaler() if use_amp else None
    if use_amp:
        print("AMP enabled")

    early_stopping = EarlyStopping(
        patience=train_cfg.get("early_stopping_patience", 12), mode="min",
    )

    # --- actual training ---
    epochs = train_cfg.get("epochs", 50)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_path = os.path.join(model_dir, f"best_model_{run_name}.pth")

    print(f"\n{'='*50}")
    print(f"Training {epochs} epochs")
    print(f"{'='*50}\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device,
            scaler=scaler,
            gradient_clip_norm=train_cfg.get("gradient_clip_norm", 1.0),
        )

        val_loss, val_acc, y_true, y_pred, y_probs = validate_one_epoch(
            model, loaders["val"], criterion, device,
        )

        val_metrics = compute_metrics(y_true, y_pred, y_probs, class_names)

        # step the scheduler
        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            elif isinstance(scheduler, CosineAnnealingLR):
                scheduler.step()

        # record
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
            f"Acc: {train_acc:.3%}/{val_acc:.3%} | "
            f"F1(w): {val_metrics.get('f1_weighted', 0):.3%} | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )

        # save if best so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_metrics,
                            best_model_path, config.data)
            print(f"  -> best model saved (val_loss={val_loss:.4f})")

        # check if we should stop early
        if early_stopping(val_loss, epoch):
            print(f"\nEarly stop at epoch {epoch} "
                  f"(best was {early_stopping.best_score:.4f} @ epoch {early_stopping.best_epoch})")
            break

    # --- done training, load best weights ---
    print(f"\nLoading best model: {best_model_path}")
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # final val metrics
    _, _, y_true, y_pred, y_probs = validate_one_epoch(
        model, loaders["val"], criterion, device,
    )
    final_metrics = compute_metrics(y_true, y_pred, y_probs, class_names)

    print(f"\n{'='*50}")
    print("Final Validation:")
    for k, v in final_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
    print(f"{'='*50}")

    # test set (if we have one)
    if "test" in loaders:
        _, test_acc, test_true, test_pred, test_probs = validate_one_epoch(
            model, loaders["test"], criterion, device,
        )
        test_metrics = compute_metrics(test_true, test_pred, test_probs, class_names)
        final_metrics["test"] = test_metrics

        # confusion matrix
        cm = confusion_matrix(test_true, test_pred)
        plot_confusion_matrix(
            cm, class_names or [str(i) for i in range(9)],
            save_path=os.path.join(run_dir, "confusion_matrix.png"),
        )
        print(f"\nTest: Acc={test_acc:.4f}, F1(w)={test_metrics.get('f1_weighted', 0):.4f}")

    # save artifacts
    plot_training_history(history, save_path=os.path.join(run_dir, "training_history.png"))
    save_json(final_metrics, os.path.join(run_dir, "metrics.json"))
    save_json(history, os.path.join(run_dir, "history.json"))

    print(f"\nSaved to: {run_dir}")
    print(f"Model: {best_model_path}")

    # cleanup
    del model, optimizer, criterion
    if scaler:
        del scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "best_model_path": best_model_path,
        "run_dir": run_dir,
        "final_metrics": final_metrics,
        "history": history,
    }


# --- CLI ---------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train Skin Cancer CNN")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--test-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = Config(args.config)

    # figure out data dir (handle both local and kaggle layouts)
    data_dir = args.data_dir or cfg.get("paths.local_data_dir", "")
    # if there's a Train/ subfolder, use it
    if os.path.isdir(os.path.join(data_dir, "Train")):
        data_dir = os.path.join(data_dir, "Train")

    test_dir = args.test_dir
    if not test_dir:
        base = cfg.get("paths.local_data_dir", "")
        test_dir = os.path.join(base, "Test")

    if not os.path.isdir(data_dir):
        print(f"ERROR: data dir not found: {data_dir}")
        sys.exit(1)

    train(cfg, train_dir=data_dir,
          test_dir=test_dir if os.path.isdir(test_dir) else None,
          output_dir=args.output_dir)


if __name__ == "__main__":
    main()
