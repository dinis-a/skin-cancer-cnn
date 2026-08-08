"""Evaluate a trained model on a test set. Prints metrics + saves plots."""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import build_model
from src.data_loader import SkinLesionDataset, get_val_transforms
from src.utils import (
    compute_metrics, get_classification_report,
    plot_confusion_matrix, save_json, get_device,
)
from sklearn.metrics import confusion_matrix as sk_confusion_matrix


@torch.no_grad()
def evaluate_model(model, loader, device, class_names=None):
    """Run inference on a dataset and return all predictions + metrics."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_labels.extend(labels.numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)

    metrics = compute_metrics(y_true, y_pred, y_probs, class_names)
    report = get_classification_report(y_true, y_pred, class_names) if class_names else ""

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
        "metrics": metrics,
        "report": report,
    }


def evaluate_from_checkpoint(checkpoint_path, data_dir, config=None, output_dir=None):
    """Load a checkpoint, run evaluation, save outputs."""
    device = get_device()
    print(f"Device: {device}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # try to get model info from checkpoint, fall back to config
    model_cfg = {}
    ds_cfg = {}
    if "config" in ckpt:
        model_cfg = ckpt["config"].get("model", {})
        ds_cfg = ckpt["config"].get("dataset", {})
    elif config:
        model_cfg = config.data.get("model", {})
        ds_cfg = config.data.get("dataset", {})

    architecture = model_cfg.get("architecture", "efficientnet_b0")
    num_classes = ds_cfg.get("num_classes", 9)
    class_names = ds_cfg.get("class_names")
    image_size = tuple(ds_cfg.get("image_size", [224, 224]))
    dropout_rate = model_cfg.get("dropout_rate", 0.4)

    # rebuild model and load weights
    model = build_model(
        architecture=architecture, num_classes=num_classes,
        pretrained=False, dropout_rate=dropout_rate,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # dataset
    transform = get_val_transforms(image_size)
    dataset = SkinLesionDataset(data_dir, transform=transform, class_names=class_names)
    loader = DataLoader(dataset, batch_size=32, shuffle=False,
                        num_workers=2, pin_memory=True)

    print(f"Evaluating {len(dataset)} images, {len(dataset.class_names)} classes")

    # evaluate
    results = evaluate_model(model, loader, device,
                             class_names=class_names or dataset.class_names)

    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(results["report"])

    print("Summary:")
    for k, v in results["metrics"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    # save outputs
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        cm = sk_confusion_matrix(results["y_true"], results["y_pred"])
        names = class_names or dataset.class_names
        plot_confusion_matrix(cm, names,
                              save_path=os.path.join(output_dir, "confusion_matrix.png"))

        # convert to plain floats
        clean_metrics = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in results["metrics"].items()
        }
        save_json(clean_metrics, os.path.join(output_dir, "eval_metrics.json"))
        print(f"\nSaved to: {output_dir}")

    return results


# --- CLI ---------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Skin Cancer CNN")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/evaluation")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    config = None
    if args.config:
        from src.config import Config
        config = Config(args.config)

    evaluate_from_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        config=config,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
