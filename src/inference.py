"""Run inference on new images. Also has GradCAM for seeing what the model
is actually looking at.

Usage:
    python -m src.inference --model best_model.pth --image lesion.jpg
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import build_model
from src.utils import get_device


# ImageNet normalization (same as training)
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

# default 9 classes
_DEFAULT_CLASSES = [
    "actinic keratosis", "basal cell carcinoma", "dermatofibroma",
    "melanoma", "nevus", "pigmented benign keratosis",
    "seborrheic keratosis", "squamous cell carcinoma", "vascular lesion",
]
_DEFAULT_LABELS = ["AK", "BCC", "DF", "MEL", "NV", "PBK", "SK", "SCC", "VASC"]


def preprocess_image(image_path, image_size=(224, 224)):
    """Load an image and apply the same preprocessing as training."""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)  # add batch dim


class SkinLesionPredictor:
    """Load a trained model and make predictions on new images."""

    def __init__(self, model_path, class_names=None, class_labels=None,
                 device=None, image_size=(224, 224)):
        self.image_size = image_size
        self.device = torch.device(device) if device else get_device()

        # load checkpoint
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)

        # pull model config from checkpoint
        model_cfg = ckpt.get("config", {}).get("model", {})
        ds_cfg = ckpt.get("config", {}).get("dataset", {})

        arch = model_cfg.get("architecture", "efficientnet_b0")
        num_cls = ds_cfg.get("num_classes", 9)
        dropout = model_cfg.get("dropout_rate", 0.4)

        self.class_names = class_names or ds_cfg.get("class_names") or _DEFAULT_CLASSES
        self.class_labels = class_labels or _DEFAULT_LABELS
        self.num_classes = len(self.class_names)

        # build model + load weights
        self.model = build_model(
            architecture=arch, num_classes=self.num_classes,
            pretrained=False, dropout_rate=dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        print(f"Loaded {arch} — {self.num_classes} classes on {self.device}")

    def predict(self, image_path, top_k=3, return_probs=True):
        """Predict a single image. Returns dict with prediction + top-k."""
        tensor = preprocess_image(image_path, self.image_size).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1).squeeze(0)

        top_p, top_idx = torch.topk(probs, min(top_k, self.num_classes))

        result = {
            "prediction": self.class_names[top_idx[0].item()],
            "prediction_label": self.class_labels[top_idx[0].item()],
            "confidence": float(top_p[0].item()),
            "top_k": [
                {
                    "class": self.class_names[idx.item()],
                    "label": self.class_labels[idx.item()],
                    "confidence": float(prob.item()),
                }
                for idx, prob in zip(top_idx, top_p)
            ],
        }

        if return_probs:
            result["probabilities"] = {
                name: float(p) for name, p in zip(self.class_names, probs)
            }

        return result

    def predict_batch(self, image_paths):
        """Predict multiple images. Returns list of result dicts."""
        results = []
        for p in image_paths:
            try:
                r = self.predict(p)
                r["image_path"] = p
                results.append(r)
            except Exception as e:
                results.append({"image_path": p, "error": str(e)})
        return results


# --- GradCAM -----------------------------------------------------------
# basic implementation — hooks into a conv layer and computes the
# gradient-weighted activation map. Only tested with EfficientNet so far.

def generate_gradcam(model, image_tensor, target_layer, class_idx=None):
    """Generate a GradCAM heatmap for a specific image and target layer.

    Returns a 2D numpy array normalized to [0, 1].
    """
    activations = {}
    gradients = {}

    def _forward_hook(module, inp, out):
        activations["value"] = out

    def _backward_hook(module, grad_in, grad_out):
        gradients["value"] = grad_out[0]

    fwd_handle = target_layer.register_forward_hook(_forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(_backward_hook)

    # forward
    outputs = model(image_tensor)
    if class_idx is None:
        class_idx = outputs.argmax(dim=1).item()

    # backward for the target class
    model.zero_grad()
    one_hot = torch.zeros_like(outputs)
    one_hot[0, class_idx] = 1
    outputs.backward(gradient=one_hot, retain_graph=True)

    # compute the heatmap
    pooled_grads = torch.mean(gradients["value"], dim=[0, 2, 3])
    acts = activations["value"].squeeze(0)

    for i in range(acts.shape[0]):
        acts[i] *= pooled_grads[i]

    heatmap = torch.mean(acts, dim=0).detach().cpu()
    heatmap = F.relu(heatmap)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

    # clean up hooks
    fwd_handle.remove()
    bwd_handle.remove()

    return heatmap.numpy()


# --- CLI ---------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Skin Cancer CNN — Inference")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"ERROR: model not found: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.image):
        print(f"ERROR: image not found: {args.image}")
        sys.exit(1)

    predictor = SkinLesionPredictor(args.model)
    result = predictor.predict(args.image, top_k=args.top_k)

    print(f"\nImage: {args.image}")
    print(f"Prediction: {result['prediction']} ({result['prediction_label']})")
    print(f"Confidence: {result['confidence']:.2%}")
    print("\nTop-K:")
    for i, item in enumerate(result["top_k"]):
        marker = "<--" if i == 0 else "   "
        print(f"  {marker} {item['class']} ({item['label']}): {item['confidence']:.2%}")


if __name__ == "__main__":
    main()
