"""Data loading and augmentation. Handles the dataset class + DataLoader setup.

Nothing too complicated — scans folders, applies transforms, splits train/val.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split


# --- Dataset -----------------------------------------------------------

class SkinLesionDataset(Dataset):
    """Reads images from class-named subdirectories.

    data_dir/
      class_A/
        img001.jpg
        img002.jpg
      class_B/
        ...
    """

    def __init__(self, data_dir, transform=None, class_names=None):
        self.data_dir = Path(data_dir)
        self.transform = transform

        # figure out class names from folders (or use provided ones)
        if class_names is None:
            self.class_names = sorted(
                d.name for d in self.data_dir.iterdir() if d.is_dir()
            )
        else:
            self.class_names = class_names

        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        # walk through and collect all (path, label) pairs
        self.samples: List[Tuple[Path, int]] = []
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            if not class_dir.is_dir():
                continue
            label = self.class_to_idx[class_name]
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_labels(self):
        """Return flat list of all integer labels (useful for stratified split)."""
        return [label for _, label in self.samples]

    def get_class_distribution(self):
        """Count samples per class."""
        counts: Dict[str, int] = {name: 0 for name in self.class_names}
        for _, label in self.samples:
            counts[self.class_names[label]] += 1
        return counts


# --- Transforms --------------------------------------------------------

def get_train_transforms(image_size=(224, 224), aug_config=None):
    """Training augmentation pipeline.

    I experimented with albumentations here but torchvision was simpler
    and did the job fine for this dataset size.
    """
    if aug_config is None:
        aug_config = {}

    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomRotation(aug_config.get("rotation_range", 30)),
        transforms.RandomHorizontalFlip(aug_config.get("horizontal_flip", True)),
        transforms.RandomVerticalFlip(aug_config.get("vertical_flip", True)),
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(
                aug_config.get("width_shift_range", 0.1),
                aug_config.get("height_shift_range", 0.1),
            ),
            scale=(
                1 - aug_config.get("zoom_range", 0.15),
                1 + aug_config.get("zoom_range", 0.15),
            ),
        ),
        transforms.ToTensor(),
        # ImageNet stats — works well since we're using pre-trained backbones
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size=(224, 224)):
    """No augmentation for val/test, just resize + normalize."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# --- DataLoader factory ------------------------------------------------

def create_dataloaders(train_dir, test_dir=None, config=None, class_names=None):
    """Sets up train/val (and optionally test) DataLoaders.

    Splits train_dir into 80/20 train/val stratified.
    If test_dir is given, that becomes the test loader.
    """
    cfg = config or {}
    train_cfg = cfg.get("training", {})
    aug_cfg = cfg.get("augmentation", {})
    ds_cfg = cfg.get("dataset", {})

    image_size = tuple(ds_cfg.get("image_size", [224, 224]))
    batch_size = train_cfg.get("batch_size", 32)
    val_split = train_cfg.get("validation_split", 0.2)

    train_tf = get_train_transforms(image_size, aug_cfg.get("train", {}))
    val_tf = get_val_transforms(image_size)

    # load everything without transforms first, then wrap subsets
    full_dataset = SkinLesionDataset(train_dir, transform=None, class_names=class_names)

    labels = full_dataset.get_labels()
    train_idx, val_idx = train_test_split(
        range(len(full_dataset)),
        test_size=val_split,
        stratify=labels,
        random_state=42,
    )

    train_ds = _SubsetWrapper(full_dataset, train_idx, train_tf)
    val_ds = _SubsetWrapper(full_dataset, val_idx, val_tf)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=2, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=2, pin_memory=True),
    }

    if test_dir and os.path.isdir(test_dir):
        test_ds = SkinLesionDataset(test_dir, transform=val_tf, class_names=class_names)
        loaders["test"] = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                     num_workers=2, pin_memory=True)

    return loaders


class _SubsetWrapper(Dataset):
    """Wraps a subset of a SkinLesionDataset with its own transform.

    This is so we can apply different transforms to train vs val splits
    without loading images twice.
    """

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path, label = self.dataset.samples[self.indices[idx]]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def compute_class_weights(dataset):
    """Inverse-frequency class weights.

    weight_c = total_samples / (num_classes * count_c)

    This is important because melanoma and nevus are overrepresented.
    Without this the model just learns to predict melanoma all the time.
    """
    counts = dataset.get_class_distribution()
    total = sum(counts.values())
    n_classes = len(counts)
    weights = []
    for name in dataset.class_names:
        count = counts.get(name, 0)
        w = total / (n_classes * max(count, 1))
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)
