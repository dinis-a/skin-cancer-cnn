"""Model architectures. Two options: a from-scratch CNN (for fun/comparison)
and transfer learning with EfficientNet or ResNet (what I actually use).
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# --- Custom CNN (baseline, ~72-75% accuracy) --------------------------

class SkinLesionCNN(nn.Module):
    """5 conv blocks + global avg pool + dropout + dense.

    Architecture:
      Block1: 3→32   (112x112)
      Block2: 32→64  (56x56)
      Block3: 64→128 (28x28)
      Block4: 128→256 (14x14)
      Block5: 256→512 (7x7)
      GAP → Dropout(0.4) → Linear(512, num_classes)

    It's fine for a baseline but EfficientNet is way better on this
    dataset. I keep this around mostly for comparison and because it's
    fun to have something I built from scratch.
    """

    def __init__(self, num_classes=9, input_channels=3, dropout_rate=0.4):
        super().__init__()

        self.block1 = _ConvBlock(input_channels, 32, pool=True)
        self.block2 = _ConvBlock(32, 64, pool=True)
        self.block3 = _ConvBlock(64, 128, pool=True)
        self.block4 = _ConvBlock(128, 256, pool=True)
        self.block5 = _ConvBlock(256, 512, pool=True)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights()

    def _init_weights(self):
        """Kaiming init for conv layers, normal for the dense layer."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def extract_features(self, x):
        """Get the 512-dim feature vector before the classifier.
        Useful for t-SNE visualization, or as a target for GradCAM.
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.global_pool(x)
        return torch.flatten(x, 1)


class _ConvBlock(nn.Module):
    """Conv → BN → ReLU → Conv → BN → ReLU → (optional) MaxPool.
    Pretty standard pattern.
    """

    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2, 2) if pool else nn.Identity()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        return x


# --- Transfer learning models -----------------------------------------

def build_efficientnet(num_classes=9, variant="efficientnet_b0",
                       pretrained=True, dropout_rate=0.4):
    """EfficientNet with a custom classifier head.

    I started with B0 (fast, good enough). B3 gives a small bump but
    training takes almost 2x longer on Kaggle's T4 GPU. For this
    dataset size I don't think bigger variants are worth it.
    """
    # maps variant name → torchvision weights enum
    weight_map = {
        "efficientnet_b0": models.EfficientNet_B0_Weights,
        "efficientnet_b1": models.EfficientNet_B1_Weights,
        "efficientnet_b2": models.EfficientNet_B2_Weights,
        "efficientnet_b3": models.EfficientNet_B3_Weights,
    }

    if variant not in weight_map:
        raise ValueError(f"Unknown variant: {variant}. Options: {list(weight_map.keys())}")

    weights = weight_map[variant].DEFAULT if pretrained else None
    model = getattr(models, variant)(weights=weights)

    # rip out the default classifier, put our own
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet50(num_classes=9, pretrained=True, dropout_rate=0.4):
    """ResNet50 with custom head. Tried it, works fine but EfficientNet
    is slightly better on this particular dataset (~2-3% gap).
    """
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes),
    )
    return model


# --- Factory -----------------------------------------------------------

def build_model(architecture="efficientnet_b0", num_classes=9,
                pretrained=True, dropout_rate=0.4):
    """One function to build any supported architecture.

    Valid options:
      - custom_cnn
      - efficientnet_b0, efficientnet_b3
      - resnet50
    """
    # this is kind of a hacky factory but it works
    builders = {
        "custom_cnn": lambda: SkinLesionCNN(
            num_classes=num_classes, dropout_rate=dropout_rate
        ),
        "efficientnet_b0": lambda: build_efficientnet(
            num_classes, variant="efficientnet_b0",
            pretrained=pretrained, dropout_rate=dropout_rate,
        ),
        "efficientnet_b3": lambda: build_efficientnet(
            num_classes, variant="efficientnet_b3",
            pretrained=pretrained, dropout_rate=dropout_rate,
        ),
        "resnet50": lambda: build_resnet50(
            num_classes, pretrained=pretrained, dropout_rate=dropout_rate,
        ),
    }

    if architecture not in builders:
        raise ValueError(
            f"Unknown architecture '{architecture}'. Pick from: {list(builders.keys())}"
        )

    return builders[architecture]()


def count_parameters(model):
    """Quick helper — prints total vs trainable params for sanity checking."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
