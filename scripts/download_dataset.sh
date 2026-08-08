#!/usr/bin/env bash
# Download the dataset using kagglehub.
# You need to have kagglehub installed: pip install kagglehub
#
# On first run it might ask you to authenticate with Kaggle.
# If you don't have a Kaggle account, you can also download the dataset
# manually from https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic

set -euo pipefail

echo "=== Downloading Skin Cancer ISIC Dataset ==="

# check kagglehub is installed
python3 -c "import kagglehub" 2>/dev/null || {
    echo "Installing kagglehub..."
    pip install kagglehub
}

# download and copy to local dataset/
python3 << 'PYEOF'
import kagglehub
import os, shutil

print("Downloading from Kaggle...")
src = kagglehub.dataset_download("nodoubttome/skin-cancer9-classesisic")
print(f"Got it: {src}")

dst = "dataset/Skin cancer ISIC The International Skin Imaging Collaboration"
os.makedirs(dst, exist_ok=True)

for split in ["Train", "Test"]:
    s = os.path.join(src, "Skin cancer ISIC The International Skin Imaging Collaboration", split)
    d = os.path.join(dst, split)
    if os.path.exists(s):
        if not os.path.exists(d):
            shutil.copytree(s, d)
            print(f"Copied {split}/ -> {d}")
        else:
            print(f"{split}/ already exists, skipping")
    else:
        print(f"WARNING: {split} not found at source: {s}")
PYEOF

echo ""
echo "Done. Dataset is in dataset/"
