# Skin Cancer CNN

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ed.svg)](Dockerfile)
[![CI](https://github.com/dinis-a/skin-cancer-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/dinis-a/skin-cancer-cnn/actions)

A CNN-based classifier for skin lesions using the ISIC dataset. Classifies dermoscopic images into 9 categories — some benign, some malignant. Built this as a portfolio project to get more hands-on with medical imaging deep learning.

Basically took a Kaggle dataset, wired up transfer learning with EfficientNet, added a bunch of augmentations, and got reasonable results. The notebook is what I actually ran on Kaggle; the Python package is the cleaned-up version.


---

## What it does

Given a dermoscopic image of a skin lesion, it tries to figure out which of these 9 categories it falls into:

- Actinic Keratosis (AK) — pre-cancerous
- Basal Cell Carcinoma (BCC) — malignant, most common type
- Dermatofibroma (DF) — benign
- Melanoma (MEL) — malignant, the dangerous one
- Nevus (NV) — benign mole
- Pigmented Benign Keratosis (PBK) — benign
- Seborrheic Keratosis (SK) — benign
- Squamous Cell Carcinoma (SCC) — malignant
- Vascular Lesion (VASC) — benign

The dataset is small (2,357 images) and imbalanced (way more melanomas and nevi than the rest). So I had to compensate with class weights and heavy augmentation. Without that the model basically just guessed melanoma for everything.


---

## Dataset

From Kaggle: [Skin Cancer ISIC — 9 Classes](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic). These all come from the ISIC archive.

Dataset structure is just class folders inside Train/Test splits:

```
Train/
  actinic keratosis/    (114 images)
  basal cell carcinoma/ (376 images)
  dermatofibroma/       (95 images)
  melanoma/             (438 images)
  nevus/                (357 images)
  ...
Test/
  (same structure, smaller)
```

Only 2,357 images total. For image classification that's pretty small, which is why I went with transfer learning instead of training from scratch. The custom CNN I built works okay-ish but EfficientNet blows it out of the water.


---

## Model

Started with ResNet-50 but EfficientNet gave slightly better results on this dataset so I stuck with it.

Also experimented with EfficentNet-B3 — a tiny bit better accuracy but the training time doubled, not really worth it for this dataset size.

---

## Project structure

```
skin_cnn/
├── README.md
├── requirements.txt
├── setup.py
├── Dockerfile                      # container for the API
├── docker-compose.yml
├── config/
│   └── config.yaml                 # all the knobs and dials
├── src/
│   ├── __init__.py
│   ├── config.py                   # reads the yaml
│   ├── data_loader.py              # dataset class + augmentations
│   ├── model.py                    # custom CNN + efficientnet + factory
│   ├── train.py                    # training loop (run this to train)
│   ├── evaluate.py                 # test set eval + confusion matrix
│   ├── inference.py                # predict on new images + gradcam
│   ├── api.py                      # FastAPI server
│   └── utils.py                    # plotting, metrics, checkpoint save/load
├── notebooks/
│   └── skin_cancer_cnn_kaggle.ipynb   # what I run on Kaggle
├── tests/
│   └── test_model.py               # mostly sanity checks on model shapes
├── scripts/
│   └── download_dataset.sh
├── models/                         # saved .pth files (gitignored)
└── outputs/                        # plots and metrics (gitignored)
```

---

## Setup & running it

Need Python 3.9+ and PyTorch. GPU helps a lot but not strictly required.

```bash
git clone https://github.com/dinis-a/skin-cancer-cnn.git
cd skin-cancer-cnn
pip install -r requirements.txt
```

Get the dataset (pick one):

```bash
# Option A: use the script (needs kagglehub)
bash scripts/download_dataset.sh

# Option B: download from Kaggle manually and put it in dataset/

# Option C: add dataset to kernel-metadata.json
```

### Training

Edit config.yaml to taste, then:

```bash
python -m src.train
```

That'll do an 80/20 train/val split (stratified), train with class weights + augmentation, early stop when val loss plateaus, and save the best checkpoint to models/. Outputs go to outputs/<timestamp>/. The training history and confusion matrix get saved there.

If you're on a GPU with limited VRAM, drop the batch size in config.yaml. I usually run 32 on Kaggle's T4, but 16 should work on pretty much anything.

### Evaluating a trained model

```bash
python -m src.evaluate \
    --checkpoint models/best_model_whatever.pth \
    --data-dir "dataset/Skin cancer ISIC The International Skin Imaging Collaboration/Test" \
    --output-dir outputs/eval
```

Prints the full classification report and saves confusion matrix + metrics json.

### Running inference on new images

```bash
python -m src.inference \
    --model models/best_model.pth \
    --image path/to/some_lesion.jpg \
    --top-k 3
```

Or from Python:

```python
from src.inference import SkinLesionPredictor

p = SkinLesionPredictor("models/best_model.pth")
result = p.predict("lesion.jpg")
print(result["prediction"], f"({result['confidence']:.1%})")
```

### REST API (FastAPI)

There's a FastAPI server you can run to serve predictions over HTTP. Comes with auto-generated Swagger docs.

```bash
# Start the server
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Open the interactive docs
# http://localhost:8000/docs
```

Endpoints:
| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/predict` | Upload an image, get prediction + confidence |
| `GET` | `/health` | Health check (verifies model loaded) |
| `GET` | `/model-info` | Model metadata (classes, device, etc.) |
| `GET` | `/docs` | Swagger UI |

Quick curl test:
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@some_lesion.jpg" \
  -F "top_k=3"
```

### Docker

```bash
# Build the image
docker build -t skin-cnn-api .

# Run it (mount your models directory so you can drop in .pth files)
docker run -p 8000:8000 -v $(pwd)/models:/app/models skin-cnn-api

# Or with docker compose
docker compose up
```

The API returns JSON like:
```json
{
  "prediction": "melanoma",
  "prediction_label": "MEL",
  "confidence": 0.934,
  "top_k": [
    {"class": "melanoma", "label": "MEL", "confidence": 0.934},
    {"class": "nevus", "label": "NV", "confidence": 0.041},
    {"class": "basal cell carcinoma", "label": "BCC", "confidence": 0.018}
  ],
  "filename": "lesion.jpg"
}
```

---

## Results

Honestly, results vary a lot depending on the run. The test set is tiny (118 images, some classes have only 3 samples) so the test metrics are noisy. With EfficientNet-B0 I've seen val accuracy around 70-75%, but test metrics are all over the place — anywhere from 65-70% depending on the split. Overfitting kicks in hard after about epoch 15-20 since there's only ~1,800 training images.

---

## GradCAM

The inference module has basic GradCAM support — it hooks into the last conv layer and generates heatmaps showing what the model was looking at. This is useful for sanity-checking whether it's actually focusing on the lesion or just random background stuff.

From what I've seen it mostly focuses on the right areas, though occasionally it latches onto hair or some marks in the dermoscopic images. Need to add some preprocessing to remove those.

---

## References

- ISIC Archive: https://www.isic-archive.com/
- Dataset on Kaggle: https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic
- "Dermatologist-level classification of skin cancer with deep neural networks" — Esteva et al. (2017) — the paper that got me interested in this