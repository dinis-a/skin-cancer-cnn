"""FastAPI server for skin lesion inference.

Start with:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

Then open http://localhost:8000/docs for the Swagger UI.
"""

import os
import io
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.inference import SkinLesionPredictor

# --- App setup ---------------------------------------------------------

app = FastAPI(
    title="Skin Lesion CNN API",
    description="""
    Classifies dermoscopic images into 9 skin lesion categories.

    **Classes:** Actinic Keratosis, Basal Cell Carcinoma, Dermatofibroma,
    Melanoma, Nevus, Pigmented Benign Keratosis, Seborrheic Keratosis,
    Squamous Cell Carcinoma, Vascular Lesion.

    ⚠️ This is a research tool — not for clinical diagnosis.
    """,
    version="1.0.0",
)

# Load model at startup (lazy — loaded on first request)
_predictor: Optional[SkinLesionPredictor] = None
MODEL_PATH = os.environ.get("MODEL_PATH", "models/best_model.pth")


def get_predictor() -> SkinLesionPredictor:
    """Lazy-load the model on first request."""
    global _predictor
    if _predictor is None:
        if not os.path.exists(MODEL_PATH):
            # Try to find any .pth file in models/
            model_dir = os.path.dirname(MODEL_PATH) or "models"
            candidates = list(Path(model_dir).glob("*.pth"))
            if candidates:
                model_path = str(candidates[0])
                print(f"Using model: {model_path}")
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"No model found at {MODEL_PATH}. Train a model first or set MODEL_PATH env var.",
                )
        else:
            model_path = MODEL_PATH

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _predictor = SkinLesionPredictor(model_path, device=device)

    return _predictor


# --- Endpoints ---------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    """Simple landing page pointing to docs and the predict endpoint."""
    return """
    <!DOCTYPE html>
    <html>
    <head><title>Skin Lesion CNN API</title>
    <style>
      body { font-family: -apple-system, sans-serif; max-width: 600px; margin: 80px auto; padding: 20px; }
      h1 { color: #2c3e50; }
      code { background: #f0f0f0; padding: 2px 6px; border-radius: 3px; }
      .warning { background: #fff3cd; border: 1px solid #ffc107; padding: 12px; border-radius: 6px; margin: 20px 0; }
      a { color: #2563eb; }
    </style></head>
    <body>
      <h1>🔬 Skin Lesion CNN API</h1>
      <p>Classifies dermoscopic images into 9 skin lesion categories.</p>

      <div class="warning">
        ⚠️ <strong>Research use only.</strong> Not for clinical diagnosis.
      </div>

      <h3>Endpoints</h3>
      <ul>
        <li><a href="/docs"><code>GET /docs</code></a> — Interactive Swagger UI</li>
        <li><code>POST /predict</code> — Upload an image, get classification</li>
        <li><code>GET /health</code> — Check if the service is up</li>
        <li><code>GET /model-info</code> — Model metadata</li>
      </ul>

      <h3>Quick test with curl</h3>
      <pre>curl -X POST http://localhost:8000/predict \\
  -F "file=@some_lesion.jpg" \\
  -F "top_k=3"</pre>
    </body>
    </html>
    """


@app.get("/health")
async def health():
    """Health check — also verifies model loads correctly."""
    try:
        predictor = get_predictor()
        return {
            "status": "healthy",
            "model_loaded": True,
            "device": str(predictor.device),
            "num_classes": predictor.num_classes,
        }
    except HTTPException:
        return {
            "status": "degraded",
            "model_loaded": False,
            "error": "Model file not found. Upload a model or set MODEL_PATH.",
        }


@app.get("/model-info")
async def model_info():
    """Return info about the loaded model."""
    p = get_predictor()
    return {
        "model_path": MODEL_PATH,
        "device": str(p.device),
        "num_classes": p.num_classes,
        "class_names": p.class_names,
        "class_labels": p.class_labels,
        "input_size": p.image_size,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Dermoscopic image (JPG/PNG)"),
    top_k: int = Query(3, ge=1, le=9, description="Number of top predictions"),
):
    """Upload a dermoscopic image and get the predicted skin lesion class.

    Returns the top-K predictions with confidence scores.

    Example with curl:
        curl -X POST "http://localhost:8000/predict?top_k=3" \\
             -F "file=@lesion.jpg"
    """
    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg", "image/bmp"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPG or PNG.",
        )

    # Read the uploaded image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image file.")

    # Save to a temp file (the predictor currently reads from disk)
    # TODO: refactor predictor to accept PIL images directly
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.save(tmp.name)
        tmp_path = tmp.name

    try:
        predictor = get_predictor()
        result = predictor.predict(tmp_path, top_k=top_k, return_probs=True)

        return {
            "prediction": result["prediction"],
            "prediction_label": result["prediction_label"],
            "confidence": result["confidence"],
            "top_k": result["top_k"],
            "probabilities": result.get("probabilities", {}),
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# --- Run directly ------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
