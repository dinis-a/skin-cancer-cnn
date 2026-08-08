# --- Skin Lesion CNN API ---
# Build:  docker build -t skin-cnn-api .
# Run:    docker run -p 8000:8000 -v $(pwd)/models:/app/models skin-cnn-api
#
# The -v mount lets you put trained .pth files in models/ without
# rebuilding the image.

FROM python:3.10-slim

WORKDIR /app

# Install system deps (opencv needs libgl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn python-multipart

# Copy source code
COPY src/ ./src/
COPY config/ ./config/
COPY models/ ./models/

# Create outputs dir
RUN mkdir -p outputs

ENV MODEL_PATH=/app/models/best_model.pth
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
