# Skin Cancer CNN — quick commands so I don't have to remember the flags
# Run `make` or `make help` to see what's available.

.DEFAULT_GOAL := help

# --- Variables you might want to override ---
CONDA_ENV  ?= cvenv_pytorch
CONDA_RUN  ?= ~/anaconda3/bin/conda run -n $(CONDA_ENV)
PYTHON     ?= $(CONDA_RUN) python
KAGGLE := ~/anaconda3/bin/conda run -n cvenv kaggle

# If you're not using conda, just override PYTHON:
#   make train PYTHON=python3

KAGGLE_USER  ?= dinisakulov
KAGGLE_SLUG  ?= final-skin-cancer
MODEL_PATH  ?= models/best_model.pth
DATA_DIR    ?= dataset
PORT        ?= 8000
IMAGE_TAG   ?= skin-cnn-api
NOTEBOOK    ?= notebooks/skin_cancer_cnn_kaggle.ipynb

# ---------------------------------------------------------------------------
# Default: print help
# ---------------------------------------------------------------------------
help:  ## Show this help
	@echo "Skin Cancer CNN — Makefile"
	@echo ""
	@echo "Usage: make [target] [VAR=value ...]"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Examples:"
	@echo "  make train DATA_DIR=/path/to/dataset"
	@echo "  make evaluate MODEL_PATH=models/run_001/best_model.pth"
	@echo "  make api PORT=8080"
	@echo "  make test PYTHON=python3"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
install:  ## pip install the package + all deps
	$(PYTHON) -m pip install -e .
	@echo "Done — package installed in dev mode."

install-deps:  ## Install just the requirements (no editable install)
	$(PYTHON) -m pip install -r requirements.txt
	@echo "Done — dependencies installed."

# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
train:  ## Train the model using config/config.yaml
	$(PYTHON) -m src.train --data-dir "$(DATA_DIR)"

evaluate:  ## Evaluate a saved checkpoint on the test set
	$(PYTHON) -m src.evaluate \
		--checkpoint "$(MODEL_PATH)" \
		--data-dir "$(DATA_DIR)/Skin cancer ISIC The International Skin Imaging Collaboration/Test" \
		--output-dir outputs/eval

infer:  ## Run inference on a single image (set IMG=path/to/img.jpg)
	@if [ -z "$(IMG)" ]; then \
		echo "Usage: make infer IMG=/path/to/lesion.jpg"; \
		exit 1; \
	fi
	$(PYTHON) -m src.inference --model "$(MODEL_PATH)" --image "$(IMG)" --top-k 3

# ---------------------------------------------------------------------------
# API server
# ---------------------------------------------------------------------------
api:  ## Start FastAPI server locally
	uvicorn src.api:app --host 0.0.0.0 --port $(PORT) --reload

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------
docker-build:  ## Build the Docker image
	docker build -t $(IMAGE_TAG) .

docker-run:  ## Run the Docker container (mounts ./models)
	docker run -p $(PORT):8000 -v $$(pwd)/models:/app/models $(IMAGE_TAG)

docker-up:  ## docker-compose up
	docker-compose up

docker-down:  ## docker-compose down
	docker-compose down

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------
test:  ## Run the unit tests
	$(PYTHON) -m pytest tests/ -v

# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------
notebook:  ## Open the Kaggle notebook in Jupyter
	@echo "Starting Jupyter in notebooks/ ..."
	jupyter notebook "$(NOTEBOOK)"

lab:  ## Open JupyterLab
	jupyter lab notebooks/

# ---------------------------------------------------------------------------
# Housekeeping
# ---------------------------------------------------------------------------
clean:  ## Remove caches, compiled files, and temporary outputs
	@echo "Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
	@echo "Clean."

clean-all: clean  ## Also remove outputs/ and logs/
	rm -rf outputs/* logs/* mlruns/
	@echo "All clean — outputs, logs, and mlruns wiped."

# ---------------------------------------------------------------------------
# Download dataset
# ---------------------------------------------------------------------------
download-data:  ## Download the ISIC dataset with kagglehub
	$(PYTHON) -c "import kagglehub; print(kagglehub.dataset_download('nodoubttome/skin-cancer9-classesisic'))"

# PHONY targets (these don't create files with the same name)
.PHONY: help install install-deps train evaluate infer api \
        docker-build docker-run docker-up docker-down \
        test notebook lab clean clean-all download-data

# ---------------------------------------------------------------------------
# Kaggle
# ---------------------------------------------------------------------------

klist:
	$(KAGGLE) kernels list -m

kpull:
	cd notebooks && $(KAGGLE) kernels pull $(KAGGLE_USER)/$(KAGGLE_SLUG) \
		-p $(KAGGLE_SLUG) -m

kpush:
	cd notebooks && $(KAGGLE) kernels push -p .

koutput:
	cd notebooks && $(KAGGLE) kernels output $(KAGGLE_USER)/$(KAGGLE_SLUG) \
		-p ./my_kernel_output
