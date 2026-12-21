# IMDB sentiment review triage — Capstone 3 backup
# Plan of record: ../../capstone3-plan.md
PYTHON   ?= python
VENV     ?= .venv
KIND     ?= kind
KUBECTL  ?= kubectl
TRAIN_IMG := imdb/train:2.21.0
TRAIN_GPU_IMG := imdb/train:2.21.0-gpu
DISTILBERT_GPU_IMG := imdb/distilbert:2.21.0-gpu
CONFIG   ?= cnn-text
EPOCHS   ?= 6
DISTILBERT_EPOCHS ?= 3
DEVICE   ?= auto
MIXED    ?= 0
CONFIGS  ?= tfidf-lr,cnn-text,bigru-text
URL      ?= http://localhost:9697
TFSERVING_URL ?= http://localhost:8501
REQUESTS ?= 400
CONCURRENCY ?= 32
TEST_SKIP ?= distilbert-text

MIXED_FLAG := $(if $(filter 1,$(MIXED)),--mixed-precision,)

ifeq ($(OS),Windows_NT)
PY := $(VENV)/Scripts/python.exe
else
PY := $(VENV)/bin/python
endif

.DEFAULT_GOAL := help

.PHONY: help setup data train train-all cv use-cache use distilbert-image distilbert test summary figures \
        train-image train-docker train-gpu-image train-gpu serving-image gateway-image images \
        serve compose-up compose-down compose-logs parity load-test kind-up kind-down k8s-apply metrics-server check check-full clean

help:
	@echo "setup          create .venv + install pinned requirements"
	@echo "data           download + md5 + extract IMDB (84 MB)"
	@echo "train          one config (CONFIG=cnn-text|bigru-text|tfidf-lr|tfidf-svc|use-head|distilbert-text)"
	@echo "               DEVICE=auto|cpu|gpu  MIXED=1 for float16 on GPU"
	@echo "train-all      tfidf-lr, tfidf-svc, cnn-text, bigru-text"
	@echo "cv             5-fold CV on the official train split (resumable)"
	@echo "use-cache      extract frozen Universal Sentence Encoder embeddings"
	@echo "use            train the USE-head comparison model"
	@echo "distilbert-image build the KerasHub DistilBERT GPU image"
	@echo "distilbert     fine-tune DistilBERT on GPU and export token-id SavedModel"
	@echo "test           evaluate artifacts on the official 25k test split"
	@echo "summary        results tables from artifacts (markdown)"
	@echo "figures        results charts into docs/figures/"
	@echo "train-image    build the CPU training/eval image"
	@echo "train-docker   train CONFIG inside the pinned CPU image"
	@echo "train-gpu-image build the CUDA training image"
	@echo "train-gpu      train CONFIG on GPU via Docker (--gpus all)"
	@echo "images         bake the TF Serving + gateway images"
	@echo "compose-up     run the stack (gateway :9696, TF Serving :8501)"
	@echo "parity         local SavedModel vs TF Serving predictions"
	@echo "load-test      concurrent gateway load test (URL=...)"
	@echo "kind-up        local Kubernetes deployment (gateway :9698)"
	@echo "metrics-server install metrics-server (needed for the HPA in kind)"
	@echo "check          fast test pass (skips DistilBERT CPU) + README consistency"
	@echo "check-full     full test pass including DistilBERT CPU (~30 min) + README"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m ensurepip --upgrade
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

data:
	$(PY) data/download_data.py

train:
	$(PY) train.py --config $(CONFIG) --epochs $(EPOCHS) --device $(DEVICE) $(MIXED_FLAG)

train-all:
	$(PY) train.py --config tfidf-lr
	$(PY) train.py --config tfidf-svc
	$(PY) train.py --config cnn-text --epochs $(EPOCHS) --device $(DEVICE) $(MIXED_FLAG)
	$(PY) train.py --config bigru-text --epochs $(EPOCHS) --device $(DEVICE) $(MIXED_FLAG)

cv:
	$(PY) tools/cv.py --configs $(CONFIGS) --device $(DEVICE) $(MIXED_FLAG)

use-cache:
	$(PY) tools/extract_use_embeddings.py --device $(DEVICE)

use: use-cache
	$(PY) train.py --config use-head --device $(DEVICE)

distilbert-image:
	docker build -f docker/distilbert-gpu.Dockerfile -t $(DISTILBERT_GPU_IMG) .

distilbert: distilbert-image
	docker run --rm --gpus all -e TF_NUM_INTRAOP_THREADS=8 -e TF_NUM_INTEROP_THREADS=4 \
		-e HF_HOME=/cache -v "imdb-hf-cache:/cache" \
		-v "$(CURDIR):/repo" -w /repo $(DISTILBERT_GPU_IMG) \
		python train.py --config distilbert-text --epochs $(DISTILBERT_EPOCHS) --device gpu

test:
	$(PY) test.py

summary:
	$(PY) tools/summary.py

figures:
	$(PY) tools/make_figures.py

train-image:
	docker build -f docker/train.Dockerfile -t $(TRAIN_IMG) .

train-docker: train-image
	docker run --rm -e TF_NUM_INTRAOP_THREADS=16 -e TF_NUM_INTEROP_THREADS=4 \
		-v "$(CURDIR):/repo" -w /repo $(TRAIN_IMG) \
		python train.py --config $(CONFIG) --epochs $(EPOCHS) --device cpu

train-gpu-image:
	docker build -f docker/train-gpu.Dockerfile -t $(TRAIN_GPU_IMG) .

train-gpu: train-gpu-image
	docker run --rm --gpus all -e TF_NUM_INTRAOP_THREADS=8 -e TF_NUM_INTEROP_THREADS=4 \
		-v "$(CURDIR):/repo" -w /repo $(TRAIN_GPU_IMG) \
		python train.py --config $(CONFIG) --epochs $(EPOCHS) --device gpu --mixed-precision

serving-image:
	$(PY) tools/build_serving_image.py

gateway-image:
	$(PY) tools/sync_gateway_artifacts.py
	docker build -f gateway/Dockerfile -t imdb/gateway:latest .

images: serving-image gateway-image

serve: compose-up

compose-up: images
	docker compose up -d

compose-down:
	docker compose down

compose-logs:
	docker compose logs -f

parity:
	$(PY) tools/parity.py --url $(TFSERVING_URL)

load-test:
	$(PY) tools/load_test.py --url $(URL) --requests $(REQUESTS) --concurrency $(CONCURRENCY)

kind-up: images
	$(KIND) create cluster --name imdb-sentiment --config k8s/kind-config.yaml
	$(KIND) load docker-image imdb/tfserving:latest imdb/gateway:latest --name imdb-sentiment
	$(KUBECTL) apply -f k8s/namespace.yaml
	$(KUBECTL) apply -f k8s/tfserving.yaml -f k8s/gateway.yaml -f k8s/hpa.yaml

kind-down:
	$(KUBECTL) delete -f k8s/tfserving.yaml -f k8s/gateway.yaml -f k8s/hpa.yaml --ignore-not-found
	$(KIND) delete cluster --name imdb-sentiment

k8s-apply:
	$(KUBECTL) apply -f k8s/namespace.yaml
	$(KUBECTL) apply -f k8s/tfserving.yaml -f k8s/gateway.yaml -f k8s/hpa.yaml

metrics-server:
	$(KUBECTL) apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
	$(KUBECTL) -n kube-system patch deployment metrics-server --type=json \
		--patch-file k8s/metrics-server-patch.json

check:
	$(PY) test.py --skip $(TEST_SKIP)
	$(PY) tools/check_readme.py

check-full:
	$(PY) test.py
	$(PY) tools/check_readme.py

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.venv', 'logs')]"
