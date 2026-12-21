# IMDB Sentiment Review Triage

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![KerasHub](https://img.shields.io/badge/KerasHub-0.33-D00000)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5?logo=kubernetes&logoColor=white)
![Best test macro-F1](<https://img.shields.io/badge/best%20test%20macro--F1-0.9024-blue>)
![Dataset](<https://img.shields.io/badge/dataset-IMDB%2050k-informational>)
![Licence](<https://img.shields.io/badge/licence-research%20use-lightgrey>)

**Capstone 1· ML Zoomcamp 2026**

A text-classification capstone that routes likely-negative movie reviews to a
human moderation or response queue. It compares lexical baselines,
from-scratch neural text models, a frozen Universal Sentence Encoder head, and a
fine-tuned DistilBERT — then serves the three neural models through TensorFlow
Serving and a FastAPI gateway, with Docker Compose and kind/Kubernetes evidence.

## Contents

- [Problem](#problem)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Models and protocol](#models-and-protocol)
- [Results](#results)
- [Quickstart](#quickstart)
- [API and serving](#api-and-serving)
- [Deployment](#deployment)
- [Repository layout](#repository-layout)
- [Quality checks](#quality-checks)
- [Limitations and next steps](#limitations-and-next-steps)
- [Citation](#citation)
- [Licence](#licence)

## Problem

A review platform receives far more reviews than a small trust-and-safety team
can read. Manual reading is slow, inconsistent and expensive; missing a burst of
negative reviews can damage trust, while over-blocking critical but legitimate
reviews suppresses useful feedback. The team needs a ranked queue, not another
dashboard.

**What we predict:** whether a review is `negative` or `positive`, with a
probability that can be used to rank reviews for human attention. The positive
class is not auto-published; the output is a triage signal, not an automatic
punishment.

**Who benefits:**

| User                   | Use                                                       |
| ---------------------- | --------------------------------------------------------- |
| Trust-and-safety team  | prioritise reviews that need a human read                 |
| Community/support team | route complaints and escalation candidates                |
| Review platform        | measure review sentiment at scale without auto-moderation |

**How the model changes a decision:** reviewers start with the highest negative
probability instead of the chronological queue. A threshold can be chosen against
team capacity, and every flagged review still gets a human decision.

**Evaluation metric.** The business metric is **recall on negative reviews** at a
useful precision. The model metrics below are accuracy, macro-F1 and ROC-AUC
because the dataset is balanced; **macro-F1 is the selection metric** so both
classes count equally.

## Architecture

![Training and serving architecture](docs/architecture.svg)

Training and serving share one contract. The CNN and BiGRU contain their own
`TextVectorization` layer, so the API accepts raw review strings. DistilBERT
exports a `token_ids` + `padding_mask` signature; the gateway uses the matching
`tokenizer.json` saved with the artifact, while the review text still enters the
API as raw text. TF-IDF and USE models are honest offline baselines; they are not
pretended to be servable SavedModels.

The gateway is CPU-only and stateless. It validates JSON and forwards the request
to TF Serving, which runs the SavedModel. Models are baked into both images rather
than bind-mounted, avoiding the WSL2/Windows 9P loader hang and matching the
`kind load` workflow.

## Dataset

[Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
(Maas et al., ACL 2011):

| Fact             | Value                                                               |
| ---------------- | ------------------------------------------------------------------- |
| Source           | `https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz` |
| Archive size     | 84,125,825 bytes                                                    |
| md5              | `7c2ac02c03563afcf9b574c7e56c153a`                                |
| Labelled reviews | 50,000: 25,000 train + 25,000 test, balanced                        |
| Classes          | `negative`, `positive`                                          |
| Extra data       | 50,000 unlabelled reviews, deliberately ignored                     |
| Licence          | Research use; cite the paper, do not redistribute raw reviews       |

`make data` downloads the archive, verifies the md5, extracts it, and asserts
25,000 train and 25,000 test files with balanced classes. The raw text and derived
manifest are gitignored.

**Duplicate audit.** 123 train reviews exactly match a test review after
HTML/whitespace normalisation. They are removed from train before modelling and
listed in `data/processed/duplicates.json`. The official 25,000-review test split
is never used for fitting or model selection.

## Exploratory data analysis

![Review length distribution](docs/figures/eda_lengths.png)

Full notebook: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (executed).

The train reviews have a median length of **174 words**, mean **233.8 words**, and
a long tail up to **2,470 words**. The 256-token sequence length covers the vast
majority of reviews; the truncation share is reported in the notebook. Text is
lowercased and punctuation is stripped by `TextVectorization` inside the model
graph. Classes are balanced by construction, so accuracy is meaningful; macro-F1
is still used so both classes count equally.

The duplicate overlap is the main leakage risk in this dataset, and it is handled
before the split. The remaining error signal is semantic: mixed, sarcastic or
contrastive reviews where lexical polarity and local phrase order disagree.

## Models and protocol

The official 25,000-review test split is touched only by `test.py`. The four core
configs use **5-fold stratified cross-validation on the official train split**
with a fixed epoch budget; fold 0 is the held-out development split used for the
exported models. Selection is by mean CV macro-F1 for those four. USE and
DistilBERT are stretch comparisons evaluated on fold 0 and the official test
split, not added to the CV table. Seeds are fixed at 42.

| Config              | Input / model                                                          | Served     |
| ------------------- | ---------------------------------------------------------------------- | ---------- |
| `tfidf-lr`        | word 1-2 gram TF-IDF + LogisticRegression                              | offline    |
| `tfidf-svc`       | same TF-IDF + calibrated LinearSVC                                     | offline    |
| `cnn-text`        | 20k vocab, 256 tokens, Embedding → Conv1D → global max pool → dense | TF Serving |
| `bigru-text`      | same tokens, Embedding → BiGRU → global max pool → dense            | TF Serving |
| `use-head`        | frozen Universal Sentence Encoder embeddings → dense head             | offline    |
| `distilbert-text` | KerasHub DistilBERT fine-tune, 30,522 vocab, 256 tokens                | TF Serving |

**Why this roster.** The TF-IDF models are strong, cheap and interpretable
baselines. The CNN and BiGRU learn local n-grams and sequence order from scratch.
USE tests frozen transfer, and DistilBERT tests full transformer fine-tuning. The
comparison separates representation quality from architecture and training cost.

**Serving contract.** CNN and BiGRU bake `TextVectorization` into the SavedModel,
so TF Serving takes raw text. DistilBERT exports a token-id signature and ships
`tokenizer.json`; the gateway tokenizes once and forwards `token_ids` plus
`padding_mask`. No second feature implementation is allowed to drift between
training and serving.

## Results

Validation is fold 0 (4,976 reviews); test is the official 25,000-review split.
The CV column is mean +/- standard deviation over five folds.

| Config              | Params     | Val acc | Val macro-F1 | Val ROC-AUC | Test acc         | Test macro-F1    | Test ROC-AUC     |
| ------------------- | ---------- | ------- | ------------ | ----------- | ---------------- | ---------------- | ---------------- |
| `tfidf-lr`        | 200,000    | 0.8993  | 0.8993       | 0.9628      | 0.8936           | 0.8935           | 0.9595           |
| `tfidf-svc`       | 200,000    | 0.9080  | 0.9079       | 0.9680      | **0.9024** | **0.9024** | **0.9647** |
| `cnn-text`        | 2,650,434  | 0.8883  | 0.8883       | 0.9556      | 0.8765           | 0.8765           | 0.9482           |
| `bigru-text`      | 2,642,882  | 0.8812  | 0.8812       | 0.9520      | 0.8654           | 0.8653           | 0.9414           |
| `use-head`        | 131,842    | 0.8680  | 0.8680       | 0.9398      | 0.8611           | 0.8611           | 0.9385           |
| `distilbert-text` | 66,955,010 | 0.8989  | 0.8989       | 0.9615      | 0.8923           | 0.8923           | 0.9580           |

![Official test macro-F1 for every model](docs/figures/test_comparison.png)

| Config         | CV folds | CV accuracy                 | CV macro-F1                 | CV ROC-AUC                  |
| -------------- | -------- | --------------------------- | --------------------------- | --------------------------- |
| `tfidf-lr`   | 5        | 0.8950 +/- 0.0037           | 0.8950 +/- 0.0037           | 0.9620 +/- 0.0018           |
| `tfidf-svc`  | 5        | **0.9042 +/- 0.0038** | **0.9041 +/- 0.0038** | **0.9675 +/- 0.0014** |
| `cnn-text`   | 5        | 0.8852 +/- 0.0018           | 0.8852 +/- 0.0018           | 0.9536 +/- 0.0017           |
| `bigru-text` | 5        | 0.8732 +/- 0.0033           | 0.8732 +/- 0.0033           | 0.9458 +/- 0.0017           |

![CV macro-F1 and official test marker](docs/figures/model_comparison.png)

**The lexical baseline still wins.** Calibrated LinearSVC reaches **0.9024 test
accuracy and macro-F1**. Fine-tuned DistilBERT is close at **0.8923**, essentially
tied with TF-IDF logistic regression, while the from-scratch CNN/BiGRU reach
0.8765 and 0.8654 and the frozen USE head reaches 0.8611. That is a useful result,
not a failure: on a 25k-review balanced benchmark, word n-grams are a very strong
signal, and the 4 GB GPU budget forced DistilBERT to use batch 4, 256 tokens and
only three epochs. The pretrained transformer cost 66.9M parameters and about 22
minutes of GPU training, versus seconds for the SVC, but did not recover the gap.

![Confusion matrices on the official test split](docs/figures/confusion_matrices.png)

Per-class recall on the official test split:

| Class    | `tfidf-lr` | `tfidf-svc`   | `cnn-text` | `bigru-text` | `use-head` | `distilbert-text` |
| -------- | ------------ | --------------- | ------------ | -------------- | ------------ | ------------------- |
| negative | 0.886        | **0.896** | 0.875        | 0.887          | 0.867        | 0.884               |
| positive | 0.901        | **0.909** | 0.878        | 0.844          | 0.855        | 0.901               |

The SVC is best balanced: 0.896 negative and 0.909 positive recall. DistilBERT
(0.884 / 0.901) and TF-IDF logistic regression (0.886 / 0.901) are close. USE is
more asymmetric (0.867 / 0.855). The CNN gets 0.875 / 0.878, while the BiGRU is
the most asymmetric at 0.887 / 0.844, consistent with its lower macro-F1. The main
error mode is mixed or sarcastic reviews whose lexical polarity and local phrase
order disagree.

![Training curves](docs/figures/training_curves.png)

All three neural models overfit quickly. Training accuracy reaches about 0.99 for
the CNN and BiGRU and 0.952 for DistilBERT, while validation plateaus around
0.88–0.90. Early stopping restores the best validation weights. DistilBERT is
clearly the strongest neural model here, but with this GPU budget it still does
not beat the calibrated lexical baseline; more epochs, longer sequences or a
larger transformer would be the next experiment.

Results are reproducible from `artifacts/`:

```bash
make summary     # markdown tables from metadata + test_report + CV JSON
make figures     # docs/figures/*.png
```

## Quickstart

Prerequisites: Python 3.12, GNU Make, and Docker for the serving targets.
`make setup` creates `.venv` and installs the pinned requirements; on Windows the
Makefile selects `.venv/Scripts/python.exe`.

```bash
make setup
make data
make train-all          # tfidf-lr, tfidf-svc, cnn-text, bigru-text
make cv                 # 5-fold CV on the official train split
make use                # cache frozen USE embeddings + train USE head
make distilbert         # KerasHub DistilBERT fine-tune on GPU via Docker
make test               # official 25k test split, once
make summary figures
```

`make test` evaluates all six models; the DistilBERT CPU pass takes about 30
minutes. For the fast check, use `make check` (five models plus README
consistency). `make check-full` includes DistilBERT.

The commands can also be run directly:

```powershell
.\.venv\Scripts\python.exe train.py --config cnn-text --epochs 6
.\.venv\Scripts\python.exe tools\extract_use_embeddings.py
.\.venv\Scripts\python.exe train.py --config use-head
.\.venv\Scripts\python.exe test.py
.\.venv\Scripts\python.exe tools\cv.py --configs tfidf-lr,cnn-text,bigru-text
```

DistilBERT is trained through `make distilbert` because KerasHub's preset loader
has a Windows path-separator bug and the model needs the CUDA container. The
resulting SavedModel and `tokenizer.json` are portable; `test.py` and the gateway
run them on Windows/CPU.

### GPU path

The code is GPU-ready but CPU-first. `train.py` accepts
`--device auto|cpu|gpu` and `--mixed-precision`; `--device gpu` fails loudly if
TensorFlow cannot see a GPU, and `--mixed-precision` only enables float16 when a
GPU is visible. The checked-in CPU results were produced on native Windows, where
TensorFlow 2.21 does not expose CUDA. The supported GPU path is WSL2 or the
pinned container:

```bash
make train-gpu CONFIG=cnn-text EPOCHS=6
```

That target builds `docker/train-gpu.Dockerfile` from
`tensorflow/tensorflow:2.21.0-gpu` and runs with `--gpus all`. DistilBERT has its
own image and target:

```bash
make distilbert DISTILBERT_EPOCHS=3
```

`docker/distilbert-gpu.Dockerfile` adds KerasHub and cuDNN 9 (the TensorFlow
2.21.0 image ships cuDNN 8, which makes TensorFlow skip the GPU). The fine-tune
uses batch 4 and 256 tokens to fit the 4 GB RTX 3050 Ti; the same code trains on
CPU, so a GPU is optional rather than a dependency.

## API and serving

Build both images and start the stack:

```bash
make images
make compose-up                 # gateway :9696, TF Serving :8501
```

If port 9696 is already used by another local project:

```powershell
$env:GATEWAY_PORT = "9697"
docker compose up -d
```

| Endpoint                | Contract                                                                                            |
| ----------------------- | --------------------------------------------------------------------------------------------------- |
| `GET /health`         | `{"status":"ok","models":["bigru-text","cnn-text","distilbert-text"],"default_model":"cnn-text"}` |
| `GET /metadata`       | classes, input spec, per-model metadata                                                             |
| `POST /predict`       | `{"text": "...", "model": "cnn-text"}`                                                            |
| `POST /predict/batch` | `{"texts": ["...", "..."], "model": "bigru-text"}`                                                |

```bash
curl http://localhost:9696/health
curl http://localhost:9696/metadata

curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"A wonderful, moving film with brilliant performances.","model":"cnn-text"}'
```

```json
{
  "class": "positive",
  "probability": 0.9999994,
  "probabilities": {"positive": 1.0, "negative": 0.0},
  "model": "cnn-text"
}
```

Batch requests accept up to 64 texts:

```bash
curl -X POST http://localhost:9696/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts":["Loved it","Hated it"],"model":"bigru-text"}'
```

TF Serving itself accepts the string input contract directly:

```bash
curl -X POST http://localhost:8501/v1/models/cnn-text:predict \
  -H "Content-Type: application/json" \
  -d '{"instances":[{"text":"The movie was wonderful."}]}'
```

The CLI client is:

```bash
python predict.py --text "A wonderful, moving film." --model cnn-text --url http://localhost:9696
```

**Serving parity.** `make parity` sends 16 official-test reviews through both the
local SavedModel and TF Serving. The observed max absolute difference is
`0.00000000` for `cnn-text` and `bigru-text`, and `0.00000024` for
`distilbert-text`, so the exported graphs and the served graphs agree. The
gateway can call `distilbert-text` with the same raw-text JSON as the other
models.

## Deployment

### Docker Compose

`make images` builds the TF Serving image with all three SavedModels baked in and
the CPU-only gateway image. `make compose-up` starts both. The gateway defaults to
host port 9696; override it with `GATEWAY_PORT` when another project owns 9696.

### Kubernetes (kind)

The local deployment uses kind, two baked images, a namespace, Deployments,
Services, a NodePort, and an HPA that scales the gateway from 2 to 5 replicas at
70% CPU.

```bash
make kind-up
make metrics-server
kubectl -n imdb-sentiment get pods,svc,hpa
make load-test URL=http://localhost:9698 REQUESTS=800 CONCURRENCY=64
```

The checked-in kind config maps the gateway NodePort 30096 to host port **9698**
so this cluster can coexist with the existing Capstone 2 cluster on 9696. Change
`k8s/kind-config.yaml` to 9696 if that port is free. The full command transcript
and observed HPA behaviour are in [`docs/k8s_evidence.txt`](docs/k8s_evidence.txt).

The HPA needs metrics-server; `make metrics-server` applies the upstream manifest
and patches it with `--kubelet-insecure-tls` for kind. If `kind` or `kubectl` are
not on PATH, pass their paths to Make, e.g.
`make kind-up KIND="C:\path\to\kind.exe" KUBECTL="C:\path\to\kubectl.exe"`.

## Repository layout

```text
capstone3-imdb-sentiment/
├── data/download_data.py        # md5-checked download, extract, count assertions
├── preprocess.py                # manifest, duplicate removal, deterministic folds
├── features.py                  # TextVectorization contract
├── train.py                     # TF-IDF / CNN / BiGRU / USE / DistilBERT training
├── test.py                      # independent official-test evaluation
├── predict.py                   # CLI client for the gateway
├── gateway/
│   ├── serve.py                 # FastAPI JSON gateway
│   └── Dockerfile               # CPU-only gateway image
├── docker/
│   ├── train.Dockerfile         # CPU training image
│   ├── train-gpu.Dockerfile     # CUDA training image
│   └── distilbert-gpu.Dockerfile # KerasHub + cuDNN 9 image
├── docker-compose.yml
├── k8s/                         # namespace, deployments, services, HPA, kind config
├── notebooks/
│   ├── 01_eda.ipynb             # executed EDA
│   └── 02_results.ipynb         # executed results walkthrough
├── tools/
│   ├── cv.py                    # resumable 5-fold CV
│   ├── extract_use_embeddings.py
│   ├── summary.py               # tables from artifacts
│   ├── make_figures.py          # README figures from artifacts
│   ├── build_serving_image.py   # bake SavedModels into TF Serving
│   ├── sync_gateway_artifacts.py
│   ├── parity.py                # local SavedModel vs TF Serving check
│   ├── load_test.py             # concurrent gateway load test
│   └── check_readme.py          # README/artifact consistency guard
├── docs/
│   ├── architecture.svg         # training → model → gateway → TF Serving sketch
│   ├── figures/                 # generated EDA + results figures
│   └── k8s_evidence.txt         # HPA / serving verification log
├── requirements.txt             # pinned runtime dependencies
├── requirements-dev.txt         # notebooks + plotting
├── Makefile
└── artifacts/<config>/          # metadata.json, history.csv, SavedModel/1/
```

## Quality checks

`make check` runs the fast test evaluation (five models, skipping the ~30-minute
DistilBERT CPU pass) and then `tools/check_readme.py`, which asserts the README
against the artifacts: dataset md5 and review counts, class names, each config's
validation/test metrics to four decimal places, CV means ± std, figure links and
K8s evidence. Current result:

```text
TEST-OK
README-OK 45/45
```

`make check-full` includes DistilBERT. The EDA and results notebooks are saved
with their outputs, so tables and charts can be inspected without rerunning
training. The official test split is evaluated once by `test.py`; CV and
development use only the train split.

Before handoff, tag the exact commit used for submission. The repository is not
yet tagged.

## Citation

If you use the dataset, cite the original paper:

```bibtex
@inproceedings{maas2011learning,
  title     = {Learning Word Vectors for Sentiment Analysis},
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T. and
               Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for
               Computational Linguistics: Human Language Technologies},
  pages     = {142--150},
  year      = {2011}
}
```

## Licence

The IMDB dataset is provided for research use; cite the paper and do not
redistribute raw reviews. Code and model artifacts in this directory are provided
for coursework review and reproduction of the capstone results.
