# GPU training image for WSL2/Linux Docker with NVIDIA container support.
# Build: docker build -f docker/train-gpu.Dockerfile -t imdb/train:2.21.0-gpu .
# Run:   docker run --rm --gpus all -v "$PWD:/repo" -w /repo imdb/train:2.21.0-gpu \
#          python train.py --config cnn-text --device gpu --mixed-precision
FROM tensorflow/tensorflow:2.21.0-gpu

RUN pip install --no-cache-dir \
    pandas==2.3.2 \
    scikit-learn==1.7.2 \
    tensorflow-hub==0.16.1 \
    setuptools==80.9.0 \
    joblib==1.5.2

WORKDIR /repo
