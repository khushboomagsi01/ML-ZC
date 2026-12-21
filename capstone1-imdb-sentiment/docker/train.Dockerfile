# CPU training/evaluation image, pinned.
FROM tensorflow/tensorflow:2.21.0

RUN pip install --no-cache-dir \
    pandas==2.3.2 \
    scikit-learn==1.7.2 \
    tensorflow-hub==0.16.1 \
    setuptools==80.9.0 \
    joblib==1.5.2

WORKDIR /repo
