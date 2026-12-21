# DistilBERT fine-tuning image. KerasHub keeps the WordPiece tokenizer inside
# the Keras model, so the exported SavedModel still accepts raw review strings.
FROM tensorflow/tensorflow:2.21.0-gpu

RUN pip install --no-cache-dir \
    pandas==2.3.2 \
    scikit-learn==1.7.2 \
    joblib==1.5.2 \
    keras-hub==0.33.0 \
    'nvidia-cudnn-cu12==9.*'

# The TensorFlow 2.21.0 image ships CUDA 12.3 / cuDNN 8, but the wheel was
# built against CUDA 12.5 / cuDNN 9. Put the pip cuDNN 9 libraries first.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

WORKDIR /repo
