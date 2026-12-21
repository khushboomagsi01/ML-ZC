# Gateway: CPU-only FastAPI service in front of TF Serving.
# The gateway only forwards raw text; TextVectorization is baked into each
# SavedModel served by TF Serving, so no TensorFlow is installed here.
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir \
    fastapi==0.119.1 \
    "uvicorn[standard]==0.38.0" \
    numpy==2.5.5 \
    requests==2.34.2 \
    tokenizers==0.23.3

COPY preprocess.py .
COPY gateway/serve.py .
COPY gateway/artifacts ./artifacts

EXPOSE 9696
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "9696"]
