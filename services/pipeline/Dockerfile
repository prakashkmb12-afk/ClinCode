# services/pipeline/Dockerfile - CPU image for the M2 NLP stages. Build from repo root.
# Models are mounted at runtime (artifacts/), never baked into the image.
FROM python:3.11-slim
WORKDIR /app
COPY services/pipeline/requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt
COPY ml/src /app/ml/src
COPY services/pipeline/src /app/services/pipeline/src
ENV PYTHONPATH=/app/ml/src:/app/services/pipeline/src \
    NER_MODEL_DIR=/app/artifacts/ner/onnx \
    ASSERTION_MODEL_DIR=/app/artifacts/assertion/onnx
ENTRYPOINT ["python", "-m", "clincode_pipeline.run_chart"]