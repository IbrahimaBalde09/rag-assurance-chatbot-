# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    PORT=8000

WORKDIR /app

# Toutes les dépendances ont des wheels précompilées (faiss-cpu, onnxruntime) :
# pas de compilateur nécessaire, et pas de PyTorch (embeddings via ONNX).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Construit l'index vectoriel (et télécharge le modèle d'embeddings) au build :
# le conteneur démarre prêt, sans téléchargement au premier appel.
RUN python -m ingestion.build_index

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/api/health')" || exit 1

# --proxy-headers : l'IP réelle du visiteur (X-Forwarded-For) est utilisée pour le rate limiting.
# PORT est injecté par l'hébergeur (Render, Railway...) ; 8000 par défaut.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
