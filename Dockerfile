FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY app/ ./app/
COPY ui/ ./ui/
COPY .streamlit/ ./.streamlit/
COPY config/ ./config/
COPY data/ ./data/
COPY pyproject.toml .

RUN addgroup --system finbot \
    && adduser --system --ingroup finbot --home /app finbot \
    && mkdir -p /app/logs /app/qdrant_db /app/.cache/huggingface \
    && chown -R finbot:finbot /app

USER finbot

EXPOSE 8000 8501
