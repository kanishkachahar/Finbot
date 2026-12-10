FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    DEMO_MODE=false \
    LLM_PROVIDER=groq \
    GROQ_MODEL=llama-3.1-8b-instant \
    RETRIEVAL_MODE=hybrid \
    API_BASE_URL=http://127.0.0.1:8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY ui/ ./ui/
COPY config/ ./config/
COPY data/ ./data/
COPY pyproject.toml .
COPY deploy/huggingface/start.sh ./start.sh

RUN chmod +x ./start.sh && mkdir -p /app/logs /app/qdrant_db

EXPOSE 7860
CMD ["./start.sh"]
