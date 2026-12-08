#!/usr/bin/env bash
set -euo pipefail

if [ -z "${JWT_SECRET:-}" ]; then
  export JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
fi

python -m app.ingest
uvicorn app.main:app --host 127.0.0.1 --port 8000 &
exec streamlit run ui/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true
