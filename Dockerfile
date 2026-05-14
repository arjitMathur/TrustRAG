FROM python:3.11-slim

WORKDIR /app

# Install system deps needed by some Python packages
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Download and cache the embedding model at build time so startup is fast.
# Cross-encoder models are small enough to download at build time too.
RUN python -c "\
import os; \
os.environ['HF_HOME'] = '/app/.hf_cache'; \
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
CrossEncoder('cross-encoder/nli-deberta-v3-xsmall'); \
print('All models cached successfully')"

# Expose port (Railway provides PORT env var)
EXPOSE 8000

# Start the web app — bind to 0.0.0.0 and use Railway's PORT
CMD uvicorn web_app:app --host 0.0.0.0 --port ${PORT:-8000}
