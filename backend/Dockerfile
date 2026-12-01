# Backend image: FastAPI + the RAG pipeline (CPU-only).
#   docker build -t docqa-backend backend
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

# CPU-only PyTorch first — otherwise pip pulls the multi-GB CUDA build.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image: containers start without internet
# access and without a 90 MB download on first use.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
# tiktoken (token budgets for the LLM prompt) also downloads its encoding files on
# first use; bake them in too, into a cache directory that survives in the image.
ENV TIKTOKEN_CACHE_DIR=/models/tiktoken
RUN python -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('o200k_base', 'cl100k_base')]"
# From here on, use only the baked-in copies. Without this, the Hugging Face library
# checks the Hub on every model load and, without network access, retries for
# minutes before falling back to the cache (observed while testing this image).
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY app ./app
COPY scripts ./scripts
COPY evaluation ./evaluation

# Run as an unprivileged user; data folders are mounted as volumes (see docker-compose.yml).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/storage /app/chroma_db \
    && chown -R app:app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
