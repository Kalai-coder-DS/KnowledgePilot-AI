# KnowledgePilot AI: CPU-only image. Build:  docker build -t knowledgepilot-ai .
# Run:  docker compose up   (or see docs/deployment.md)
# Any official Python 3.12 slim image works (e.g. a mirror if Docker Hub rate-limits you).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    KP_DATA_DIR=/app/data

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model at build time, so the container starts without internet
# access to Hugging Face and the first question is not slow.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}', device='cpu')" \
    && chmod -R a+rX /opt/hf-cache

COPY . .

# Run as an unprivileged user; documents, vectors and the database live in /app/data.
RUN useradd --create-home --uid 10001 kp && mkdir -p /app/data && chown -R kp /app/data
USER kp
VOLUME ["/app/data"]

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# No API key is baked in: pass GEMINI_API_KEY at run time (env file or secret).
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
