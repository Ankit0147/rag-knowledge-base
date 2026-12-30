FROM python:3.12-slim

WORKDIR /app

# Install the package with its API extras first (better layer caching).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" && useradd --create-home appuser

COPY sample_docs ./sample_docs
COPY eval ./eval

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "rag_kb.api:app", "--host", "0.0.0.0", "--port", "8000"]
