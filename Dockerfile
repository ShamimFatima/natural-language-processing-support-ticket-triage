FROM python:3.10-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MODEL_DIR=/app/models \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

COPY requirements-api.txt .

RUN pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu --no-deps \
 && pip install filelock typing-extensions sympy networkx jinja2 fsspec \
 && pip install -r requirements-api.txt \
 && python -m nltk.downloader -d /usr/local/share/nltk_data stopwords wordnet omw-1.4 punkt punkt_tab

COPY app.py .
COPY nlp_utils.py .
COPY models/ models/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
