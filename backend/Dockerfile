FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/usr/share/nltk_data

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m nltk.downloader -d /usr/share/nltk_data stopwords

# Only what the API needs at runtime; training data and scripts stay out.
COPY app ./app
COPY ml_models ./ml_models
COPY alembic.ini .
COPY migrations ./migrations

# Run as an unprivileged user: the API only reads these files and listens on 8000.
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
