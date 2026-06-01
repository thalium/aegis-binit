FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY generator/ generator/
COPY db/ db/
RUN pip install --no-cache-dir ".[web]" \
    && useradd --create-home --shell /usr/sbin/nologin appuser

COPY web/web.py ./
COPY web/templates/ templates/

USER appuser

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "web:app"]
