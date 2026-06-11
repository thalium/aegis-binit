FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY generator/ generator/
COPY db/ db/
RUN pip install --no-cache-dir ".[web]" \
    && useradd --create-home --shell /usr/sbin/nologin appuser

# Copy the python files
COPY public/*.py ./

# Copy the export
COPY export/latest ./export/latest

# Copy the templates
COPY web/templates/ templates/

USER appuser

CMD ["gunicorn", \
    "--bind", "0.0.0.0:5000", \
    "--workers", "2", \
    "--timeout", "30", \
    "--access-logfile", "-", \
    "--error-logfile", "-", \
    "web:app"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/').read()" || exit 1