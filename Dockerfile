FROM python:3.12-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY src/ src/
COPY serving/ serving/

# Load the bundled champion artifact. Do not call a host MLflow server.
ENV MODEL_DIR=/code/serving/champion

# Run the API as a non-root user.
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /code

USER appuser

EXPOSE 8000

# python:3.12-slim may not include curl/wget, so check / with Python.
# Render sets PORT; local docker run defaults to 8000.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/' % os.environ.get('PORT', '8000'))"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
