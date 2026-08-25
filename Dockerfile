FROM python:3.12-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY src/ src/

# Champion model and top_countries come from the host MLflow registry, not
# from gitignored models/*.pkl. Do not bake mlflow.db or mlruns into the image.
ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000

# Run the API as a non-root user.
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /code

USER appuser

EXPOSE 8000

# python:3.12-slim may not include curl/wget, so check / with Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
