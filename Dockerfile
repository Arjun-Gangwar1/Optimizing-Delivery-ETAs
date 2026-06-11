# Production container for the ETA prediction API.
# Lean image (no torch/jupyter) — serves the trained graph model over HTTP.
#
#   docker build -t delhivery-eta-api .
#   docker run -p 8000:8000 delhivery-eta-api
#   -> http://localhost:8000/docs
#
# Requires the model artifacts in data/processed/ (run `make all` first, or
# mount them: docker run -v $PWD/data/processed:/app/data/processed ...).
FROM python:3.12-slim

# libgomp1 is required by LightGBM at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Application code, config and the trained artifacts the API loads at startup.
COPY src/ ./src/
COPY api/ ./api/
COPY config/ ./config/
COPY data/processed/ ./data/processed/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "api.serve:app", "--host", "0.0.0.0", "--port", "8000"]
