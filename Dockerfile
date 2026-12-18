FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY maintidoc /app/maintidoc
COPY app.py /app/app.py
COPY scripts /app/scripts
COPY Manuel_Maintenance_SAN_Projet_Integrateur.pdf /app/Manuel_Maintenance_SAN_Projet_Integrateur.pdf

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data /cache/huggingface \
    && chown -R appuser:appuser /app /cache

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "maintidoc.api:app", "--host", "0.0.0.0", "--port", "8000"]
