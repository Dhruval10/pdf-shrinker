FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ghostscript libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
ENV MAX_UPLOAD_MB=100 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
