FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY salvador_ai.py .
COPY salvador_identity.json .
COPY salvador_identity_memory.json .

CMD ["python3", "-u", "salvador_ai.py"]
