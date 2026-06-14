FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY src/ src/
COPY models/ models/
COPY logs/ logs/
COPY sample_request.json sample_request.json

RUN mkdir -p logs

EXPOSE 5001

ENV PORT=5001
ENV PYTHONPATH=/app

CMD ["python", "-m", "app.api"]