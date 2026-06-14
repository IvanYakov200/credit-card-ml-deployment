# Дополнительная копия Dockerfile для структуры из задания.
# Основной Dockerfile лежит в корне проекта, потому что так проще запускать `docker build .`.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app.api:app"]
