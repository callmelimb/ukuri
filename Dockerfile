FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Lite engine by default so the container stays small.
# To use the neural engine: install requirements-neural.txt and unset UKURI_LITE.
ENV UKURI_LITE=1 UKURI_DB=/data/ukuri.db
RUN mkdir -p /data
EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "2", "--timeout", "180", "app:app"]