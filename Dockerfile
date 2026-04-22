FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY run.py config.yaml data.csv ./
RUN mkdir -p /app/output

CMD ["python", "run.py", "--input", "data.csv", "--config", "config.yaml", "--output", "output/metrics.json", "--log-file", "output/run.log"]
