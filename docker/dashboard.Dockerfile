# Day 24: Day 22's Streamlit dashboard, containerized. Reads result/report
# files under results/reports/ (mounted volumes, see docker-compose.yml) and
# optionally talks to the experiment-api container over its service DNS
# name -- never imports benchmarking modules directly (dashboard/app.py's
# existing import boundary, unchanged by containerizing it).
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir -e ".[dashboard]"

RUN mkdir -p /app/results /app/reports

EXPOSE 8501

ENTRYPOINT ["python", "-m", "streamlit", "run", "src/inference_optimizer/dashboard/app.py"]
CMD ["--server.address=0.0.0.0", "--server.port=8501"]
