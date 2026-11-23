FROM apache/airflow:3.4.0

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
USER airflow
COPY airflow/requirements-orchestration.txt /requirements-orchestration.txt
RUN pip install --no-cache-dir -r /requirements-orchestration.txt
