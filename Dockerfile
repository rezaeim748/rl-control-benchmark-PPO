FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY rl_bench/ rl_bench/
COPY tests/ tests/
COPY pyproject.toml .

CMD ["python", "-m", "rl_bench.benchmark"]
