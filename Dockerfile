FROM python:3.14.3-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-integration.txt
COPY . .
ENV PYTHONPATH=/app OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CMD ["python", "-m", "uvicorn", "src.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
