# Image for the scorer and the replayer.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so this layer is reused when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pipeline/ pipeline/
COPY model/model.joblib model/model.joblib

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

CMD ["python", "-m", "pipeline.run_scorer"]
