# syntax=docker/dockerfile:1

FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable


FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --uid 10001 --user-group --create-home app

ARG MODEL_VERSION=model-v1.0.0

RUN install -d -m 0755 "/app/models/releases/${MODEL_VERSION}"

ADD --chmod=0444 --checksum=sha256:d5ddf85b3fdde6dc94377898707e7bb519b1084cd0328d3c3180974e0459c3c4 \
    https://github.com/BasilTheGrumble/toxicity-classifier/releases/download/${MODEL_VERSION}/toxicity_lr.joblib \
    /app/models/releases/${MODEL_VERSION}/toxicity_lr.joblib

COPY --from=builder /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations/ ./migrations/

USER 10001

RUN test -r "/app/models/releases/${MODEL_VERSION}/toxicity_lr.joblib"

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn toxicity_classifier.main:app --host 0.0.0.0 --port 8000"]
