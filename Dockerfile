# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=8080

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (better layer caching)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY investment_agent ./investment_agent
COPY main.py ./
RUN uv sync --frozen --no-dev

# Run as non-root
RUN useradd --create-home --uid 1000 agent && chown -R agent /app
USER agent

EXPOSE 8080
CMD ["/app/.venv/bin/python", "main.py"]
