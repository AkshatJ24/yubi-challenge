# syntax=docker/dockerfile:1.7
# Base tag: python:3.12-slim-bookworm
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# Set REQUIRE_HASHES=true when requirements.lock includes --hash=sha256:... entries.
ARG REQUIRE_HASHES=false
ARG WITH_DEV=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Create a deterministic non-root user before copying application files.
RUN groupadd --gid 10001 bondgroup \
    && useradd --uid 10001 --gid bondgroup --create-home --shell /usr/sbin/nologin bonduser

# Layer 1 (cached): install pinned wheel-only dependencies with zero compilation.
COPY requirements.lock requirements-dev.lock /app/
RUN if [ "$REQUIRE_HASHES" = "true" ]; then \
        pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes -r /app/requirements.lock; \
    else \
        pip install --no-cache-dir --no-deps --only-binary=:all: -r /app/requirements.lock; \
    fi \
    && pip check \
    && if [ "$WITH_DEV" = "1" ]; then \
        pip install --no-cache-dir --no-deps --only-binary=:all: -r /app/requirements-dev.lock \
        && pip check; \
    fi

# Layer 2 (offline): copy project metadata, root files, source, and tests.
COPY --chown=bonduser:bondgroup README.md SUBMISSION.md Dockerfile Makefile pyproject.toml requirements.lock requirements-dev.lock /app/
COPY --chown=bonduser:bondgroup src/ /app/src/
COPY --chown=bonduser:bondgroup tests/ /app/tests/

RUN chown bonduser:bondgroup /app

USER bonduser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]

CMD ["python", "-m", "bondengine", "demo"]
