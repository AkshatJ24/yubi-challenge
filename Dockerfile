# syntax=docker/dockerfile:1.7
# Pin the base image digest once resolved via:
#   docker buildx imagetools inspect python:3.12-slim-bookworm
# Then set BASE_DIGEST=@sha256:<64-hex-digest> (or pass --build-arg BASE_DIGEST=@sha256:...).
ARG BASE_DIGEST=
FROM python:3.12-slim-bookworm${BASE_DIGEST}

# Set REQUIRE_HASHES=true when requirements.lock includes --hash=sha256:... entries.
ARG REQUIRE_HASHES=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Create a deterministic non-root user before copying application files.
RUN groupadd --gid 10001 bondgroup \
    && useradd --uid 10001 --gid bondgroup --create-home --shell /usr/sbin/nologin bonduser

# Layer 1 (cached): install pinned wheel-only dependencies with zero compilation.
COPY requirements.lock /app/requirements.lock
RUN if [ "$REQUIRE_HASHES" = "true" ]; then \
        pip install --no-deps --only-binary=:all: --require-hashes -r /app/requirements.lock; \
    else \
        pip install --no-deps --only-binary=:all: -r /app/requirements.lock; \
    fi

# Layer 2 (offline): copy project metadata, source, and tests, then install without network.
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY tests /app/tests

RUN pip install --no-deps --no-build-isolation --no-index . \
    && chown -R bonduser:bondgroup /app

USER bonduser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]

CMD ["python", "-m", "bondengine", "demo"]