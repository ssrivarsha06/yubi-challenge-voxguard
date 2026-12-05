# VoxGuard production image.
# Reproducibility: base image pinned by digest, uv installed from hash-locked wheels, every Python
# dependency installed from uv.lock with --frozen (the build fails instead of silently re-resolving).
# python:3.11-slim-bookworm multi-arch index digest (Docker Hub, 2026-11-24).
#
# Stage order matters: a plain `docker build .` builds the LAST stage, so `runtime` must stay last.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONIOENCODING=utf-8 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_FROZEN=1

WORKDIR /app
COPY requirements-uv.txt ./
RUN pip install --require-hashes -r requirements-uv.txt

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra llm --no-install-project
COPY src ./src
COPY policies ./policies
RUN uv sync --frozen --no-dev --extra llm
ENV PATH="/app/.venv/bin:${PATH}"

# ---- test image (`make docker-test`): same pinned environment + dev tools ----------------------
FROM base AS test
RUN uv sync --frozen --extra llm
COPY tests ./tests
# Runs as root: Hypothesis writes its example database into the working directory.
ENTRYPOINT ["python", "-m", "pytest"]
CMD ["-q", "-m", "not bench"]

# ---- runtime image (default target, `make run`) ------------------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 voxguard \
 && mkdir -p /app/out && chown voxguard:voxguard /app/out
USER voxguard
EXPOSE 8080
ENTRYPOINT ["voxguard"]
# End-to-end run on freshly generated, seeded sample data (well under 3 minutes).
CMD ["demo", "--out", "/app/out"]
