# ─────────────────────────────────────────────────────────────────────────────
# Autonomous ITSM Incident Commander — Dockerfile
#
# Multi-stage build:
#   builder  — installs dependencies (layer cached separately from code)
#   runtime  — minimal image without build tools
#
# Build: docker build -t itsm-incident-commander:latest .
# Run:   docker run --env-file .env itsm-incident-commander:latest
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Install system dependencies needed for building Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libffi-dev \
    libpq-dev \
    curl \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy requirements first to leverage Docker layer caching
# Dependencies only rebuild when requirements.txt changes
COPY requirements.txt .

# Install Python dependencies into a virtual environment for clean isolation
RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip setuptools wheel && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Install only runtime system dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security best practices
RUN useradd --create-home --shell /bin/bash itsm
USER itsm
WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder --chown=itsm:itsm /opt/venv /opt/venv

# Activate virtual environment by prepending to PATH
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/app:$PYTHONPATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Copy application code
COPY --chown=itsm:itsm src/ /app/src/
COPY --chown=itsm:itsm data/ /app/data/

# Create required directories
RUN mkdir -p /app/logs /app/chroma_db /app/models /app/evaluation

# Health check — verifies Python environment is functional
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "from src.rag.datapipe import SemanticChunker; print('healthy')"

# Default: run model comparison (overridden in docker-compose.yml per service)
CMD ["python", "-m", "src.main", "compare-models"]

# ── Metadata ─────────────────────────────────────────────────────────────────
LABEL org.opencontainers.image.title="ITSM Incident Commander"
LABEL org.opencontainers.image.description="Autonomous AI agent for ITSM incident triage"
LABEL org.opencontainers.image.version="1.0.0"
