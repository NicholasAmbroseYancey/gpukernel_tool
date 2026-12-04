# KernelForge web UI and CLI in one image.
#
#   docker compose up --build        # web UI + Ollama, then open http://localhost:8000
#   docker build -t kernelforge .    # this image alone
#
# The GPU comes from the host through the NVIDIA Container Toolkit
# (`--gpus all`); the CUDA libraries ship inside the PyTorch wheel, so the base
# image needs no CUDA. Versions are pinned here and in constraints.txt.
FROM python:3.12.16-slim

# Triton compiles a small C launcher the first time each kernel runs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch for CUDA 12.8 first, from PyTorch's index; the rest from PyPI.
# Build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu for
# a smaller CPU-only image.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
COPY requirements.txt constraints.txt ./
# PyTorch with CUDA is about 3 GB of wheels. A dropped connection fails pip,
# so it retries up to 3 times; the cache mount keeps the wheels already
# downloaded (it is not part of the image).
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN --mount=type=cache,target=/root/.cache/pip \
    for attempt in 1 2 3; do \
        pip install torch==2.11.0 --index-url "${TORCH_INDEX}" \
        && pip install -r requirements.txt -c constraints.txt \
        && break; \
        [ "$attempt" = 3 ] && exit 1; \
        echo "pip failed (attempt $attempt), retrying"; \
    done

COPY . .
# chmod: the executable bit is lost when the repo is checked out on Windows.
RUN useradd --create-home kernelforge \
    && chmod +x docker/start.sh \
    && mkdir -p kernels reports \
    && chown -R kernelforge /app
USER kernelforge

ENV KERNELFORGE_HOST=0.0.0.0 \
    KERNELFORGE_PORT=8000 \
    OLLAMA_URL=http://ollama:11434/api/chat \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1
EXPOSE 8000

ENTRYPOINT ["/app/docker/start.sh"]
CMD ["python", "ui_server.py"]
