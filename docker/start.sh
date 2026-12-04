#!/bin/sh
# Container entry point: refuse to start without a GPU, with a clear message,
# instead of starting a web UI whose benchmarks cannot run.
# KERNELFORGE_ALLOW_CPU=1 runs anyway on the CPU through Triton's interpreter
# (correctness only, no benchmarks), e.g. to run the test suite.
set -e

if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    if [ "${KERNELFORGE_ALLOW_CPU:-0}" = "1" ]; then
        echo "KernelForge: no GPU visible; running on the CPU with TRITON_INTERPRET=1 (no benchmarks)." >&2
        export TRITON_INTERPRET=1
    else
        cat >&2 <<'MSG'
KernelForge: no NVIDIA GPU is visible inside the container.
  - Install the NVIDIA Container Toolkit on the host (or use Docker Desktop with WSL 2 GPU support),
  - then start the container with GPU access: `docker compose up` or `docker run --gpus all ...`.
  - Check with: docker run --rm --gpus all python:3.12.16-slim nvidia-smi
Set KERNELFORGE_ALLOW_CPU=1 to run on the CPU anyway (correctness checks only, no benchmarks).
MSG
        exit 1
    fi
fi

exec "$@"
