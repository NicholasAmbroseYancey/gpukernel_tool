gpukernel_tool — AI GPU Expression Compiler
=========================================

Overview
--------
This repository provides a small AI-driven compiler that turns simple math expressions (or small multi-output programs)
into Triton GPU kernels, verifies correctness against PyTorch, and can use an LLM backend (via Ollama) to iteratively
fix and optimize kernels and BLOCK_SIZE choices.

Architecture (high level)
-------------------------
- Parsing & Validation: [parser.py](parser.py) parses single expressions and multi-output programs into ASTs.
- IR / Lowering: [ir.py], [ir_analysis.py] and related modules convert AST → IR and provide analysis helpers.
- Compiler: [compiler.py] drives expression → IR → Triton kernel generation (single and multi-output).
- Kernel generation: [kernel_gen.py] emits Triton kernel source from IR; [kernel_writer.py] saves/validates kernels.
- Lint / Run / Verify: [kernel_lint.py], [run_kernel.py], [launch.py] run the generated kernels on CUDA + Triton and compare
  outputs with PyTorch reference using [verify.py].
- Self-correcting loop: [pipeline.py] performs compile → lint → run → (LLM fix) → retry for robust compilation.
- AI optimizer: [ai_optimizer.py], [optimizer_plan.py], [prompt_builder.py], and [ollama_client.py] implement
  benchmarking and LLM-guided optimization rounds.
- Benchmarks & reports: [benchmark.py] and [report.py] produce timing reports and speedup graphs;
  [analytics.py] adds the roofline class, bandwidth, theoretical occupancy and per-output latency.
- Sandbox: [sandbox.py] verifies kernels the LLM shaped in a child process with time and memory limits.

Architecture Diagram
--------------------

The diagram below shows the main pipeline and how modules interact (parsing, lowering, codegen, verify, and LLM feedback).

```mermaid
flowchart LR
  A[User Source] --> B[parser.py]
  B --> C[rewrite.py]
  C --> D[ir.py]
  D --> E[compiler.py]
  E --> F[kernel_gen.py]
  F --> G[kernel_writer.py]
  G --> H[launch.py]
  H --> I[verify.py]
  I --> J[report.py]
  J --> K[benchmark.py]
  I --> L[pipeline.py]
  L --> M[ollama_client.py]
  M --> L
  L --> E
  subgraph AI
    M
    L
  end
```

Key entry points
----------------
- CLI: `main.py` — interactive entry. Flags: `--benchmark`, `--optimize`, `--n`, `--no-llm`, `--dtype`,
  `--rounds`, `--candidates`.
- Web UI: `python ui_server.py` (http://127.0.0.1:8000; `--host`/`--port` to change).
- Programmatic:
  - `pipeline.run_pipeline(source, use_llm=..., dtype=..., size_sweep=...)` — compile an expression and return a
    structured result.
  - `ai_optimizer.run_ai_compiler(source, n=..., use_llm=..., dtype=..., max_rounds=8, candidates=3)` — full
    compile → benchmark → LLM-optimize flow.

Requirements
------------
- Python 3.10+
- PyTorch with CUDA (to run/verify kernels)
- Triton (Python package) for JIT kernels
- requests (for Ollama client)
- Optional: Ollama local server if you want LLM fixes/optimization (see below)

Quick start
-----------
1. Install dependencies. `constraints.txt` pins the exact versions KernelForge was tested with:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -c constraints.txt
```

Or run everything in Docker (see "Docker" below): `docker compose up --build`.

2. Ensure CUDA drivers are available and `torch.cuda.is_available()` is True.

3. (Optional) Start an Ollama-compatible local server for LLM features. The code posts to http://127.0.0.1:11434/api/chat by default.

4. Run the interactive CLI:

```powershell
python main.py
```

Example input (single expression):

```
x * y + sin(x)
```

Example input (multi-output program):

```
out0 = x * y; out1 = x + y; out2 = x * y + sin(x)
```

Flags
-----
- `--benchmark`: compile, verify at every size in `config.VERIFY_SIZES` (1 to 2^24 elements), then run an
  autotuned benchmark versus PyTorch. The report adds the roofline class (memory- or compute-bound), bandwidth as
  a share of the GPU's peak, theoretical occupancy, and, for programs, each output's latency and the bottleneck.
- `--optimize`: runs the AI optimizer flow (compile → benchmark → LLM rounds → rebenchmark). Each round asks for
  `--candidates` plans (default 3; the first deterministic, the rest sampled) and keeps the fastest verified one;
  it runs at most `--rounds` rounds (default 8) and stops early after 3 rounds without an improvement.
- `--n`: tensor size used for benchmarking (default in `config.py`). When the inputs and outputs together fit in
  the GPU's L2 cache they stay there between timed runs (the report says so), so use a larger `--n` to measure
  DRAM bandwidth.
- `--dtype {float32,float16,bfloat16}`: input and output dtype. Kernels load in this dtype, compute in float32
  and round once when they store; reductions (`sum`, `max`, `min`) always return float32.
- `--no-llm`: skip LLM calls (useful when Ollama not available).

Verification tolerances
-----------------------
A kernel's output may differ from the PyTorch reference by an absolute 1e-3 (float32) or 4 ulps at 1.0
(float16/bfloat16), plus a relative error that depends on the dtype and on the operations used
(`verify.RTOL_ULPS_FLOAT32` / `RTOL_ULPS_HALF`). The table comes from measurements; after adding or changing an
operation, run `python calibrate_tolerances.py` on a GPU and update it if the measured column is close to the
allowed one.

Sandbox
-------
Kernels the LLM shaped (optimizer candidates, and pipeline attempts after an LLM fix) are verified in a child
process, so one that hangs, crashes or allocates too much is recorded as a failed candidate. Limits:
`KERNELFORGE_RUN_TIMEOUT` (seconds, default 120), `KERNELFORGE_HOST_MEMORY_MB` (default 8192),
`KERNELFORGE_GPU_MEMORY_FRACTION` (default 0.5). `KERNELFORGE_ISOLATE=0` turns this off.

Docker
------
One command starts the web UI with Ollama and the `qwen2.5-coder:7b` model (downloaded on the first start, about
4.7 GB):

```bash
docker compose up --build
# then open http://localhost:8000 (KERNELFORGE_PORT=8080 docker compose up to use another port)
```

This needs an NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(Docker Desktop on Windows with WSL 2 supports GPUs directly). Without a GPU the container stops with a message
saying so. To run only the CLI in the image:

```bash
docker build -t kernelforge .
docker run --rm -it --gpus all kernelforge python main.py --benchmark
```

`KERNELFORGE_ALLOW_CPU=1` runs the container on the CPU through Triton's interpreter (correctness only), which is
how CI runs the test suite inside the image.

Testing
-------
Run the test suite with pytest:

```powershell
python -m pytest -q
```

Tests come in three tiers:

- **Unit (mocked):** `python -m pytest -m "not kernel and not gpu"`. No GPU, Triton, or Ollama needed; the LLM,
  benchmarks, and CUDA checks are mocked. Network calls from `ollama_client` are blocked in tests.
- **Kernel:** tests marked `kernel` (`test_kernels.py`) compile real Triton kernels, run them, and verify against
  PyTorch. They run on a CUDA GPU, or on the CPU with Triton's interpreter:

  ```bash
  TRITON_INTERPRET=1 python -m pytest -m kernel
  ```

  The interpreter checks correctness, not speed.
- **GPU:** benchmarks marked `gpu`. They need a real CUDA GPU: `python -m pytest -m gpu`.

Tiers that can't run on the current machine are skipped. Every test runs in a temp working directory, so
`kernels/kernel.py` and `reports/` in the repo are never touched.

`TRITON_INTERPRET=1` also works for the CLI (`python main.py --no-llm`), so teammates without an NVIDIA GPU can
compile and verify kernels. Benchmarking still needs a real GPU.

Continuous integration
----------------------
`.github/workflows/ci.yml` runs on every PR and every push to `main`, on GitHub's free runners (no GPU):

1. **unit**: the mocked tests on Python 3.10 and 3.12, with CPU-only torch and no Triton.
2. **kernels**: the kernel tests on the CPU via `TRITON_INTERPRET=1`.
3. **container**: builds the Docker image (CPU-only PyTorch), checks it refuses to start without a GPU, and runs
   the tests inside it.

All installs use the pinned versions in `constraints.txt`. The first two jobs also fail if tests leave the
working tree dirty. Benchmarks aren't run in CI; run
`python -m pytest -m gpu` on a machine with a GPU when you change performance-related code.

The interpreter misses some failures that only show up when Triton compiles for a real GPU, so also run the
full suite (`python -m pytest`) on a GPU machine before merging changes to kernels or code generation.

Notes & Troubleshooting
-----------------------
- CUDA (or `TRITON_INTERPRET=1` for CPU) must be available to run kernels and verification. Many modules return helpful RunResult objects when CUDA is missing.
- If using LLM features, ensure an Ollama-compatible API is reachable at the URL in `ollama_client.py`.
- Generated kernels are saved to the `kernels/` folder (`kernels/kernel.py`).


