"""Run untrusted kernels in a child process with time and memory limits.

A kernel the LLM shaped can hang, use far too much memory, or crash the
process with an illegal memory access (which also leaves the CUDA context
unusable). Verifying such a kernel in a child process keeps the tool running:
a time-out, crash or out-of-memory error is reported as a failed candidate.

Limits (environment variables):
- KERNELFORGE_RUN_TIMEOUT: seconds before the child is killed (default 120;
  the first run compiles the kernel, which takes a few seconds).
- KERNELFORGE_HOST_MEMORY_MB: host memory cap for the child (default 8192).
  Set with RLIMIT_DATA, which CUDA tolerates (RLIMIT_AS breaks CUDA's
  start-up). Not available on Windows, where only the other limits apply.
- KERNELFORGE_GPU_MEMORY_FRACTION: share of GPU memory PyTorch may allocate
  in the child (default 0.5).
- KERNELFORGE_ISOLATE=0 turns isolation off (kernels run in-process).
"""

from __future__ import annotations

import multiprocessing
import os
import traceback
from dataclasses import dataclass
from typing import Any, Callable


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


RUN_TIMEOUT_S = _env_float("KERNELFORGE_RUN_TIMEOUT", 120)
HOST_MEMORY_MB = _env_float("KERNELFORGE_HOST_MEMORY_MB", 8192)
GPU_MEMORY_FRACTION = _env_float("KERNELFORGE_GPU_MEMORY_FRACTION", 0.5)


def isolation_enabled() -> bool:
    return os.getenv("KERNELFORGE_ISOLATE", "1") != "0"


@dataclass
class SandboxResult:
    ok: bool
    value: Any = None
    # "timeout", "crash" (killed by a signal or died), "error" (raised), or None.
    failure: str | None = None
    message: str = ""


def _apply_limits(host_memory_mb: float, gpu_fraction: float) -> None:
    # CUDA first: starting it under a tight RLIMIT_DATA can stall, and the
    # cap is meant for what the kernel run allocates afterwards.
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    except Exception:
        pass
    try:
        import resource

        cap = int(host_memory_mb * 1024 * 1024)
        resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    except (ImportError, ValueError, OSError):
        pass  # Windows, or a hard limit already lower than ours


def _child(conn, func, args, kwargs, host_memory_mb, gpu_fraction) -> None:
    try:
        _apply_limits(host_memory_mb, gpu_fraction)
        conn.send(("ok", func(*args, **kwargs)))
    except MemoryError:
        conn.send(("error", "out of host memory (KERNELFORGE_HOST_MEMORY_MB)"))
    except BaseException as error:  # report everything; the parent decides
        message = f"{type(error).__name__}: {error}"
        if "out of memory" in str(error).lower():
            message += " (KERNELFORGE_GPU_MEMORY_FRACTION)"
        conn.send(("error", message + "\n" + traceback.format_exc(limit=3)))
    finally:
        conn.close()


def run_isolated(
    func: Callable[..., Any],
    *args: Any,
    timeout: float | None = None,
    host_memory_mb: float | None = None,
    gpu_fraction: float | None = None,
    **kwargs: Any,
) -> SandboxResult:
    """Call func(*args, **kwargs) in a fresh process. func must be a
    module-level function, and its arguments and result picklable."""
    timeout = RUN_TIMEOUT_S if timeout is None else timeout
    context = multiprocessing.get_context("spawn")  # CUDA cannot be forked
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_child,
        args=(
            child,
            func,
            args,
            kwargs,
            HOST_MEMORY_MB if host_memory_mb is None else host_memory_mb,
            GPU_MEMORY_FRACTION if gpu_fraction is None else gpu_fraction,
        ),
        daemon=True,
    )
    process.start()
    child.close()
    try:
        if not parent.poll(timeout):
            process.kill()
            process.join()
            return SandboxResult(False, failure="timeout", message=f"no result after {timeout:g} s")
        try:
            status, payload = parent.recv()
        except EOFError:
            process.join()
            return SandboxResult(False, failure="crash", message=f"child exited with code {process.exitcode}")
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
        if status == "ok":
            return SandboxResult(True, value=payload)
        return SandboxResult(False, failure="error", message=payload)
    finally:
        parent.close()
