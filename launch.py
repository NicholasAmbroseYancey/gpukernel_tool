"""GPU kernel launch helpers with configurable tensor size and block size."""

from __future__ import annotations

import importlib.util
import os

import torch

from compiler import compile_program, is_multi_output, output_reduction
from config import DEFAULT_BLOCK_SIZE, DEFAULT_N, VERIFY_N
from ir import IRReduce
from ops import REDUCTION_IDENTITY


def load_kernel():
    spec = importlib.util.spec_from_file_location(
        "kernel_module",
        "kernels/kernel.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel


def kernel_device() -> str | None:
    """Device to run Triton kernels on, or None if they can't run here.

    With TRITON_INTERPRET=1, Triton runs kernels on the CPU, which checks
    correctness (not speed) on machines without a GPU, such as CI.
    """
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return None


NO_DEVICE_MESSAGE = "CUDA is not available (set TRITON_INTERPRET=1 to run kernels on the CPU)"


# Input and output dtypes a kernel can run in. Kernels always compute in float32.
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        if dtype not in DTYPES.values():
            raise ValueError(f"unsupported dtype {dtype}")
        return dtype
    try:
        return DTYPES[dtype]
    except KeyError:
        raise ValueError(f"unsupported dtype {dtype!r}; choose one of {', '.join(DTYPES)}") from None


def make_output(n: int, reduce: str | None = None, *, device=None, dtype=None) -> torch.Tensor:
    if reduce is None:
        return torch.zeros(n, device=device, dtype=resolve_dtype(dtype))
    # Reductions accumulate across blocks with float32 atomics (the NaN marker
    # for max/min is a float32 bit pattern), whatever the input dtype.
    return torch.full((1,), REDUCTION_IDENTITY[reduce], device=device, dtype=torch.float32)


def make_single_output(source: str, n: int, *, device=None, dtype=None) -> torch.Tensor:
    return make_output(n, output_reduction(source), device=device, dtype=dtype)


def make_inputs(n: int, *, device=None, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = resolve_dtype(dtype)
    # Drawn in float32 and rounded, so every dtype sees the same distribution.
    x = torch.randn(n, device=device, dtype=torch.float32).to(dtype)
    y = torch.randn(n, device=device, dtype=torch.float32).to(dtype)
    return x, y


def make_single_tensors(
    n: int = DEFAULT_N,
    *,
    device: str | None = None,
    source: str | None = None,
    dtype=None,
):
    device = device or kernel_device()
    x, y = make_inputs(n, device=device, dtype=dtype)
    if source:
        out = make_single_output(source, n, device=device, dtype=dtype)
    else:
        out = make_output(n, device=device, dtype=dtype)
    return x, y, out


def make_multi_tensors(source: str, n: int = DEFAULT_N, *, device: str | None = None, dtype=None):
    device = device or kernel_device()
    _, program = compile_program(source)
    x, y = make_inputs(n, device=device, dtype=dtype)
    outputs = {
        assignment.name: make_output(n, _reduction_of(assignment.expr), device=device, dtype=dtype)
        for assignment in program.outputs
    }
    return x, y, outputs, program


def _reduction_of(expr) -> str | None:
    return expr.op if isinstance(expr, IRReduce) else None


def launch_single(
    kernel,
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
):
    import triton

    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    # The compiled kernel, whose metadata gives registers and warps.
    return kernel[grid](x, y, out, n, block_size)


def launch_multi(
    kernel,
    x: torch.Tensor,
    y: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    program,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
):
    import triton

    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    args = [x, y] + [outputs[assignment.name] for assignment in program.outputs]
    args.extend([n, block_size])
    return kernel[grid](*args)


def launch_expression(
    source: str,
    *,
    n: int = VERIFY_N,
    block_size: int = DEFAULT_BLOCK_SIZE,
    dtype=None,
) -> None:
    if kernel_device() is None:
        raise RuntimeError(NO_DEVICE_MESSAGE)

    kernel = load_kernel()
    if is_multi_output(source):
        x, y, outputs, program = make_multi_tensors(source, n=n, dtype=dtype)
        launch_multi(kernel, x, y, outputs, program, block_size=block_size)
        return

    x, y, out = make_single_tensors(n=n, source=source, dtype=dtype)
    launch_single(kernel, x, y, out, block_size=block_size)
