"""Measure how far each operation's kernel output is from the reference.

Run on a GPU after adding or changing an operation:

    python calibrate_tolerances.py [--n 1048576] [--dtype float32 float16 bfloat16]

For each operation and dtype it prints the largest relative error seen beyond
the absolute tolerance, in ulps of the output dtype (elements whose reference
is NaN, inf or zero are skipped), next to the ulps verify.tolerance_for allows.
Set RTOL_ULPS_FLOAT32 / RTOL_ULPS_HALF in verify.py from the measured column,
with headroom.
"""

from __future__ import annotations

import argparse

import torch

from compiler import compile_expression
from kernel_writer import save_kernel_source
from launch import DTYPES, launch_single, load_kernel, make_inputs, make_single_output
from verify import EPS, reference, tolerance_for

# One expression per operation; inputs are standard normal, scaled where an
# operation needs a wider or narrower range to be exercised.
CASES = {
    "add": "x + y",
    "mul": "x * y",
    "div": "x / y",
    "sin": "sin(4 * x)",
    "cos": "cos(4 * x)",
    "tan": "tan(x)",
    "tanh": "tanh(2 * x)",
    "sigmoid": "sigmoid(3 * x)",
    "exp": "exp(4 * x)",
    "log": "log(abs(x) + 1e-3)",
    "sqrt": "sqrt(abs(x))",
    "abs": "abs(x)",
    "asin": "asin(tanh(x))",
    "acos": "acos(tanh(x))",
    "atan": "atan(4 * x)",
    "atan2": "atan2(y, x)",
    "pow": "abs(x) ** (2.5 * y)",
    "max": "max(x, y)",
    "min": "min(x, y)",
    "where": "where(x > y, sin(x), cos(y))",
    "sum": "sum(x * y)",
}


def measure(source: str, n: int, dtype: torch.dtype) -> float:
    code, _ = compile_expression(source)
    save_kernel_source(code)
    kernel = load_kernel()
    x, y = make_inputs(n, device="cuda", dtype=dtype)
    out = make_single_output(source, n, device="cuda", dtype=dtype)
    launch_single(kernel, x, y, out)
    torch.cuda.synchronize()
    ref = reference(source, x, y).float().reshape(-1)
    got = out.float().reshape(-1)
    # A reduction's output is float32 whatever the input dtype.
    eps = EPS[out.dtype]
    tol = tolerance_for(source, dtype)
    keep = ref.isfinite() & (ref != 0)
    if not keep.any():
        return 0.0
    # Only the error beyond the absolute tolerance has to be covered by rtol.
    excess = ((got[keep] - ref[keep]).abs() - tol.atol).clamp(min=0)
    return float((excess / (ref[keep].abs() * eps)).nan_to_num(float("inf")).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1 << 20)
    parser.add_argument("--dtype", nargs="+", default=list(DTYPES), choices=list(DTYPES))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")

    print(f"{'operation':10s} {'dtype':9s} {'measured ulps':>14s} {'allowed ulps':>13s}")
    for name, source in CASES.items():
        for dtype_name in args.dtype:
            dtype = DTYPES[dtype_name]
            measured = measure(source, args.n, dtype)
            out_dtype = torch.float32 if source.startswith("sum(") else dtype
            allowed = tolerance_for(source, dtype).rtol / EPS[out_dtype]
            flag = "" if measured <= allowed else "  <-- over"
            print(f"{name:10s} {dtype_name:9s} {measured:14.1f} {allowed:13.0f}{flag}")


if __name__ == "__main__":
    main()
