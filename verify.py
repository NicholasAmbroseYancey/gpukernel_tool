"""Checking kernel outputs against the PyTorch reference.

The reference computes in float32 from the same (possibly float16 or bfloat16)
inputs the kernel read, and rounds once to the output dtype, as the kernel does.
How close the two must be depends on the output dtype and on the operations in
the expression; see `tolerance_for` and calibrate_tolerances.py.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import torch

from compiler import compile_program, is_multi_output
from evaluator import evaluate_ast, evaluate_multi
from feedback import DiffStats
from ir import IRMultiProgram, IRReduce
from ops import normalize_func
from parser import parse_expression, parse_program


@dataclass(frozen=True)
class Tolerance:
    atol: float
    rtol: float


# Machine epsilon of each output dtype (the gap between 1.0 and the next value).
EPS = {
    torch.float32: 2.0**-23,
    torch.float16: 2.0**-10,
    torch.bfloat16: 2.0**-7,
}

# Every kernel is allowed this absolute error in float32, as before dtypes
# were added, plus a relative error of RTOL_ULPS units of the output dtype.
FLOAT32_ATOL = 1e-3

# Relative error allowed for each operation, in ulps of the output dtype,
# beyond FLOAT32_ATOL (or 4 ulps at 1.0 for the half types). Set from
# calibrate_tolerances.py on an RTX 4070 with 2**20 random inputs: in float32
# the largest error seen was 2.5 ulps (tan, atan2) and in float16/bfloat16
# 1 ulp (pow, atan2), since there the final rounding dominates. The table
# keeps about 4x headroom for other GPUs and for the Triton interpreter, which
# uses NumPy's math instead of CUDA's. A reduction's output is float32 and its
# error grows with n, from the order in which blocks are added.
RTOL_ULPS_FLOAT32 = {
    "default": 4,
    "tan": 16,
    "tanh": 16,
    "sigmoid": 16,
    "asin": 16,
    "acos": 16,
    "atan": 16,
    "atan2": 16,
    "pow": 16,
    "exp": 16,
    "sum": 1024,
}
RTOL_ULPS_HALF = {
    "default": 2,
    "atan2": 4,
    "pow": 4,
}


def operations_in(source: str) -> set[str]:
    """Names of the functions, reductions and `**` used anywhere in source."""
    names: set[str] = set()
    if is_multi_output(source):
        trees = [parse_expression(expr) for _, expr in parse_program(source)]
    else:
        trees = [parse_expression(source)]
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                names.add(normalize_func(node.func.id))
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                names.add("pow")
    return names


def tolerance_for(source: str, dtype: torch.dtype = torch.float32) -> Tolerance:
    """How far a kernel's output may be from the reference for this source:
    the loosest entry among the operations it uses, for its dtype."""
    ops = operations_in(source)
    if dtype == torch.float32 or "sum" in ops:
        # Reductions store float32 even for half inputs.
        table, eps, atol = RTOL_ULPS_FLOAT32, EPS[torch.float32], FLOAT32_ATOL
    else:
        table, eps, atol = RTOL_ULPS_HALF, EPS[dtype], 4 * EPS[dtype]
    if "sum" in ops and dtype != torch.float32:
        # A program with a sum and elementwise half outputs needs both.
        half = RTOL_ULPS_HALF
        ulps_half = max([half.get(op, half["default"]) for op in ops] + [half["default"]])
        rtol = max(table["sum"] * eps, ulps_half * EPS[dtype])
        return Tolerance(atol=max(atol, 4 * EPS[dtype]), rtol=rtol)
    ulps = max([table.get(op, table["default"]) for op in ops] + [table["default"]])
    return Tolerance(atol=atol, rtol=ulps * eps)


def reference(expression, x, y):
    tree = parse_expression(expression)
    compute_dtype = torch.float32
    ref = evaluate_ast(tree, {"x": x.to(compute_dtype), "y": y.to(compute_dtype)})
    if _is_reduction_tree(tree):
        return ref  # reduction outputs are float32 whatever the input dtype
    return ref.to(x.dtype)


def reference_program(source: str, x, y) -> dict[str, torch.Tensor]:
    _, program = compile_program(source)
    refs = evaluate_multi(program, {"x": x.to(torch.float32), "y": y.to(torch.float32)})
    reductions = {item.name for item in program.outputs if isinstance(item.expr, IRReduce)}
    return {name: ref if name in reductions else ref.to(x.dtype) for name, ref in refs.items()}


def _is_reduction_tree(tree: ast.Expression) -> bool:
    from ir import ast_to_ir

    return isinstance(ast_to_ir(tree).output, IRReduce)


def _tolerance(source: str, dtype: torch.dtype, atol: float | None) -> Tolerance:
    tol = tolerance_for(source, dtype)
    if atol is not None:
        # An explicit atol keeps the old behaviour for callers that pass one.
        return Tolerance(atol=atol, rtol=tol.rtol)
    return tol


def _close(out, ref, tol: Tolerance) -> bool:
    # NaN where the reference is NaN is correct: log(x), sqrt(x), asin(x),
    # x ** 2.5 ... are NaN for part of the random inputs.
    return torch.allclose(out.float(), ref.float(), atol=tol.atol, rtol=tol.rtol, equal_nan=True)


def check(x, y, out, expression, *, atol: float | None = None):
    ref = reference(expression, x, y)
    return _close(out, ref, _tolerance(expression, x.dtype, atol))


def check_multi(x, y, outputs: dict[str, torch.Tensor], source: str, *, atol: float | None = None) -> bool:
    refs = reference_program(source, x, y)
    tol = _tolerance(source, x.dtype, atol)
    for name, ref in refs.items():
        if name not in outputs:
            return False
        if not _close(outputs[name], ref, tol):
            return False
    return True


def same_outputs(source_a: str, source_b: str, *, n: int = 1024, atol=1e-3) -> bool:
    """Whether two sources compute the same outputs, checked in PyTorch.
    Catches LLM rewrites that change the math.

    Checks random inputs, then the same inputs with some NaNs mixed in, so a
    rewrite that handles NaN differently (relu(x) vs where(x > 0, x, 0)) is
    rejected. The NaN-free check is still needed: one NaN makes a whole sum()
    NaN, which would hide any other difference.

    A single expression and a one-output program that assigns it (`x * y` and
    `out0 = x * y`) compute the same thing, so they compare equal: the LLM
    often answers a single-output prompt in the program form."""
    x = torch.randn(n)
    y = torch.randn(n)
    return _same_on(source_a, source_b, x, y, atol=atol) and _same_on(
        source_a, source_b, *_with_nans(x, y), atol=atol
    )


def _with_nans(x, y):
    """Copies of x and y with NaN in x only, in y only, and in both."""
    x, y = x.clone(), y.clone()
    nan = float("nan")
    x[0::8] = nan
    y[1::8] = nan
    x[2::8] = nan
    y[2::8] = nan
    return x, y


def _same_on(source_a: str, source_b: str, x, y, *, atol) -> bool:
    outs_a = _outputs_in_order(source_a, x, y)
    outs_b = _outputs_in_order(source_b, x, y)
    if len(outs_a) != len(outs_b):
        return False
    if len(outs_a) > 1 and [name for name, _ in outs_a] != [name for name, _ in outs_b]:
        return False
    tol = Tolerance(atol=atol, rtol=1e-5)
    return all(a.shape == b.shape and _close(a, b, tol) for (_, a), (_, b) in zip(outs_a, outs_b))


def _outputs_in_order(source: str, x, y) -> list[tuple[str, torch.Tensor]]:
    if is_multi_output(source):
        return list(reference_program(source, x, y).items())
    return [("out", reference(source, x, y))]


def compute_diff(x, y, out, expression, *, atol: float | None = None, sample_count=5) -> DiffStats | None:
    ref = reference(expression, x, y)
    return _tensor_diff(out, ref, _tolerance(expression, x.dtype, atol), sample_count=sample_count)


def compute_multi_diff(
    x,
    y,
    outputs: dict[str, torch.Tensor],
    source: str,
    *,
    atol: float | None = None,
    sample_count=5,
) -> DiffStats | None:
    refs = reference_program(source, x, y)
    tol = _tolerance(source, x.dtype, atol)
    worst: DiffStats | None = None
    for name, ref in refs.items():
        diff = _tensor_diff(outputs[name], ref, tol, sample_count=sample_count)
        if diff is None:
            continue
        if worst is None or diff.max_abs_diff > worst.max_abs_diff:
            worst = DiffStats(
                max_abs_diff=diff.max_abs_diff,
                mean_abs_diff=diff.mean_abs_diff,
                mismatch_count=diff.mismatch_count,
                total_elements=diff.total_elements,
                worst_indices=diff.worst_indices,
                expected_samples=diff.expected_samples,
                actual_samples=diff.actual_samples,
            )
    return worst


def _tensor_diff(out, ref, tol: Tolerance, *, sample_count=5) -> DiffStats | None:
    if _close(out, ref, tol):
        return None

    out = out.float()
    ref = ref.float()
    mismatch_mask = ~torch.isclose(out, ref, atol=tol.atol, rtol=tol.rtol, equal_nan=True)
    # NaN on both sides is a match; NaN on one side is an infinite difference.
    diff = (out - ref).abs()
    diff = torch.where(diff.isnan(), torch.where(mismatch_mask, float("inf"), 0.0), diff)
    mismatch_count = int(mismatch_mask.sum().item())
    total = out.numel()

    worst_indices: list[int] = []
    expected_samples: list[float] = []
    actual_samples: list[float] = []

    if mismatch_count:
        flat_diff = diff.flatten()
        flat_ref = ref.flatten()
        flat_out = out.flatten()
        k = min(sample_count, mismatch_count)
        _, worst = torch.topk(flat_diff, k)
        for idx in worst.tolist():
            worst_indices.append(int(idx))
            expected_samples.append(float(flat_ref[idx].item()))
            actual_samples.append(float(flat_out[idx].item()))

    return DiffStats(
        max_abs_diff=float(diff.max().item()),
        mean_abs_diff=float(diff.mean().item()),
        mismatch_count=mismatch_count,
        total_elements=total,
        worst_indices=worst_indices,
        expected_samples=expected_samples,
        actual_samples=actual_samples,
    )
