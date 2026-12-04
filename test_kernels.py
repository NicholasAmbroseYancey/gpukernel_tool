"""End-to-end kernel tests: compile → launch Triton → verify vs PyTorch.

Runs on a CUDA GPU, or on the CPU with TRITON_INTERPRET=1 (as in CI).
Benchmark tests are marked ``gpu`` and need a real GPU.
"""

import pytest

import os

import torch

from benchmark import run_benchmark, verify_correctness
from kernel_gen import generate_kernel_from_expr
from kernel_writer import save_kernel_source
from launch import kernel_device, launch_single, load_kernel, make_single_output, make_single_tensors
from pipeline import build_kernel, compile_from_source, run_pipeline
from run_kernel import run

pytestmark = pytest.mark.kernel

# Inputs are randn, so log/sqrt get abs(...) to stay in-domain.
SINGLE_EXPRESSIONS = [
    "x + y",
    "x - y",
    "x * y",
    "x / (abs(y) + 1)",
    "-x + 2 * y",
    "x * y + sin(x)",
    "cos(x) * exp(y)",
    "tan(x)",
    "tg(x / 2)",
    "log(abs(x) + 1)",
    "ln(abs(y) + 1)",
    "sqrt(abs(x))",
    "tanh(x) + sigmoid(y)",
    "tanh(50 * x)",
    "relu(x - y)",
    "(x + y) * (x - y)",
    "log(exp(x))",
    "max(x, y)",
    "min(x, 1) + max(sin(x), y)",
    "x ** 2",
    "x ^ 3 - y",
    "(abs(x) + 1) ** -2",
    "abs(x) ** 0.5",
    "(abs(x) + 1) ** -0.5",
    "pow(abs(x) + 1, 1.5)",
    "(abs(x) + 0.5) ** y",
    "x ** (y * 0 + 3)",
    "atan(x * 5)",
    "atan2(y, x)",
    "atan2(1, x) + atan2(y, -2)",
    "asin(x / (abs(x) + 1))",
    "acos(sin(x)) - arcsin(cos(y))",
    "arctan2(sin(x), cos(y)) * arctan(y)",
    "asin(0.5) + x",
    # NaN for part of the random inputs, in both the kernel and PyTorch.
    "sqrt(x)",
    "log(x) + asin(y)",
    "x ** 2.5",
    # Integer constants used to compile to int32 and break float-only ops.
    "2 ** x",
    "x ** 20",
    "2 ** 0.5 + x",
    "x * 1e20",
    "exp(log(x))",
    "sum(x * y)",
    "max(x - y)",
    "min(sin(x) + y)",
    "sum(x ** 2)",
    # torch propagates NaN through relu/max/min, so the kernel must too.
    "relu(log(x))",
    "max(log(x), y)",
    "min(sqrt(x), y)",
    "max(log(x))",
    "min(sqrt(x))",
    "out = x * y",
    # Triton tensors have no unary +.
    "+x",
    "x * +y",
    # Constant-only math that Triton would evaluate in Python and divide by zero.
    "atan2(1, 0) + x",
    "atan2(0, 0) * x",
    "x + 0 ** -1",
    # Out-of-range constants are inf in float32, as in the reference.
    "x * 1e39",
    # Comparisons store their mask as 1.0 / 0.0.
    "x > y",
    "x >= y",
    "x < y",
    "x <= 0",
    "x != y",
    "x * 2 > y + 1",
    "where(x > y, x, y)",
    "where(x > 0, x, 0)",
    "where(x <= y, sin(x), cos(y))",
    "where(x <= 0, -x, x)",
    "where(x > 0, where(y > 0, 1, 2), 3) * x",
    # log(x) is NaN where x <= 0, but where() never selects it there.
    "where(x > 0, log(x), 0)",
    # NaN compares false, so NaN conditions pick the second branch.
    "where(log(x) > 0, x, y)",
    "sum(where(x > 0, x, 0))",
]

MULTI_PROGRAMS = [
    "out0 = x * y; out1 = x + y",
    "out0 = x * y\nout1 = x + y\nout2 = x * y + sin(x)",
    "x * y; relu(x); exp(y) - 1",
    "out0 = x ** 2; out1 = (abs(x) + 1) ** y",
    "out0 = x * y; out1 = sum(x * y); out2 = max(x * y)",
    "out0 = log(x); out1 = max(log(x)); out2 = min(sqrt(y))",
    "out0 = where(x > y, x, y); out1 = x + y",
    # The shared x > y becomes a mask temp, stored as 1.0 / 0.0 by out0.
    "out0 = x > y; out1 = where(x > y, x, y)",
    "out0 = where(x * y > 0, x * y, 0); out1 = x * y + 1",
    # Fusion's x * y temp is dead once sin(x * y) is a temp, and is removed.
    "out0 = sin(x * y); out1 = cos(sin(x * y))",
]


@pytest.mark.parametrize("expression", SINGLE_EXPRESSIONS)
def test_single_output_kernel_matches_pytorch(expression):
    result = run_pipeline(expression, max_attempts=1, use_llm=False)
    assert result.success, result.last_feedback and result.last_feedback.to_prompt()


@pytest.mark.parametrize("source", MULTI_PROGRAMS)
def test_multi_output_kernel_matches_pytorch(source):
    result = run_pipeline(source, max_attempts=1, use_llm=False)
    assert result.success, result.last_feedback and result.last_feedback.to_prompt()


def test_wrong_kernel_is_caught_by_verify():
    # An LLM "fix" that compiles and runs but computes the wrong thing.
    save_kernel_source(generate_kernel_from_expr("x - y"))
    result = run("x + y")
    assert not result.success
    assert result.stage == "verify"
    assert result.diff is not None and result.diff.mismatch_count > 0


def test_broken_kernel_is_a_runtime_failure():
    save_kernel_source(generate_kernel_from_expr("tl.not_a_function(x)"))
    result = run("x + y")
    assert not result.success
    assert result.stage == "runtime"
    assert "not_a_function" in result.message


def test_rewritten_kernel_with_same_size_and_mtime_is_reloaded():
    x, y, out = make_single_tensors(n=256)
    for scale in ["1.0", "2.0"]:
        # Same size and mtime, so linecache would hand Triton the old source unless cleared.
        save_kernel_source(generate_kernel_from_expr(f"x * {scale}"))
        if scale == "1.0":
            mtime = os.stat("kernels/kernel.py").st_mtime_ns
        else:
            os.utime("kernels/kernel.py", ns=(mtime, mtime))
        launch_single(load_kernel(), x, y, out)
    assert torch.allclose(out, x * 2.0)


def _run_on(expression, x, y):
    _, code = compile_from_source(expression)
    save_kernel_source(code)
    out = torch.empty_like(x)
    launch_single(load_kernel(), x, y, out)
    return out


def test_atan2_quadrants_and_axes():
    values = [-2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0]
    grid = torch.tensor([(a, b) for a in values for b in values], device=kernel_device())
    y, x = grid[:, 0].contiguous(), grid[:, 1].contiguous()
    assert torch.allclose(_run_on("atan2(y, x)", x, y), torch.atan2(y, x), atol=1e-5)


def test_atan2_signed_zeros_infinities_and_nan():
    inf, nan = float("inf"), float("nan")
    values = [0.0, -0.0, 1.0, -1.0, 2.5, -2.5, inf, -inf, nan, 1e-30, -1e-30]
    grid = torch.tensor([(a, b) for a in values for b in values], device=kernel_device())
    y, x = grid[:, 0].contiguous(), grid[:, 1].contiguous()
    for source, expected in [
        ("atan2(y, x)", torch.atan2(y, x)),
        ("atan(x)", torch.atan(x)),
        ("asin(x)", torch.asin(x)),
        ("acos(x)", torch.acos(x)),
    ]:
        out = _run_on(source, x, y)
        assert torch.allclose(out, expected, atol=1e-6, equal_nan=True), source
        # atan2(-0.0, -1) is -pi, not pi.
        same_sign = torch.signbit(out) == torch.signbit(expected)
        assert (same_sign | expected.isnan()).all(), source


def test_negation_keeps_the_sign_of_zero():
    x = torch.randn(1024, device=kernel_device())
    # x - x is +0, so -(x - x) is -0 and 1 / -0 is -inf.
    assert (_run_on("1 / -(x - x)", x, x) == float("-inf")).all()


def test_exp_tanh_sigmoid_are_accurate():
    inf = float("inf")
    x = torch.linspace(-87.0, 88.0, 4097, device=kernel_device())
    # tl.exp was up to ~55 ulp off on a GPU; float32 has ~6e-8 per ulp.
    assert torch.allclose(_run_on("exp(x)", x, x), torch.exp(x), rtol=5e-7, atol=0)
    assert torch.allclose(_run_on("sigmoid(x)", x, x), torch.sigmoid(x), rtol=5e-7, atol=1e-30)
    special = torch.tensor([inf, -inf, 89.0, -104.0, 88.7, 0.0], device=kernel_device())
    assert torch.equal(_run_on("exp(x)", special, special), torch.exp(special))
    assert _run_on("exp(x)", *[torch.tensor([float("nan")], device=kernel_device())] * 2).isnan().all()

    # 2 * sigmoid(2x) - 1 cancelled to 0 for tanh(1e-8).
    small = torch.tensor([1e-8, -1e-6, 1e-4, 0.3, -0.6249, 0.6251, 5.0, -20.0, inf, -inf], device=kernel_device())
    assert torch.allclose(_run_on("tanh(x)", small, small), torch.tanh(small), rtol=5e-7, atol=0)


def test_pow_special_cases_match_torch():
    inf, nan = float("inf"), float("nan")
    b = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0, 2.0, -2.0, nan, inf, 0.5, -inf, -inf, -inf, -0.0, -0.0, -0.0, -0.0, -3.0], device=kernel_device())
    e = torch.tensor([nan, inf, inf, -inf, 0.0, nan, 3.0, 0.0, -1.0, -inf, 0.5, -0.5, 3.0, -1.0, -2.0, 3.0, 0.5, 0.5], device=kernel_device())
    out, expected = _run_on("x ** y", b, e), b ** e
    assert torch.allclose(out, expected, equal_nan=True)
    # (-0.0) ** -1 is -inf, and (-0.0) ** 3 is -0.0.
    assert (torch.signbit(out) == torch.signbit(expected))[~expected.isnan()].all()


def test_pow_is_accurate():
    # Rounding e * log2(|b|) in float32 cost up to ~65 ulp (4e-6 relative), so
    # 10 ** (y ** x) failed verification. torch is within 1 ulp.
    x = torch.rand(1 << 16, device=kernel_device()) * 4
    y = torch.randn(1 << 16, device=kernel_device()) * 8
    expected = (x.double() ** y.double()).float()
    finite = expected.isfinite() & (expected.abs() > 1e-30)
    out = _run_on("x ** y", x, y)
    assert torch.allclose(out[finite], expected[finite], rtol=5e-7, atol=0)


def test_division_is_correctly_rounded():
    # Approximate division puts some x / y with |x| <= |y| past 1, and asin is NaN there.
    x = torch.randn(1 << 16, device=kernel_device())
    y = x * (1 + torch.rand_like(x) * 1e-6)
    assert torch.equal(_run_on("x / y", x, y), x / y)
    assert not _run_on("asin(x / y)", x, y).isnan().any()


def test_comparisons_handle_nan_and_signed_zero():
    nan = float("nan")
    x = torch.tensor([1.0, 2.0, nan, 0.0, -0.0, nan, 3.0], device=kernel_device())
    y = torch.tensor([1.0, 3.0, nan, -0.0, 0.0, 1.0, 2.0], device=kernel_device())
    for source, expected in [
        ("x == y", x == y),
        ("x != y", x != y),
        ("x <= y", x <= y),
        ("x > y", x > y),
    ]:
        assert torch.equal(_run_on(source, x, y), expected.to(x.dtype)), source


def test_asin_acos_full_domain():
    x = torch.linspace(-1.0, 1.0, 1001, device=kernel_device())
    y = torch.zeros_like(x)
    assert torch.allclose(_run_on("asin(x)", x, y), torch.asin(x), atol=1e-5)
    assert torch.allclose(_run_on("acos(x)", x, y), torch.acos(x), atol=1e-5)


@pytest.mark.parametrize("block_size", [64, 256, 1024])
@pytest.mark.parametrize("source", ["x * y + sin(x)", "sum(x * y)", "max(x)", "min(x)"])
def test_verify_correctness_across_block_sizes(source, block_size):
    # n not a multiple of block_size exercises the tail mask.
    _, code = compile_from_source(source)
    save_kernel_source(code)
    assert verify_correctness(source, n=1000, block_size=block_size)


@pytest.mark.parametrize("source, expected", [("sum(x + 1)", -4000.0), ("max(x)", -5.0), ("min(-x)", 5.0)])
def test_reduction_ignores_masked_lanes(source, expected):
    x = torch.full((1000,), -5.0, device=kernel_device())
    _, code = compile_from_source(source)
    save_kernel_source(code)
    out = make_single_output(source, x.numel(), device=x.device)
    launch_single(load_kernel(), x, torch.zeros_like(x), out, block_size=256)
    assert out.item() == expected


@pytest.mark.parametrize("source", ["max(x)", "min(-x)"])
@pytest.mark.parametrize("nan_at", [0, 500, 999])
def test_one_nan_makes_max_and_min_nan(source, nan_at):
    x = torch.full((1000,), -5.0, device=kernel_device())
    x[nan_at] = float("nan")
    _, code = compile_from_source(source)
    save_kernel_source(code)
    out = make_single_output(source, x.numel(), device=x.device)
    launch_single(load_kernel(), x, torch.zeros_like(x), out, block_size=256)
    assert out.isnan().item()


def test_llm_triton_override_keeps_reduction():
    _, code = build_kernel("sum(x * y)", triton_expr="x * y")
    save_kernel_source(code)
    assert verify_correctness("sum(x * y)")


@pytest.mark.gpu
@pytest.mark.parametrize("source", ["x * y + sin(x)", "out0 = x * y; out1 = x + y"])
def test_benchmark_produces_sane_report(source):
    _, code = compile_from_source(source)
    save_kernel_source(code)
    report = run_benchmark(source, n=1 << 16, autotune=True)
    assert report.triton_ms > 0
    assert report.pytorch_ms > 0
    assert report.speedup > 0
    assert report.block_size in {item.block_size for item in report.block_size_sweep}
    assert report.memory.peak_bytes >= report.memory.io_bytes
