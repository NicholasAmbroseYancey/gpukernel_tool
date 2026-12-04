"""float16 / bfloat16 kernels, per-operation tolerances and the size sweep.

The tolerance and dtype-argument tests are mocked and run anywhere; the
kernel tests run real Triton kernels (CUDA, or TRITON_INTERPRET=1 on the CPU).
"""

import pytest
import torch

from benchmark import default_verify_sizes, verify_correctness, verify_size_sweep
from config import VERIFY_SIZES, VERIFY_SIZES_INTERPRETER
from launch import DTYPES, kernel_device, make_inputs, make_output, resolve_dtype
from pipeline import run_pipeline
from verify import EPS, RTOL_ULPS_FLOAT32, RTOL_ULPS_HALF, Tolerance, check, operations_in, reference, tolerance_for


# --- mocked: tolerances and dtype handling ---------------------------------


def test_operations_are_found_in_expressions_and_programs():
    assert operations_in("x * y") == set()
    assert operations_in("sin(x) + y ** 2.5") == {"sin", "pow"}
    assert operations_in("out = arctan(x)") == {"atan"}  # alias, "out =" form
    assert operations_in("out0 = tan(x); out1 = sum(x * y)") == {"tan", "sum"}


def test_tolerance_is_the_loosest_operation_used():
    eps = EPS[torch.float32]
    assert tolerance_for("x + y") == Tolerance(atol=1e-3, rtol=RTOL_ULPS_FLOAT32["default"] * eps)
    assert tolerance_for("x + tan(y)").rtol == RTOL_ULPS_FLOAT32["tan"] * eps
    assert tolerance_for("sum(tan(x))").rtol == RTOL_ULPS_FLOAT32["sum"] * eps


def test_half_dtypes_are_measured_in_their_own_ulps():
    for name in ("float16", "bfloat16"):
        dtype = DTYPES[name]
        tol = tolerance_for("x * y", dtype)
        assert tol.rtol == RTOL_ULPS_HALF["default"] * EPS[dtype]
        assert tol.atol == 4 * EPS[dtype]
        assert tolerance_for("x ** y", dtype).rtol == RTOL_ULPS_HALF["pow"] * EPS[dtype]
    # bfloat16 keeps 3 fewer mantissa bits than float16, so it is 8x looser.
    assert tolerance_for("x", torch.bfloat16).rtol == 8 * tolerance_for("x", torch.float16).rtol


def test_reduction_tolerance_is_float32_for_half_inputs():
    # sum() stores float32 whatever the input dtype, so its error is in float32 ulps.
    tol = tolerance_for("sum(x)", torch.float16)
    assert tol.rtol >= RTOL_ULPS_FLOAT32["sum"] * EPS[torch.float32]


def test_reference_rounds_once_to_the_output_dtype():
    x = torch.tensor([1.0, 2.0, 3.0]).to(torch.float16)
    y = torch.tensor([3.0, 7.0, 11.0]).to(torch.float16)
    ref = reference("x / y + x / y", x, y)
    assert ref.dtype == torch.float16
    expected = ((x.float() / y.float()) * 2).to(torch.float16)
    assert torch.equal(ref, expected)
    assert reference("sum(x)", x, y).dtype == torch.float32


def test_check_rejects_an_error_of_a_few_ulps_in_half():
    x, y = make_inputs(256, dtype=torch.float16)
    ref = reference("x * y + 1", x, y)
    assert check(x, y, ref.clone(), "x * y + 1")
    wrong = (ref.float() * (1 + 8 * EPS[torch.float16])).to(torch.float16)
    assert not check(x, y, wrong, "x * y + 1")


def test_dtype_names_resolve():
    assert resolve_dtype(None) is torch.float32
    assert resolve_dtype("bfloat16") is torch.bfloat16
    assert resolve_dtype(torch.float16) is torch.float16
    with pytest.raises(ValueError, match="float64"):
        resolve_dtype("float64")


def test_reduction_outputs_stay_float32():
    assert make_output(8, "sum", dtype="float16").dtype == torch.float32
    assert make_output(8, None, dtype="float16").dtype == torch.float16


def test_interpreter_uses_the_shorter_size_sweep(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert default_verify_sizes() == VERIFY_SIZES_INTERPRETER
    assert min(VERIFY_SIZES) == 1 and max(VERIFY_SIZES) >= 1 << 24


# --- real kernels ------------------------------------------------------------

HALF_EXPRESSIONS = [
    "x * y + sin(x)",
    "exp(x) / (1 + exp(y))",
    "where(x > y, tanh(x), atan2(y, x))",
    "abs(x) ** 1.5 + sqrt(abs(y))",
    "sum(x * y)",
    "max(x * y)",
    "out0 = x * y; out1 = x * y + cos(y); out2 = sum(x)",
]


def _half_dtypes():
    names = ["float16"]
    # NumPy has no bfloat16, so the Triton interpreter cannot run it.
    if kernel_device() != "cpu":
        names.append("bfloat16")
    return names


@pytest.mark.kernel
@pytest.mark.parametrize("source", HALF_EXPRESSIONS)
def test_half_precision_kernels_match_the_reference(source):
    for dtype in _half_dtypes():
        result = run_pipeline(source, max_attempts=1, use_llm=False, dtype=dtype)
        assert result.success, (dtype, result.last_feedback and result.last_feedback.to_prompt())


@pytest.mark.kernel
def test_size_sweep_passes_at_every_size():
    result = run_pipeline("x * y + sin(x)", max_attempts=1, use_llm=False)
    assert result.success
    sizes = [1, 7, 1000, 4097]
    assert verify_size_sweep(result.expression, sizes=sizes) == []
    assert verify_size_sweep(result.expression, sizes=sizes, dtype="float16") == []


@pytest.mark.kernel
def test_size_sweep_reports_the_sizes_that_fail():
    # A kernel that writes 0 past the first block is right only for n <= BLOCK_SIZE.
    from kernel_writer import save_kernel_source

    result = run_pipeline("x + y", max_attempts=1, use_llm=False)
    broken = result.kernel_code.replace("out = (x + y)", "out = tl.where(offsets < BLOCK_SIZE, x + y, 0.0)")
    assert broken != result.kernel_code
    save_kernel_source(broken)
    assert verify_size_sweep("x + y", sizes=[7, 1000], block_size=256) == [1000]


@pytest.mark.kernel
def test_pipeline_size_sweep_runs_the_whole_sweep():
    result = run_pipeline("x - y", max_attempts=1, use_llm=False, size_sweep=True)
    assert result.success
    assert verify_correctness(result.expression, n=4097)
