"""Running untrusted kernels in a child process with time and memory limits.

The helpers are module-level because the child process imports them.
"""

import ctypes
import time

import pytest

from sandbox import run_isolated


def _add(a, b):
    return a + b


def _raise():
    raise ValueError("bad kernel")


def _hang():
    time.sleep(60)


def _segfault():
    ctypes.string_at(0)


def _allocate_gb(gigabytes):
    return len(bytearray(gigabytes << 30))


def test_result_comes_back():
    result = run_isolated(_add, 2, b=3)
    assert result.ok and result.value == 5


def test_exception_is_reported_not_raised():
    result = run_isolated(_raise)
    assert (result.ok, result.failure) == (False, "error")
    assert "ValueError: bad kernel" in result.message


def test_hang_is_killed_at_the_timeout():
    started = time.monotonic()
    result = run_isolated(_hang, timeout=3)
    assert (result.ok, result.failure) == (False, "timeout")
    assert time.monotonic() - started < 30


def test_crash_is_reported():
    result = run_isolated(_segfault)
    assert (result.ok, result.failure) == (False, "crash")


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="RLIMIT_DATA is Unix-only")
def test_host_memory_is_capped():
    result = run_isolated(_allocate_gb, 6, host_memory_mb=4096, timeout=60)
    assert (result.ok, result.failure) == (False, "error")
    assert "out of host memory" in result.message


@pytest.mark.kernel
def test_isolated_verification_of_real_kernels():
    from benchmark import verify_correctness
    from kernel_writer import save_kernel_source
    from pipeline import run_pipeline

    result = run_pipeline("x * y + sin(x)", max_attempts=1, use_llm=False)
    assert result.success
    assert verify_correctness(result.expression, sizes=[7, 4097], isolated=True)
    save_kernel_source(result.kernel_code.replace("out = ((x * y) + tl.sin(x))", "out = ((x * y) + tl.cos(x))"))
    assert not verify_correctness(result.expression, sizes=[7, 4097], isolated=True)


@pytest.mark.kernel
def test_sweep_of_a_crashing_kernel_fails_every_size_without_crashing_us():
    from benchmark import verify_size_sweep
    from kernel_writer import save_kernel_source
    from pipeline import run_pipeline

    result = run_pipeline("x + y", max_attempts=1, use_llm=False)
    assert result.success
    # Importing this kernel kills the process that loads it.
    save_kernel_source("import os\nos.abort()\n" + result.kernel_code)
    assert verify_size_sweep("x + y", sizes=[7, 1000], isolated=True) == [7, 1000]


@pytest.mark.kernel
def test_a_kernel_that_raises_counts_as_failed_in_process():
    from benchmark import verify_correctness, verify_size_sweep
    from kernel_writer import save_kernel_source
    from pipeline import run_pipeline

    result = run_pipeline("x + y", max_attempts=1, use_llm=False)
    broken = result.kernel_code.replace("out = (x + y)", "out = (x + no_such_name)")
    assert broken != result.kernel_code
    save_kernel_source(broken)
    assert verify_size_sweep("x + y", sizes=[7, 1000]) == [7, 1000]
    assert not verify_correctness("x + y", n=7)


@pytest.mark.kernel
def test_pipeline_attempts_run_in_the_sandbox():
    from pipeline import execute_attempt, run_pipeline

    result = run_pipeline("x * y", max_attempts=1, use_llm=False)
    ok, feedback = execute_attempt("x * y", result.kernel_code, isolated=True, size_sweep=True)
    assert ok and feedback is None
    wrong = result.kernel_code.replace("out = (x * y)", "out = (x + y)")
    assert wrong != result.kernel_code
    ok, feedback = execute_attempt("x * y", wrong, isolated=True)
    assert not ok and feedback is not None
