"""Tests for the LLM Optimization Engine's accept/reject logic.

Owner: Bryson Wingate (LLM Optimization Engine).

These test classify_candidate() directly with plain floats — no GPU,
no Ollama, no real benchmark run required. The goal is to pin down the
noise-margin boundary deterministically, since real benchmark numbers
won't reliably land in the narrow "faster but not by enough" band on
any given run.
"""

from ai_optimizer import NOISE_MARGIN, classify_candidate


def test_default_margin_is_two_percent():
    assert NOISE_MARGIN == 0.02


def test_clear_improvement_is_accepted():
    # 10% faster than best: comfortably past the 2% margin.
    assert classify_candidate(0.90, 1.00) == "improved"


def test_exactly_at_margin_is_not_improved():
    # Exactly 2% faster == the threshold itself; strict "<" means this
    # boundary value does NOT count as improved.
    assert classify_candidate(0.98, 1.00) == "within_margin"


def test_just_inside_margin_is_improved():
    # Just over 2% faster: should cross the strict "<" threshold.
    assert classify_candidate(0.979, 1.00) == "improved"


def test_faster_but_within_margin_is_flagged_not_accepted():
    # 1% faster than best: numerically better, but inside the 2% margin,
    # so it should NOT be accepted as an improvement.
    assert classify_candidate(0.99, 1.00) == "within_margin"


def test_slower_candidate_is_no_improvement():
    assert classify_candidate(1.05, 1.00) == "no_improvement"


def test_equal_candidate_is_no_improvement():
    assert classify_candidate(1.00, 1.00) == "no_improvement"


def test_custom_margin_is_respected():
    # With a 10% margin, a 5% improvement should NOT count.
    assert classify_candidate(0.95, 1.00, margin=0.10) == "within_margin"
    # But a 15% improvement should.
    assert classify_candidate(0.85, 1.00, margin=0.10) == "improved"


# --- Repeated-plan skipping and early stopping ---------------------------
# The LLM often re-proposes the configuration that is already the best (or
# one it already tried). Re-benchmarking an identical kernel only measures
# jitter, so the loop must skip repeats and stop after MAX_REPEATED_PLANS
# repeats in a row. Benchmark, verification, and the LLM are mocked.

from unittest.mock import patch

import pytest

from ai_optimizer import MAX_REPEATED_PLANS, PLATEAU_ROUNDS, SAMPLE_TEMPERATURE, run_ai_compiler
from benchmark import BenchmarkReport, estimate_memory
from compiler import compile_expression
from pipeline import PipelineResult

BASE_SOURCE = "x * y + x"


def _bench(triton_ms, block_size=256):
    return BenchmarkReport(
        source=BASE_SOURCE,
        n=1024,
        block_size=block_size,
        triton_ms=triton_ms,
        pytorch_ms=1.0,
        speedup=1.0 / triton_ms,
        memory=estimate_memory(1024),
    )


@pytest.fixture
def mocks():
    # Baseline uses the real generated code so a plan that re-proposes the
    # starting expression compiles to an identical kernel.
    code, _ = compile_expression(BASE_SOURCE)
    compiled = PipelineResult(success=True, expression=BASE_SOURCE, kernel_code=code, attempts=1)
    with patch("ai_optimizer.run_pipeline", return_value=compiled), \
         patch("ai_optimizer.run_benchmark") as bench, \
         patch("ai_optimizer.verify_correctness", return_value=True) as verify, \
         patch("ai_optimizer.generate") as llm:
        yield {"bench": bench, "verify": verify, "llm": llm}


def _run(mocks, replies, timings, max_rounds=None):
    mocks["llm"].side_effect = replies
    mocks["bench"].side_effect = [_bench(ms, bs) for ms, bs in timings]
    return run_ai_compiler(BASE_SOURCE, n=1024, max_rounds=max_rounds or len(replies), candidates=1)


def test_replaying_the_baseline_is_skipped(mocks):
    result = _run(mocks, [f"EXPRESSION: {BASE_SOURCE}"], [(1.0, 256)])
    assert mocks["bench"].call_count == 1  # baseline only
    mocks["verify"].assert_not_called()
    assert result.benchmark.triton_ms == 1.0


def test_same_plan_twice_is_benchmarked_once(mocks):
    replies = ["BLOCK_SIZE: 512", "BLOCK_SIZE: 512"]
    _run(mocks, replies, [(1.0, 256), (0.9, 512)])
    assert mocks["bench"].call_count == 2  # baseline + first 512 attempt


def test_spelling_differences_count_as_repeats(mocks):
    # Same expression, different whitespace -> identical generated kernel.
    replies = ["EXPRESSION: x * (y + 1)", "EXPRESSION: x*(y+1)"]
    _run(mocks, replies, [(1.0, 256), (0.9, 256)])
    assert mocks["bench"].call_count == 2


def test_stops_after_consecutive_repeats(mocks):
    replies = ["BLOCK_SIZE: 512"] * 5
    result = _run(mocks, replies, [(1.0, 256), (0.9, 512)])
    # Round 1 is new; rounds 2..(1 + MAX_REPEATED_PLANS) repeat, then stop.
    assert mocks["llm"].call_count == 1 + MAX_REPEATED_PLANS
    assert len(result.plans) == 1 + MAX_REPEATED_PLANS


def test_new_plan_resets_repeat_counter(mocks):
    replies = [
        "BLOCK_SIZE: 512",
        "BLOCK_SIZE: 512",   # repeat 1
        "BLOCK_SIZE: 1024",  # new (and faster) -> both counters reset
        "BLOCK_SIZE: 512",   # repeat 1 again, not 2
        "BLOCK_SIZE: 128",   # still running
    ]
    _run(mocks, replies, [(1.0, 256), (0.9, 512), (0.8, 1024), (0.97, 128)])
    assert mocks["llm"].call_count == 5
    assert mocks["bench"].call_count == 4


def test_autotuned_block_size_is_remembered(mocks):
    # First plan autotunes and lands on 512; an explicit 512 later is a repeat.
    replies = ["EXPRESSION: x * (y + 1)", "EXPRESSION: x * (y + 1)\nBLOCK_SIZE: 512"]
    _run(mocks, replies, [(1.0, 256), (0.9, 512)])
    assert mocks["bench"].call_count == 2

def test_fastest_candidate_of_a_round_is_kept(mocks):
    replies = ["EXPRESSION: x * (y + 1)", "BLOCK_SIZE: 512", "BLOCK_SIZE: 1024"]
    mocks["llm"].side_effect = replies
    mocks["bench"].side_effect = [_bench(1.0), _bench(0.9), _bench(0.5, 512), _bench(0.8, 1024)]
    result = run_ai_compiler(BASE_SOURCE, n=1024, max_rounds=1, candidates=3)
    assert result.benchmark.triton_ms == 0.5
    assert result.block_size == 512
    # The first sample is deterministic; the others are sampled.
    calls = mocks["llm"].call_args_list
    assert "temperature" not in calls[0].kwargs
    assert calls[1].kwargs["temperature"] == SAMPLE_TEMPERATURE


def test_stops_on_a_plateau(mocks):
    replies = [f"BLOCK_SIZE: {size}" for size in (64, 128, 512, 1024, 32, 16)]
    result = _run(mocks, replies, [(1.0, 256)] + [(1.0, 256)] * 6, max_rounds=8)
    assert mocks["llm"].call_count == PLATEAU_ROUNDS
    assert len(result.plans) == PLATEAU_ROUNDS


def test_rounds_of_only_invalid_plans_count_toward_the_plateau(mocks):
    # Seen with qwen2.5-coder:7b: plans that use undefined names, every round.
    replies = ["PROGRAM:\nout0 = _t0 + 1"] * 8
    result = _run(mocks, replies, [(1.0, 256)], max_rounds=8)
    assert mocks["llm"].call_count == PLATEAU_ROUNDS
    assert result.benchmark.triton_ms == 1.0


def test_program_form_of_the_same_expression_is_not_math_changing(mocks):
    # The LLM often answers a single-output prompt with `out0 = ...`.
    replies = [f"PROGRAM:\nout0 = {BASE_SOURCE}\nBLOCK_SIZE: 512"]
    result = _run(mocks, replies, [(1.0, 256), (0.5, 512)])
    assert result.source == BASE_SOURCE
    assert result.benchmark.triton_ms == 0.5


def test_defaults_are_eight_rounds_of_three():
    import inspect

    params = inspect.signature(run_ai_compiler).parameters
    assert params["max_rounds"].default == 8
    assert params["candidates"].default == 3
