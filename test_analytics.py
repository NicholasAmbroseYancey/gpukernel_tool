"""Roofline class, occupancy, bandwidth and per-output latency.

The arithmetic is tested with a made-up device, so it runs anywhere; the
last test benchmarks on a real GPU.
"""

from types import SimpleNamespace

import pytest

from analytics import (
    DeviceSpec,
    OutputLatency,
    analyze,
    flops_per_element,
    occupancy_of,
    theoretical_occupancy,
)

# Roughly an RTX 4070 Laptop GPU.
SPEC = DeviceSpec(
    name="Test GPU",
    sm_count=36,
    peak_bandwidth_gbs=256.0,
    peak_gflops_fp32=14_792.0,
    max_warps_per_sm=48,
    regs_per_sm=65_536,
    shared_per_sm=102_400,
    max_blocks_per_sm=24,
    l2_bytes=32 << 20,
)


def test_flops_count_each_operation_once():
    assert flops_per_element("x + y") == 1
    assert flops_per_element("x * y + sin(x)") == 1 + 1 + 8
    assert flops_per_element("where(x > y, x, y)") == 2
    assert flops_per_element("sum(x * y)") == 2
    # Fusion computes the shared x * y once for both outputs.
    assert flops_per_element("out0 = x * y; out1 = x * y + 1") == 2


def test_small_kernels_are_memory_bound():
    result = analyze("x + y", n=1 << 20, triton_ms=0.1, bytes_moved=12 << 20, spec=SPEC)
    assert result.bound == "memory-bound"
    assert result.arithmetic_intensity == pytest.approx((1 << 20) / (12 << 20))
    assert result.achieved_bandwidth_gbs == pytest.approx((12 << 20) / 1e-4 / 1e9)
    assert result.bandwidth_fraction == pytest.approx(result.achieved_bandwidth_gbs / 256.0)
    assert result.fits_in_l2


def test_heavy_math_is_compute_bound():
    # About 1,000 FLOPs per element, past the ~700 the ridge needs at 12 bytes.
    source = " + ".join(["sin(x) * cos(y) * exp(x)"] * 40)
    result = analyze(source, n=1 << 24, triton_ms=50.0, bytes_moved=3 * 4 << 24, spec=SPEC)
    assert result.arithmetic_intensity > SPEC.ridge_flops_per_byte
    assert result.bound == "compute-bound"
    assert not result.fits_in_l2


def test_occupancy_limits():
    # 4 warps, few registers: limited by the 48 warps an SM can hold.
    occ = theoretical_occupancy(SPEC, num_warps=4, registers=16, shared_bytes=0)
    assert (occ.blocks_per_sm, occ.active_warps_per_sm, occ.limited_by) == (12, 48, "warps")
    assert occ.fraction == 1.0
    # 68 registers round up to 2,304 per warp: 28 warps fit, so 7 blocks of 4.
    occ = theoretical_occupancy(SPEC, num_warps=4, registers=68, shared_bytes=0)
    assert (occ.active_warps_per_sm, occ.limited_by) == (28, "registers")
    # 1 warp per block: the 24-block limit binds first.
    occ = theoretical_occupancy(SPEC, num_warps=1, registers=16, shared_bytes=0)
    assert (occ.active_warps_per_sm, occ.limited_by) == (24, "block limit")
    # 40 KB of shared memory per block: 2 blocks fit in 100 KB.
    occ = theoretical_occupancy(SPEC, num_warps=4, registers=16, shared_bytes=40_000)
    assert (occ.blocks_per_sm, occ.limited_by) == (2, "shared memory")


def test_occupancy_reads_the_compiled_kernel():
    compiled = SimpleNamespace(n_regs=32, metadata=SimpleNamespace(num_warps=8, shared=0))
    assert occupancy_of(compiled, SPEC).active_warps_per_sm == 48
    assert occupancy_of(object(), SPEC) is None  # e.g. the interpreter


def test_summary_names_the_bottleneck_output():
    per_output = [OutputLatency("out0", "x * y", 0.02), OutputLatency("out1", "exp(x) * sin(y)", 0.05)]
    result = analyze(
        "out0 = x * y; out1 = exp(x) * sin(y)",
        n=1 << 20,
        triton_ms=0.06,
        bytes_moved=16 << 20,
        per_output=per_output,
        spec=SPEC,
    )
    assert result.bottleneck.name == "out1"
    text = "\n".join(result.summary_lines())
    assert "memory-bound" in text and "bottleneck: out1" in text and "L2 cache" in text


def test_no_gpu_means_no_analytics(monkeypatch):
    import analytics

    monkeypatch.setattr(analytics.torch.cuda, "is_available", lambda: False)
    assert analytics.analyze("x + y", n=10, triton_ms=1.0, bytes_moved=120) is None


@pytest.mark.gpu
def test_benchmark_reports_analytics_on_a_real_gpu():
    from benchmark import run_benchmark
    from pipeline import run_pipeline

    source = "out0 = x * y; out1 = x * y + sin(x)"
    assert run_pipeline(source, use_llm=False).success
    report = run_benchmark(source, n=1 << 16, dtype="float16")
    assert report.dtype == "float16"
    analytics = report.analytics
    assert analytics is not None and analytics.bound == "memory-bound"
    assert analytics.occupancy is not None and 0 < analytics.occupancy.fraction <= 1
    assert [item.name for item in analytics.per_output] == ["out0", "out1"]
    assert "roofline:" in report.summary()
