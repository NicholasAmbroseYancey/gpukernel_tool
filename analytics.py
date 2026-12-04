"""Benchmark analytics: roofline class, occupancy, bandwidth and per-output latency.

Everything here is computed from the device's reported properties and from the
compiled kernel's metadata, so it needs no profiler permissions (unlike Nsight
Compute). Occupancy is the theoretical value from registers, warps and shared
memory, not the achieved occupancy a profiler would measure. Peak numbers are
at the clock the driver reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from compiler import compile_program, is_multi_output
from ir import (
    IRBinOp,
    IRCall,
    IRCompare,
    IRConst,
    IRExpr,
    IRReduce,
    IRSelect,
    IRUnaryOp,
    IRVar,
    ast_to_ir,
)
from parser import parse_expression

# FP32 lanes per SM (2 FLOPs each per cycle, as a fused multiply-add) by
# compute capability, from NVIDIA's CUDA C++ Programming Guide.
FP32_LANES_PER_SM = {
    (7, 0): 64,
    (7, 5): 64,
    (8, 0): 64,
    (8, 6): 128,
    (8, 7): 128,
    (8, 9): 128,
    (9, 0): 128,
    (10, 0): 128,
    (12, 0): 128,
}

# Most thread blocks that can be resident on one SM, by compute capability.
MAX_BLOCKS_PER_SM = {
    (7, 0): 32,
    (7, 5): 16,
    (8, 0): 32,
    (8, 6): 16,
    (8, 7): 16,
    (8, 9): 24,
    (9, 0): 32,
    (10, 0): 32,
    (12, 0): 32,
}

# Registers are allocated per warp in units of this many.
REGISTER_ALLOCATION_UNIT = 256

# Rough cost of one evaluation of each operation, in FP32 FLOPs. Arithmetic,
# comparisons and selects are one instruction. Transcendental functions are a
# special-function-unit instruction plus range reduction and fix-up, so they
# are counted as 8; pow (exp2 of y * log2(x) with special cases) as 16. These
# only place a kernel on the roofline, so being off by 2x rarely changes
# whether it is memory-bound.
FLOPS_PER_CALL = {
    "abs": 1,
    "max": 1,
    "min": 1,
    "sqrt": 1,
    "sigmoid": 10,
    "pow": 16,
}
DEFAULT_CALL_FLOPS = 8


@dataclass
class DeviceSpec:
    name: str
    sm_count: int
    peak_bandwidth_gbs: float
    peak_gflops_fp32: float
    max_warps_per_sm: int
    regs_per_sm: int
    shared_per_sm: int
    max_blocks_per_sm: int
    l2_bytes: int = 0

    @property
    def ridge_flops_per_byte(self) -> float:
        """Arithmetic intensity where the roofline turns from memory to compute."""
        return self.peak_gflops_fp32 / self.peak_bandwidth_gbs


@dataclass
class Occupancy:
    num_warps: int
    registers_per_thread: int
    shared_bytes: int
    blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    limited_by: str

    @property
    def fraction(self) -> float:
        return self.active_warps_per_sm / self.max_warps_per_sm


@dataclass
class OutputLatency:
    name: str
    expression: str
    ms: float


@dataclass
class KernelAnalytics:
    device: str
    flops_per_element: int
    bytes_moved: int
    arithmetic_intensity: float
    ridge_point: float
    bound: str  # "memory-bound" or "compute-bound"
    achieved_bandwidth_gbs: float
    peak_bandwidth_gbs: float
    achieved_gflops: float
    peak_gflops: float
    occupancy: Occupancy | None
    per_output: list[OutputLatency]
    l2_bytes: int = 0

    @property
    def fits_in_l2(self) -> bool:
        """Whether the inputs and outputs fit in the L2 cache. Repeated timed
        runs then read from L2, so bandwidth can exceed the DRAM peak."""
        return 0 < self.bytes_moved <= self.l2_bytes

    @property
    def bandwidth_fraction(self) -> float:
        return self.achieved_bandwidth_gbs / self.peak_bandwidth_gbs

    @property
    def compute_fraction(self) -> float:
        return self.achieved_gflops / self.peak_gflops

    @property
    def bottleneck(self) -> OutputLatency | None:
        return max(self.per_output, key=lambda item: item.ms) if self.per_output else None

    def summary_lines(self) -> list[str]:
        lines = [
            f"roofline: {self.bound} (intensity {self.arithmetic_intensity:.2f} FLOP/byte, "
            f"ridge {self.ridge_point:.1f} FLOP/byte on {self.device})",
            f"bandwidth: {self.achieved_bandwidth_gbs:.1f} GB/s = {self.bandwidth_fraction:.0%} of "
            f"{self.peak_bandwidth_gbs:.0f} GB/s DRAM peak"
            + (
                f" (the {self.bytes_moved / 1e6:.1f} MB working set fits in the "
                f"{self.l2_bytes / 1e6:.0f} MB L2 cache; use a larger --n to measure DRAM)"
                if self.fits_in_l2
                else ""
            ),
            f"compute: {self.achieved_gflops:.1f} GFLOP/s = {self.compute_fraction:.1%} of "
            f"{self.peak_gflops:.0f} GFLOP/s peak (~{self.flops_per_element} FLOP/element)",
        ]
        if self.occupancy is not None:
            occ = self.occupancy
            lines.append(
                f"occupancy (theoretical): {occ.fraction:.0%} ({occ.active_warps_per_sm}/{occ.max_warps_per_sm} "
                f"warps per SM; {occ.num_warps} warps/block, {occ.registers_per_thread} registers/thread, "
                f"limited by {occ.limited_by})"
            )
        if self.per_output:
            parts = ", ".join(f"{item.name}={item.ms:.4f} ms" for item in self.per_output)
            lines.append(f"per-output latency (each alone): {parts}")
            lines.append(f"bottleneck: {self.bottleneck.name}")
        return lines


def device_spec(device: int | None = None) -> DeviceSpec | None:
    """The current CUDA device's peak numbers, or None without a GPU."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
    cc = (props.major, props.minor)
    lanes = FP32_LANES_PER_SM.get(cc, 128)
    # memory_clock_rate is in kHz; DDR memory moves data on both clock edges.
    bandwidth = 2 * props.memory_clock_rate * 1e3 * props.memory_bus_width / 8 / 1e9
    gflops = props.multi_processor_count * lanes * 2 * props.clock_rate * 1e3 / 1e9
    return DeviceSpec(
        name=props.name,
        sm_count=props.multi_processor_count,
        peak_bandwidth_gbs=bandwidth,
        peak_gflops_fp32=gflops,
        max_warps_per_sm=props.max_threads_per_multi_processor // props.warp_size,
        regs_per_sm=props.regs_per_multiprocessor,
        shared_per_sm=props.shared_memory_per_multiprocessor,
        max_blocks_per_sm=MAX_BLOCKS_PER_SM.get(cc, 16),
        l2_bytes=getattr(props, "L2_cache_size", 0),
    )


def theoretical_occupancy(spec: DeviceSpec, *, num_warps: int, registers: int, shared_bytes: int) -> Occupancy:
    """Warps resident per SM, from the three per-SM limits and the block limit."""
    limits = {"block limit": spec.max_blocks_per_sm, "warps": spec.max_warps_per_sm // num_warps}
    if registers > 0:
        regs_per_warp = math.ceil(registers * 32 / REGISTER_ALLOCATION_UNIT) * REGISTER_ALLOCATION_UNIT
        limits["registers"] = (spec.regs_per_sm // regs_per_warp) // num_warps
    if shared_bytes > 0:
        limits["shared memory"] = spec.shared_per_sm // shared_bytes
    limited_by = min(limits, key=limits.get)
    blocks = max(0, limits[limited_by])
    return Occupancy(
        num_warps=num_warps,
        registers_per_thread=registers,
        shared_bytes=shared_bytes,
        blocks_per_sm=blocks,
        active_warps_per_sm=blocks * num_warps,
        max_warps_per_sm=spec.max_warps_per_sm,
        limited_by=limited_by,
    )


def occupancy_of(compiled, spec: DeviceSpec) -> Occupancy | None:
    """Occupancy of a launched Triton kernel (the object kernel[grid](...) returns)."""
    try:
        return theoretical_occupancy(
            spec,
            num_warps=int(compiled.metadata.num_warps),
            registers=int(compiled.n_regs),
            shared_bytes=int(compiled.metadata.shared),
        )
    except (AttributeError, TypeError, ValueError):
        return None  # the interpreter, or a Triton without this metadata


def flops_per_element(source: str) -> int:
    """Estimated FP32 FLOPs per input element. A fused temp counts once."""
    if is_multi_output(source):
        _, program = compile_program(source)
        exprs = [item.expr for item in program.temps] + [item.expr for item in program.outputs]
    else:
        exprs = [ast_to_ir(parse_expression(source)).output]
    return sum(_flops(expr) for expr in exprs)


def _flops(expr: IRExpr) -> int:
    match expr:
        case IRVar() | IRConst():
            return 0
        case IRBinOp(op=op, left=left, right=right):
            own = FLOPS_PER_CALL["pow"] if op == "**" else 1
            return own + _flops(left) + _flops(right)
        case IRCompare(left=left, right=right):
            return 1 + _flops(left) + _flops(right)
        case IRSelect(cond=cond, when_true=a, when_false=b):
            return 1 + _flops(cond) + _flops(a) + _flops(b)
        case IRUnaryOp(operand=operand):
            return (0 if expr.op == "+" else 1) + _flops(operand)
        case IRCall(func=func, args=args):
            return FLOPS_PER_CALL.get(func, DEFAULT_CALL_FLOPS) + sum(_flops(arg) for arg in args)
        case IRReduce(arg=arg):
            return 1 + _flops(arg)
    return 0


def analyze(
    source: str,
    *,
    n: int,
    triton_ms: float,
    bytes_moved: int,
    compiled=None,
    per_output: list[OutputLatency] | None = None,
    spec: DeviceSpec | None = None,
) -> KernelAnalytics | None:
    spec = spec or device_spec()
    if spec is None or triton_ms <= 0:
        return None
    flops = flops_per_element(source)
    seconds = triton_ms / 1000
    intensity = flops * n / bytes_moved if bytes_moved else math.inf
    ridge = spec.ridge_flops_per_byte
    return KernelAnalytics(
        device=spec.name,
        flops_per_element=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=intensity,
        ridge_point=ridge,
        bound="memory-bound" if intensity < ridge else "compute-bound",
        achieved_bandwidth_gbs=bytes_moved / seconds / 1e9,
        peak_bandwidth_gbs=spec.peak_bandwidth_gbs,
        achieved_gflops=flops * n / seconds / 1e9,
        peak_gflops=spec.peak_gflops_fp32,
        occupancy=occupancy_of(compiled, spec) if compiled is not None else None,
        per_output=per_output or [],
        l2_bytes=spec.l2_bytes,
    )
