"""Deterministic IR → Triton kernel generation."""

import math

from ir import (
    IRAssignment,
    IRBinOp,
    IRCall,
    IRCompare,
    IRConst,
    IRExpr,
    IRMultiProgram,
    IRProgram,
    IRReduce,
    IRSelect,
    IRUnaryOp,
    IRVar,
)
from ops import REDUCTION_IDENTITY, TRITON_REDUCTIONS, triton_func_call
from triton_helpers import helpers_for

MAX_EXPANDED_POWER = 16

# torch.amax/amin are NaN if any input is, but tl.max/tl.min and the float
# atomics skip NaN. A block that saw NaN swaps these bits into the output:
# +NaN for max and -NaN for min, which the float atomic_max/atomic_min never
# replace. The swap goes through an int32 pointer because the interpreter has
# no float atomic_xchg.
NAN_BITS = {"max": 0x7FC00000, "min": -0x400000}


SINGLE_KERNEL_TEMPLATE = """import triton
import triton.language as tl
{helpers}
@triton.jit
def kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    out = {output_expr}

{store_line}
"""


def generate_kernel(program: IRProgram) -> str:
    output = program.output
    if isinstance(output, IRReduce):
        return generate_kernel_from_expr(emit_triton(output.arg), reduce=output.op)
    return generate_kernel_from_expr(emit_triton(output))


def generate_kernel_from_expr(output_expr: str, *, reduce: str | None = None) -> str:
    return SINGLE_KERNEL_TEMPLATE.format(
        output_expr=output_expr,
        helpers=helpers_for(output_expr),
        store_line=_emit_store("out", reduce),
    )


def _emit_store(name: str, reduce: str | None) -> str:
    if reduce is None:
        return f"    tl.store({name}_ptr + offsets, {name}, mask=mask)"
    block_op, atomic_op = TRITON_REDUCTIONS[reduce]
    identity = REDUCTION_IDENTITY[reduce]
    fill = repr(identity) if identity == 0 else f'float("{identity}")'
    line = f"    {atomic_op}({name}_ptr, {block_op}(tl.where(mask, {name}, {fill}), axis=0))"
    if reduce not in NAN_BITS:
        return line
    has_nan = f"tl.sum(tl.where(mask & ({name} != {name}), 1, 0), axis=0) > 0"
    return (
        f"{line}\n"
        f"    tl.atomic_xchg({name}_ptr.to(tl.pointer_type(tl.int32)), {NAN_BITS[reduce]}, mask={has_nan})"
    )


def generate_multi_kernel(program: IRMultiProgram) -> str:
    ptr_params = ", ".join(f"{item.name}_ptr" for item in program.outputs)
    body_lines = _emit_body(program.temps, program.outputs)
    store_lines = [
        _emit_store(item.name, item.expr.op if isinstance(item.expr, IRReduce) else None)
        for item in program.outputs
    ]
    helpers = helpers_for("\n".join(body_lines))

    return f"""import triton
import triton.language as tl
{helpers}
@triton.jit
def kernel(x_ptr, y_ptr, {ptr_params}, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

{chr(10).join(body_lines)}

{chr(10).join(store_lines)}
"""


def _emit_body(
    temps: tuple[IRAssignment, ...],
    outputs: tuple[IRAssignment, ...],
) -> list[str]:
    lines: list[str] = []
    for temp in temps:
        lines.append(f"    {temp.name} = {emit_triton(temp.expr)}")
    for output in outputs:
        expr = output.expr.arg if isinstance(output.expr, IRReduce) else output.expr
        lines.append(f"    {output.name} = {emit_triton(expr)}")
    return lines


def emit_triton(expr: IRExpr) -> str:
    match expr:
        case IRVar(name=name):
            return name
        case IRConst(value=value):
            # Always a float literal: Triton types `2` as int32, which tl.sqrt,
            # tl.log2, tl.floor... reject, and ints past int64 don't compile.
            if math.isinf(value):
                return 'float("inf")'
            return repr(float(value))
        case IRBinOp(op=op, left=left, right=right):
            left_s = emit_triton(left)
            right_s = emit_triton(right)
            if op == "**":
                return _emit_pow(left_s, right, right_s)
            if op == "/":
                # On a GPU, `/` is approximate (~2 ulp), so x / y can round past 1
                # and make asin/acos NaN where torch's correctly rounded division isn't.
                return f"tl.div_rn({left_s}, {right_s})"
            return f"({left_s} {op} {right_s})"
        case IRCompare(op=op, left=left, right=right):
            # A Triton int1 mask; tl.store casts it to the float output as 1.0 / 0.0.
            return f"({emit_triton(left)} {op} {emit_triton(right)})"
        case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
            return f"tl.where({emit_triton(cond)}, {emit_triton(when_true)}, {emit_triton(when_false)})"
        case IRUnaryOp(op=op, operand=operand):
            val = emit_triton(operand)
            if op == "+":
                return f"(+{val})"
            return f"(-{val})"
        case IRCall(func=func, args=args):
            arg_s = [emit_triton(arg) for arg in args]
            return triton_func_call(func, *arg_s)


def _emit_pow(base: str, exponent: IRExpr, exponent_s: str) -> str:
    value = _const_value(exponent)
    if value is not None:
        if value == 0.5:
            return f"tl.sqrt({base})"
        if value == -0.5:
            return f"tl.rsqrt({base})"
        if value.is_integer() and abs(value) <= MAX_EXPANDED_POWER:
            return _emit_int_pow(base, int(value))
    return f"_gk_pow({base}, {exponent_s})"


def _emit_int_pow(base: str, n: int) -> str:
    if n == 0:
        return "1.0"
    if n < 0:
        return f"(1.0 / {_emit_int_pow(base, -n)})"
    return "(" + " * ".join([base] * n) + ")"


def _const_value(expr: IRExpr) -> float | None:
    match expr:
        case IRConst(value=value):
            return value
        case IRUnaryOp(op=op, operand=operand):
            inner = _const_value(operand)
            if inner is None:
                return None
            return -inner if op == "-" else inner
    return None
