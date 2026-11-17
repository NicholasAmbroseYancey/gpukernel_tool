"""Common subexpression elimination and dead-temp elimination for fused
multi-output kernels."""

from __future__ import annotations

from collections import Counter

from ir import (
    IRBinOp,
    IRCall,
    IRCompare,
    IRConst,
    IRExpr,
    IRMultiProgram,
    IRReduce,
    IRSelect,
    IRUnaryOp,
    IRVar,
    _depth,
    build_multi_program,
    reachable_temps,
)


def fuse_outputs(assignments: list[tuple[str, IRExpr]]) -> tuple[list[tuple[str, IRExpr]], list[tuple[str, IRExpr]]]:
    counts: Counter[IRExpr] = Counter()

    def count_subexprs(expr: IRExpr) -> None:
        if isinstance(expr, (IRVar, IRConst)):
            return
        if isinstance(expr, IRReduce):
            count_subexprs(expr.arg)
            return
        counts[expr] += 1
        match expr:
            case IRBinOp(left=left, right=right) | IRCompare(left=left, right=right):
                count_subexprs(left)
                count_subexprs(right)
            case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
                count_subexprs(cond)
                count_subexprs(when_true)
                count_subexprs(when_false)
            case IRUnaryOp(operand=operand):
                count_subexprs(operand)
            case IRCall(args=args):
                for arg in args:
                    count_subexprs(arg)

    for _, expr in assignments:
        count_subexprs(expr)

    shared = [expr for expr, freq in counts.items() if freq >= 2]
    shared.sort(key=lambda expr: (_depth(expr), repr(expr)), reverse=True)

    temp_map: dict[IRExpr, str] = {}
    temps: list[tuple[str, IRExpr]] = []
    for index, expr in enumerate(shared):
        name = f"_t{index}"
        temp_map[expr] = name
        temps.append((name, expr))

    def substitute(expr: IRExpr) -> IRExpr:
        if expr in temp_map:
            return IRVar(temp_map[expr])
        match expr:
            case IRBinOp(op=op, left=left, right=right):
                return IRBinOp(op, substitute(left), substitute(right))
            case IRCompare(op=op, left=left, right=right):
                return IRCompare(op, substitute(left), substitute(right))
            case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
                return IRSelect(substitute(cond), substitute(when_true), substitute(when_false))
            case IRUnaryOp(op=op, operand=operand):
                return IRUnaryOp(op, substitute(operand))
            case IRCall(func=func, args=args):
                return IRCall(func, tuple(substitute(arg) for arg in args))
            case IRReduce(op=op, arg=arg):
                return IRReduce(op, substitute(arg))
            case _:
                return expr

    fused_outputs = [(name, substitute(expr)) for name, expr in assignments]
    return temps, fused_outputs


def eliminate_dead_temps(program: IRMultiProgram) -> IRMultiProgram:
    """Drop temps no output needs, directly or through other temps.

    fuse_outputs can leave such temps: in sin(x * y) used twice, x * y also
    repeats, but once sin(x * y) is a temp nothing reads the x * y temp.
    Live temps keep their order, so each is still defined before it is used.
    """
    temp_exprs = {temp.name: temp.expr for temp in program.temps}
    live = reachable_temps((output.expr for output in program.outputs), temp_exprs)
    if len(live) == len(program.temps):
        return program
    return build_multi_program(
        [(output.name, output.expr) for output in program.outputs],
        [(temp.name, temp.expr) for temp in program.temps if temp.name in live],
    )
