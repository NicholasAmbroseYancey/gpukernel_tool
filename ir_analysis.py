"""IR analysis helpers for the AI optimizer."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from compiler import is_multi_output, lower_program
from fusion import eliminate_dead_temps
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
    _collect_names,
    _collect_vars,
    _depth,
    build_multi_program,
    expr_to_ir,
    reachable_temps,
)
from parser import parse_expression


@dataclass(frozen=True)
class ValueDeps:
    """What one temp or output reads, and which outputs need a temp."""

    name: str
    kind: str  # "temp" or "output"
    inputs: tuple[str, ...]  # x / y read directly
    temps: tuple[str, ...]  # temps read directly, in program order
    all_inputs: tuple[str, ...]  # x / y read directly or through temps
    used_by: tuple[str, ...]  # temps only: outputs that need it, directly or through other temps


def program_dependencies(program: IRMultiProgram) -> list[ValueDeps]:
    """Dependencies of every temp, then every output, in program order."""
    temp_exprs = {temp.name: temp.expr for temp in program.temps}
    needs = {output.name: reachable_temps([output.expr], temp_exprs) for output in program.outputs}

    def deps(name: str, kind: str, expr: IRExpr, used_by: tuple[str, ...]) -> ValueDeps:
        names = _collect_names(expr)
        all_inputs = set(_collect_vars(expr))
        for temp in reachable_temps([expr], temp_exprs):
            all_inputs |= _collect_vars(temp_exprs[temp])
        return ValueDeps(
            name=name,
            kind=kind,
            inputs=tuple(sorted(_collect_vars(expr))),
            temps=tuple(temp for temp in temp_exprs if temp in names),
            all_inputs=tuple(sorted(all_inputs)),
            used_by=used_by,
        )

    result = [
        deps(temp.name, "temp", temp.expr, tuple(out for out, needed in needs.items() if temp.name in needed))
        for temp in program.temps
    ]
    result += [deps(output.name, "output", output.expr, ()) for output in program.outputs]
    return result


def analyze_source(source: str) -> str:
    multi = is_multi_output(source)
    if multi:
        fused = lower_program(source)
        program = eliminate_dead_temps(fused)
        live = {temp.name for temp in program.temps}
        dead = [temp.name for temp in fused.temps if temp.name not in live]
    else:
        program = build_multi_program([("out", expr_to_ir(parse_expression(source)))], [])
        dead = []

    # Temps and outputs both, so work the kernel does once is counted once.
    counts = _OpCounts()
    for item in program.temps + program.outputs:
        _count_ops(item.expr, counts)
    max_depth = max(_depth(output.expr) for output in program.outputs)

    lines = [
        f"mode={'multi-output' if multi else 'single-output'}",
        f"outputs={len(program.outputs)}",
        f"shared_temps={len(program.temps)}",
        f"dead_temps_removed={len(dead)}" + (f" ({', '.join(dead)})" if dead else ""),
        f"max_depth={max_depth}",
        f"binops={dict(counts.binops)}",
        f"funcs={dict(counts.funcs)}",
        f"compares={dict(counts.compares)}",
        f"selects={counts.selects}",
    ]
    if multi:
        if program.temps:
            lines.append("temps:")
            lines.extend(f"  {temp.name}: {_brief(temp.expr)}" for temp in program.temps)
        lines.append("outputs:")
        lines.extend(f"  {output.name}: {_brief(output.expr)}" for output in program.outputs)
    else:
        lines.append(f"expr: {_brief(program.outputs[0].expr)}")
    lines.append("dependencies:")
    lines.extend(_format_deps(dep) for dep in program_dependencies(program))
    return "\n".join(lines)


def _format_deps(dep: ValueDeps) -> str:
    """e.g. "out2 <- _t0, x  [inputs: x, y]" or "_t0 <- x, y  [used by: out0, out2]"."""
    reads = ", ".join(dep.temps + dep.inputs) or "(constants only)"
    line = f"  {dep.name} <- {reads}"
    if dep.temps:
        line += f"  [inputs: {', '.join(dep.all_inputs) or 'none'}]"
    if dep.kind == "temp":
        line += f"  [used by: {', '.join(dep.used_by) or 'none'}]"
    return line


@dataclass
class _OpCounts:
    binops: Counter[str] = field(default_factory=Counter)
    funcs: Counter[str] = field(default_factory=Counter)
    compares: Counter[str] = field(default_factory=Counter)
    selects: int = 0


def _count_ops(expr: IRExpr, counts: _OpCounts) -> None:
    match expr:
        case IRBinOp(op=op, left=left, right=right):
            counts.binops[op] += 1
            _count_ops(left, counts)
            _count_ops(right, counts)
        case IRCompare(op=op, left=left, right=right):
            counts.compares[op] += 1
            _count_ops(left, counts)
            _count_ops(right, counts)
        case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
            counts.selects += 1
            _count_ops(cond, counts)
            _count_ops(when_true, counts)
            _count_ops(when_false, counts)
        case IRUnaryOp(operand=operand):
            _count_ops(operand, counts)
        case IRCall(func=func, args=args):
            counts.funcs[func] += 1
            for arg in args:
                _count_ops(arg, counts)
        case IRReduce(op=op, arg=arg):
            counts.funcs[f"{op}(reduce)"] += 1
            _count_ops(arg, counts)
        case _:
            return


def _brief(expr: IRExpr) -> str:
    match expr:
        case IRVar(name=name):
            return name
        case IRConst(value=value):
            return str(value)
        case IRBinOp(op=op, left=left, right=right) | IRCompare(op=op, left=left, right=right):
            return f"({_brief(left)} {op} {_brief(right)})"
        case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
            return f"where({_brief(cond)}, {_brief(when_true)}, {_brief(when_false)})"
        case IRUnaryOp(op=op, operand=operand):
            return f"({op}{_brief(operand)})"
        case IRCall(func=func, args=args):
            return f"{func}({', '.join(_brief(arg) for arg in args)})"
        case IRReduce(op=op, arg=arg):
            return f"{op}({_brief(arg)})"
