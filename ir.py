"""Structured IR and AST → IR lowering."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ops import ALLOWED_VARS, BINOP_MAP, COMPARE_MAP, SELECT_FUNC, UNARYOP_MAP, is_reduction_call


@dataclass(frozen=True)
class IRVar:
    name: str


@dataclass(frozen=True)
class IRConst:
    value: float


@dataclass(frozen=True)
class IRBinOp:
    op: str
    left: IRExpr
    right: IRExpr


@dataclass(frozen=True)
class IRCompare:
    """Elementwise comparison. Its value is a boolean mask, not a number:
    the parser only allows it as a whole output or a where() condition."""

    op: str
    left: IRExpr
    right: IRExpr


@dataclass(frozen=True)
class IRSelect:
    """where(cond, when_true, when_false), elementwise. Both branches are
    computed for every element (as in tl.where / torch.where); cond picks one."""

    cond: IRExpr
    when_true: IRExpr
    when_false: IRExpr


@dataclass(frozen=True)
class IRUnaryOp:
    op: str
    operand: IRExpr


@dataclass(frozen=True)
class IRCall:
    func: str
    args: tuple[IRExpr, ...]


@dataclass(frozen=True)
class IRReduce:
    op: str
    arg: IRExpr


IRExpr = IRVar | IRConst | IRBinOp | IRCompare | IRSelect | IRUnaryOp | IRCall | IRReduce


@dataclass(frozen=True)
class IRAssignment:
    name: str
    expr: IRExpr


@dataclass(frozen=True)
class IRProgram:
    output: IRExpr
    inputs: frozenset[str]


@dataclass(frozen=True)
class IRMultiProgram:
    outputs: tuple[IRAssignment, ...]
    temps: tuple[IRAssignment, ...]
    inputs: frozenset[str]


def expr_to_ir(tree: ast.Expression) -> IRExpr:
    return _lower(tree.body)


def ast_to_ir(tree: ast.Expression) -> IRProgram:
    output = expr_to_ir(tree)
    inputs = _collect_vars(output)
    return IRProgram(output=output, inputs=frozenset(inputs))


def build_multi_program(
    assignments: list[tuple[str, IRExpr]],
    temps: list[tuple[str, IRExpr]],
) -> IRMultiProgram:
    outputs = tuple(IRAssignment(name, expr) for name, expr in assignments)
    temp_nodes = tuple(IRAssignment(name, expr) for name, expr in temps)
    inputs: set[str] = set()
    for assignment in outputs:
        inputs |= _collect_vars(assignment.expr)
    for assignment in temp_nodes:
        inputs |= _collect_vars(assignment.expr)
    return IRMultiProgram(outputs=outputs, temps=temp_nodes, inputs=frozenset(inputs))


def _lower(node: ast.AST) -> IRExpr:
    if isinstance(node, ast.Name):
        return IRVar(node.id)

    if isinstance(node, ast.Constant):
        return IRConst(float(node.value))

    if isinstance(node, ast.BinOp):
        op = BINOP_MAP[type(node.op).__name__]
        return IRBinOp(op, _lower(node.left), _lower(node.right))

    if isinstance(node, ast.Compare):
        op = COMPARE_MAP[type(node.ops[0]).__name__]
        return IRCompare(op, _lower(node.left), _lower(node.comparators[0]))

    if isinstance(node, ast.UnaryOp):
        op = UNARYOP_MAP[type(node.op).__name__]
        return IRUnaryOp(op, _lower(node.operand))

    if isinstance(node, ast.Call):
        func = node.func.id
        if func == SELECT_FUNC:
            cond, when_true, when_false = (_lower(arg) for arg in node.args)
            return IRSelect(cond, when_true, when_false)
        if is_reduction_call(func, len(node.args)):
            return IRReduce(func, _lower(node.args[0]))
        args = tuple(_lower(arg) for arg in node.args)
        return IRCall(func, args)

    raise ValueError(f"Cannot lower AST node: {type(node).__name__}")


def _collect_vars(expr: IRExpr) -> set[str]:
    """Input variables (x, y) the expression reads directly."""
    return _collect_names(expr) & ALLOWED_VARS


def _collect_names(expr: IRExpr) -> set[str]:
    """Every name the expression reads directly: inputs and temps (_t0, ...)."""
    match expr:
        case IRVar(name=name):
            return {name}
        case IRConst():
            return set()
        case IRBinOp(left=left, right=right) | IRCompare(left=left, right=right):
            return _collect_names(left) | _collect_names(right)
        case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
            return _collect_names(cond) | _collect_names(when_true) | _collect_names(when_false)
        case IRUnaryOp(operand=operand):
            return _collect_names(operand)
        case IRCall(args=args):
            result: set[str] = set()
            for arg in args:
                result |= _collect_names(arg)
            return result
        case IRReduce(arg=arg):
            return _collect_names(arg)


def reachable_temps(roots: Iterable[IRExpr], temps: Mapping[str, IRExpr]) -> set[str]:
    """Names of the temps the roots need, directly or through other temps."""
    reached: set[str] = set()
    pending = [name for root in roots for name in _collect_names(root) if name in temps]
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        pending.extend(dep for dep in _collect_names(temps[name]) if dep in temps)
    return reached


def _depth(expr: IRExpr) -> int:
    match expr:
        case IRVar() | IRConst():
            return 0
        case IRBinOp(left=left, right=right) | IRCompare(left=left, right=right):
            return 1 + max(_depth(left), _depth(right))
        case IRSelect(cond=cond, when_true=when_true, when_false=when_false):
            return 1 + max(_depth(cond), _depth(when_true), _depth(when_false))
        case IRUnaryOp(operand=operand):
            return 1 + _depth(operand)
        case IRCall(args=args):
            return 1 + max((_depth(arg) for arg in args), default=0)
        case IRReduce(arg=arg):
            return 1 + _depth(arg)
