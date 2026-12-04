"""Parse expression strings into validated Python AST."""

from __future__ import annotations

import ast
import re

from ops import (
    ALL_FUNC_NAMES,
    ALLOWED_VARS,
    BINOP_MAP,
    COMPARE_MAP,
    FUNC_ARITY,
    REDUCTIONS,
    SELECT_FUNC,
    UNARYOP_MAP,
    is_allowed_func,
    is_reduction_call,
    normalize_func,
)
from rewrite import preprocess_source, rewrite_ast


class ParseError(Exception):
    pass


def parse_expression(source: str, *, rewrite: bool = True) -> ast.Expression:
    source = preprocess_source(source)
    if not source:
        raise ParseError("Empty expression")

    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as e:
        raise ParseError(f"Syntax error: {e}") from e

    if rewrite:
        tree = rewrite_ast(tree)
    _validate_node(tree.body, top_level=True)
    return tree


# "name = expr", but not "x == y": `(?!=)` stops `==` from reading as an assignment.
_ASSIGN_PATTERN = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(?P<expr>.+)$")


def split_program(source: str) -> list[str]:
    """Statements of a program, separated by ';', newlines, or both."""
    return [part.strip() for part in re.split(r"[;\n]", source) if part.strip()]


def parse_program(source: str) -> list[tuple[str, str]]:
    """Parse multi-output program into named expression strings."""
    source = source.strip()
    if not source:
        raise ParseError("Empty program")

    chunks = split_program(source)
    if not chunks:
        raise ParseError("Empty program")

    matches = [_ASSIGN_PATTERN.match(chunk) for chunk in chunks]
    if len(chunks) == 1 and not matches[0]:
        return [("out", chunks[0])]

    assignments: list[tuple[str, str]] = []
    auto_idx = 0
    explicit_names = {match.group("name") for match in matches if match}

    for chunk, match in zip(chunks, matches):
        if match:
            name = match.group("name")
            expr = match.group("expr").strip()
        else:
            # Skip names the program assigns explicitly, e.g. "x; out0 = y".
            while f"out{auto_idx}" in explicit_names:
                auto_idx += 1
            name = f"out{auto_idx}"
            expr = chunk
            auto_idx += 1
        if any(existing == name for existing, _ in assignments):
            raise ParseError(f"Output {name!r} is assigned more than once")
        assignments.append((name, expr))

    if len(assignments) == 1 and assignments[0][0] == "out":
        return assignments

    for name, _ in assignments:
        if not re.fullmatch(r"out\d+", name):
            raise ParseError(f"Multi-output name must be outN, got {name!r}")

    return assignments


def _validate_node(node: ast.AST, *, top_level: bool = False) -> None:
    if isinstance(node, ast.Name):
        if node.id not in ALLOWED_VARS:
            raise ParseError(f"Unknown variable: {node.id!r} (allowed: {sorted(ALLOWED_VARS)})")
        return

    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ParseError(f"Unsupported constant type: {type(node.value).__name__}")
        try:
            float(node.value)
        except OverflowError:
            raise ParseError("Number is too large to be a float") from None
        return

    if isinstance(node, ast.BinOp):
        op_name = type(node.op).__name__
        if op_name not in BINOP_MAP:
            raise ParseError(f"Unsupported binary operator: {op_name}")
        _validate_node(node.left)
        _validate_node(node.right)
        return

    if isinstance(node, ast.Compare):
        if not top_level:
            raise ParseError(
                "A comparison must be a whole output or the condition of where(...), "
                "e.g. x > y or where(x > y, x, y)"
            )
        _validate_compare(node)
        return

    if isinstance(node, ast.UnaryOp):
        op_name = type(node.op).__name__
        if op_name not in UNARYOP_MAP:
            raise ParseError(f"Unsupported unary operator: {op_name}")
        _validate_node(node.operand)
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ParseError("Only simple function calls are supported (e.g. sin(x))")
        if node.func.id == SELECT_FUNC:
            _validate_select(node)
            return
        func = normalize_func(node.func.id)
        if not is_allowed_func(node.func.id) and func not in REDUCTIONS:
            raise ParseError(
                f"Unknown function: {node.func.id!r} "
                f"(allowed: {sorted(ALL_FUNC_NAMES)})"
            )
        node.func.id = func
        if node.keywords:
            raise ParseError("Keyword arguments are not supported")
        if is_reduction_call(func, len(node.args)):
            if not top_level:
                raise ParseError(f"{func}(...) must be the whole output, e.g. out = {func}(x * y)")
            _validate_node(node.args[0])
            return
        if func not in FUNC_ARITY:
            raise ParseError(f"{func}() expects exactly 1 argument")
        expected_arity = FUNC_ARITY[func]
        if len(node.args) != expected_arity:
            plural = "argument" if expected_arity == 1 else "arguments"
            raise ParseError(f"{func}() expects exactly {expected_arity} {plural}")
        for arg in node.args:
            _validate_node(arg)
        return

    raise ParseError(f"Unsupported expression node: {type(node).__name__}")


def _validate_compare(node: ast.Compare) -> None:
    """One comparison of two numeric operands, e.g. x * 2 > y + 1."""
    if len(node.ops) != 1:
        raise ParseError("Chained comparisons like x < y < z are not supported; use one comparison")
    op_name = type(node.ops[0]).__name__
    if op_name not in COMPARE_MAP:
        raise ParseError(f"Unsupported comparison: {op_name} (allowed: {', '.join(COMPARE_MAP.values())})")
    # Operands are numeric, so a nested comparison like (x > y) > 0 is rejected.
    _validate_node(node.left)
    _validate_node(node.comparators[0])


def _validate_select(node: ast.Call) -> None:
    """where(cond, when_true, when_false): cond is one comparison, branches are numbers."""
    if node.keywords:
        raise ParseError("Keyword arguments are not supported")
    if len(node.args) != 3:
        raise ParseError(
            f"{SELECT_FUNC}() expects exactly 3 arguments: {SELECT_FUNC}(condition, when_true, when_false)"
        )
    cond, when_true, when_false = node.args
    if not isinstance(cond, ast.Compare):
        raise ParseError(f"{SELECT_FUNC}() condition must be a comparison, e.g. {SELECT_FUNC}(x > y, x, y)")
    _validate_compare(cond)
    _validate_node(when_true)
    _validate_node(when_false)
