"""Self-correcting compiler loop: compile → lint → run → LLM fix → retry."""

from __future__ import annotations

import ast
import re
from dataclasses import replace

from compiler import compile_expression, compile_program, is_multi_output, output_reduction
from feedback import FailureFeedback
from kernel_gen import generate_kernel_from_expr
from kernel_lint import extract_output_expr
from kernel_writer import clean_output, save_kernel_source
from ollama_client import OllamaError, generate
from parser import ParseError, parse_expression
from prompt_builder import fix_prompt
from run_kernel import RunResult, build_feedback, lint_code, run
from triton_helpers import HELPERS


class PipelineResult:
    __slots__ = ("success", "expression", "kernel_code", "attempts", "last_feedback", "multi")

    def __init__(
        self,
        success: bool,
        expression: str,
        kernel_code: str,
        attempts: int,
        last_feedback: FailureFeedback | None = None,
        multi: bool = False,
    ):
        self.success = success
        self.expression = expression
        self.kernel_code = kernel_code
        self.attempts = attempts
        self.last_feedback = last_feedback
        self.multi = multi


def parse_llm_fix(response: str) -> tuple[str, str]:
    text = clean_output(response).strip()
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line.upper().startswith("TRITON:"):
        return "triton", first_line.split(":", 1)[1].strip()
    return "math", first_line


def compile_from_source(source: str) -> tuple[str, str]:
    if is_multi_output(source):
        code, _ = compile_program(source)
        return source, code
    code, _ = compile_expression(source)
    return source, code


def compile_from_triton_expr(triton_expr: str, expression: str) -> tuple[str, str]:
    if is_multi_output(expression):
        raise ValueError("Triton expression override is not supported for multi-output programs")
    if re.search(r"[;\n]|import |def |@", triton_expr):
        raise ValueError("Triton fix must be a single expression")
    _check_triton_expr(triton_expr)
    return expression, generate_kernel_from_expr(triton_expr, reduce=output_reduction(expression))


_TRITON_FIX_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Call, ast.keyword,
    ast.operator, ast.unaryop, ast.cmpop, ast.boolop, ast.expr_context,
)


def _check_triton_expr(triton_expr: str) -> None:
    """Allow only arithmetic on x and y with tl.* and _gk_* calls.

    Under TRITON_INTERPRET=1 the kernel body runs as plain Python, so a
    blocklist isn't enough: open(...) or tl.core.builtins would run on the host.
    """
    try:
        tree = ast.parse(triton_expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Triton fix must be a single expression: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            ok = node.id in {"x", "y", "tl"} or node.id in HELPERS
        elif isinstance(node, ast.Attribute):
            # tl.sin, and tl.PropagateNan.ALL for propagate_nan=...
            ok = not node.attr.startswith("_") and (
                _is_name(node.value, "tl")
                or isinstance(node.value, ast.Attribute)
                and node.value.attr == "PropagateNan"
                and _is_name(node.value.value, "tl")
            )
        elif isinstance(node, ast.Constant):
            ok = isinstance(node.value, (int, float))
        else:
            ok = isinstance(node, _TRITON_FIX_NODES)
        if not ok:
            raise ValueError(f"Triton fix may only use x, y, numbers and tl.* calls, got {ast.unparse(node)!r}")


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def build_kernel(expression: str, triton_expr: str | None = None) -> tuple[str, str]:
    if triton_expr is None:
        return compile_from_source(expression)
    return compile_from_triton_expr(triton_expr, expression)


def execute_attempt(
    expression: str,
    kernel_code: str,
    *,
    dtype: str = "float32",
    size_sweep: bool = False,
    isolated: bool = False,
) -> tuple[bool, FailureFeedback | None]:
    """Lint, run and verify one kernel. isolated=True (for kernels the LLM
    shaped) runs it in a child process with time and memory limits."""
    lint_result = lint_code(kernel_code)
    if lint_result is not None:
        return False, build_feedback(expression, kernel_code, lint_result)

    save_kernel_source(kernel_code)
    run_result = _run_kernel(expression, kernel_code, dtype=dtype, isolated=isolated)
    if not run_result.success:
        return False, build_feedback(expression, kernel_code, run_result)
    if size_sweep:
        from benchmark import verify_size_sweep

        failed = verify_size_sweep(expression, dtype=dtype, isolated=isolated)
        if failed:
            return False, FailureFeedback(
                stage="verify",
                message=f"Output mismatch with PyTorch reference at n = {', '.join(f'{n:,}' for n in failed)}",
                expression=expression,
                kernel_code=kernel_code,
                output_expr=extract_output_expr(kernel_code),
            )
    return True, None


def _run_kernel(expression: str, kernel_code: str, *, dtype: str, isolated: bool) -> RunResult:
    from sandbox import isolation_enabled, run_isolated

    if not (isolated and isolation_enabled()):
        return run(expression, kernel_code=kernel_code, dtype=dtype)
    result = run_isolated(run, expression, kernel_code=kernel_code, dtype=dtype)
    if result.ok:
        return result.value
    return RunResult(
        success=False,
        stage="runtime",
        message=f"kernel {result.failure} in the sandbox: {result.message}",
        exception_type=result.failure,
    )


def run_pipeline(
    source: str,
    *,
    max_attempts: int = 3,
    use_llm: bool = True,
    dtype: str = "float32",
    size_sweep: bool = False,
) -> PipelineResult:
    """Compile and verify source, asking the LLM to fix failures.

    The kernel is checked at n = 1,024 in `dtype`; with size_sweep it must
    also match at every size in config.VERIFY_SIZES before it counts."""
    try:
        multi = is_multi_output(source)
    except ParseError:
        multi = False  # Reported as a compile failure by the first attempt.
    if multi:
        use_llm = False

    current_expression = source.strip()
    triton_override: str | None = None
    kernel_code = ""
    last_feedback: FailureFeedback | None = None
    # False after the LLM's reply was rejected: nothing new to build, so the
    # next attempt goes straight back to the LLM.
    needs_build = True

    for attempt in range(1, max_attempts + 1):
        if needs_build:
            try:
                current_expression, kernel_code = build_kernel(current_expression, triton_override)
            except (ParseError, ValueError) as e:
                last_feedback = FailureFeedback(
                    stage="compile",
                    message=str(e),
                    expression=current_expression,
                    kernel_code=kernel_code,
                    output_expr=triton_override,
                )
            else:
                target = _verification_target(source, current_expression)
                # Attempt 1 is the compiler's own kernel; later ones follow an LLM fix.
                ok, last_feedback = execute_attempt(
                    target, kernel_code, dtype=dtype, size_sweep=size_sweep, isolated=attempt > 1
                )
                if ok:
                    return PipelineResult(
                        success=True,
                        expression=current_expression,
                        kernel_code=kernel_code,
                        attempts=attempt,
                        multi=multi,
                    )
                print(f"Attempt {attempt} failed: {last_feedback.brief()}")
            triton_override = None

        needs_build = True
        if not use_llm or attempt == max_attempts:
            break

        try:
            current_expression, triton_override = _llm_fix(last_feedback)
        except OllamaError as e:
            print(f"LLM unavailable, stopping: {e}")
            break
        except (ParseError, ValueError) as e:
            # The LLM must be treated as adversarial input: a chatty or
            # malformed reply costs an attempt but never crashes the loop.
            print(f"LLM fix rejected: {e}")
            last_feedback = replace(
                last_feedback,
                message=f"{last_feedback.message}\nprevious_fix_rejected: {e}",
            )
            needs_build = False

    return PipelineResult(
        success=False,
        expression=current_expression,
        kernel_code=kernel_code,
        attempts=max_attempts,
        last_feedback=last_feedback,
        multi=multi,
    )


def _verification_target(source: str, current_expression: str) -> str:
    """The expression a kernel is checked against.

    That is the user's source, so an LLM "fix" that changes the math (e.g.
    x * y + 1 -> x * y) fails verification. Only when the source itself
    can't be parsed (the LLM is translating it) is the rewrite the target.
    """
    try:
        if not is_multi_output(source):
            parse_expression(source)
    except ParseError:
        return current_expression
    return source.strip()


def _llm_fix(feedback: FailureFeedback) -> tuple[str, str | None]:
    """Ask the LLM for a fix.

    Raises OllamaError if the LLM is unreachable, and ParseError/ValueError
    if its reply is not a usable fix.
    """
    response = generate(fix_prompt(feedback))
    kind, value = parse_llm_fix(response)
    print(f"LLM fix ({kind}): {value}")

    if kind == "triton":
        if not value:
            raise ValueError("empty TRITON: fix")
        return feedback.expression, value

    try:
        parse_expression(value)
    except ParseError as e:
        raise ParseError(f"reply {value!r} is not a valid expression: {e}") from e
    return value, None
