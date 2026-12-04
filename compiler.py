"""End-to-end compiler: expression → AST → IR → Triton kernel."""

from fusion import eliminate_dead_temps, fuse_outputs
from ir import IRMultiProgram, IRProgram, IRReduce, ast_to_ir, build_multi_program, expr_to_ir
from kernel_gen import generate_kernel, generate_multi_kernel
from parser import parse_expression, parse_program, split_program


class CompileError(Exception):
    pass


def compile_expression(source: str) -> tuple[str, IRProgram]:
    tree = parse_expression(source)
    program = ast_to_ir(tree)
    code = generate_kernel(program)
    return code, program


def compile_program(source: str) -> tuple[str, IRMultiProgram]:
    program = eliminate_dead_temps(lower_program(source))
    code = generate_multi_kernel(program)
    return code, program


def lower_program(source: str) -> IRMultiProgram:
    """Parse, lower and fuse a multi-output program, before dead-temp elimination."""
    assignments = parse_program(source)
    lowered: list[tuple[str, object]] = []
    for name, expr_source in assignments:
        tree = parse_expression(expr_source)
        lowered.append((name, expr_to_ir(tree)))

    expr_assignments = [(name, expr) for name, expr in lowered]
    temps, fused = fuse_outputs(expr_assignments)
    return build_multi_program(fused, temps)


def output_reduction(source: str) -> str | None:
    output = ast_to_ir(parse_expression(source)).output
    return output.op if isinstance(output, IRReduce) else None


def is_multi_output(source: str) -> bool:
    chunks = split_program(source)
    if len(chunks) > 1:
        return True
    if len(chunks) == 1 and "=" in chunks[0]:
        return parse_program(source)[0][0] != "out"
    return False
