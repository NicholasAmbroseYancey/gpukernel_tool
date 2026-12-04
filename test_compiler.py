"""Unit tests for the Level 2 compiler pipeline (no GPU required)."""

import ast
import unittest

from compiler import compile_expression, compile_program, is_multi_output
from evaluator import evaluate_ast, evaluate_ir
from ir import IRBinOp, IRCall, IRCompare, IRConst, IRReduce, IRSelect, IRVar, ast_to_ir
from kernel_gen import emit_triton, generate_kernel
from parser import ParseError, parse_expression, parse_program

import torch


class TestParser(unittest.TestCase):
    def test_simple_mul(self):
        tree = parse_expression("x * y")
        self.assertIsInstance(tree.body, ast.BinOp)

    def test_function_call(self):
        tree = parse_expression("x * y + sin(x)")
        self.assertIsInstance(tree.body, ast.BinOp)

    def test_ln_alias_parsed(self):
        tree = parse_expression("ln(x) + y")
        self.assertEqual(tree.body.left.func.id, "log")

    def test_out_assignment_is_single_output(self):
        self.assertEqual(ast.dump(parse_expression("out = x * y")), ast.dump(parse_expression("x * y")))
        self.assertEqual(parse_program("out = x * y"), [("out", "x * y")])

    def test_program_can_mix_semicolons_and_newlines(self):
        source = "out0 = x; out1 = y\nout2 = x + y"
        self.assertEqual([name for name, _ in parse_program(source)], ["out0", "out1", "out2"])
        _, program = compile_program(source)
        self.assertEqual(len(program.outputs), 3)

    def test_rejects_unknown_var(self):
        with self.assertRaises(ParseError):
            parse_expression("z + 1")

    def test_rejects_unknown_func(self):
        with self.assertRaises(ParseError):
            parse_expression("foobar(x)")

    def test_multi_arg_call_parsed(self):
        tree = parse_expression("max(x, y)")
        self.assertEqual(len(tree.body.args), 2)

    def test_rejects_wrong_arity(self):
        for source in ["atan2(x)", "sin(x, y)", "min(x, y, 1)"]:
            with self.subTest(source=source), self.assertRaises(ParseError):
                parse_expression(source)

    def test_validates_every_argument(self):
        with self.assertRaises(ParseError):
            parse_expression("max(x, z)")

    def test_duplicate_output_names_rejected(self):
        with self.assertRaises(ParseError):
            parse_program("out0 = x; out0 = y")

    def test_auto_names_skip_explicit_names(self):
        self.assertEqual(parse_program("x; out0 = y"), [("out1", "x"), ("out0", "y")])

    def test_reduction_must_be_whole_output(self):
        for source in ["sum(x) + 1", "sin(max(x))", "sum(sum(x))", "sum(x, y)"]:
            with self.subTest(source=source), self.assertRaises(ParseError):
                parse_expression(source)

    def test_comparisons_parse(self):
        for source in ["x > y", "x >= y", "x < y", "x <= 0", "x == y", "x != y", "x * 2 > y + 1"]:
            with self.subTest(source=source):
                self.assertIsInstance(parse_expression(source).body, ast.Compare)

    def test_rejects_chained_comparison(self):
        with self.assertRaises(ParseError):
            parse_expression("x < y < 1")

    def test_comparison_must_be_whole_output(self):
        # A comparison is a boolean mask; mixing it into arithmetic is rejected.
        for source in ["(x > y) * 2", "sin(x > y)", "(x > y) > 0", "sum(x > y)", "x + (y == 0)"]:
            with self.subTest(source=source), self.assertRaises(ParseError):
                parse_expression(source)

    def test_equality_is_not_an_assignment(self):
        self.assertEqual(parse_program("x == y"), [("out", "x == y")])
        self.assertFalse(is_multi_output("x == y"))
        self.assertEqual(parse_program("out0 = x == y; out1 = x"), [("out0", "x == y"), ("out1", "x")])

    def test_where_parses(self):
        for source in [
            "where(x > y, x, y)",
            "where(x > 0, x, 0)",
            "where(x <= y, sin(x), cos(y))",
            "where(x > 0, where(y > 0, x, y), 0) + 1",
            "sum(where(x > 0, x, 0))",
        ]:
            with self.subTest(source=source):
                parse_expression(source)

    def test_where_validation(self):
        for source in [
            "where(x, x, y)",            # condition must be a comparison
            "where(sin(x), x, y)",
            "where(x > y, x)",           # exactly three arguments
            "where(x > y, x, y, 1)",
            "where(x > y, x > 0, y)",    # branches are numbers, not masks
            "where(x < y < 1, x, y)",    # chained condition
            "where(x > z, x, y)",        # condition operands are validated
        ]:
            with self.subTest(source=source), self.assertRaises(ParseError):
                parse_expression(source)


class TestIR(unittest.TestCase):
    def test_lowering(self):
        program = ast_to_ir(parse_expression("x * y + sin(x)"))
        self.assertEqual(program.inputs, frozenset({"x", "y"}))
        self.assertIsInstance(program.output, IRBinOp)
        self.assertIsInstance(program.output.right, IRCall)

    def test_single_arg_max_lowers_to_reduction(self):
        program = ast_to_ir(parse_expression("max(x * y)"))
        self.assertEqual(program.output, IRReduce("max", IRBinOp("*", IRVar("x"), IRVar("y"))))
        self.assertIsInstance(ast_to_ir(parse_expression("max(x, y)")).output, IRCall)

    def test_nested_expression(self):
        program = ast_to_ir(parse_expression("(x + y) * (x - y)"))
        self.assertEqual(program.inputs, frozenset({"x", "y"}))

    def test_comparison_lowers_to_compare_node(self):
        program = ast_to_ir(parse_expression("x * 2 > y + 1"))
        expected = IRCompare(
            ">",
            IRBinOp("*", IRVar("x"), IRConst(2.0)),
            IRBinOp("+", IRVar("y"), IRConst(1.0)),
        )
        self.assertEqual(program.output, expected)
        self.assertEqual(program.inputs, frozenset({"x", "y"}))
        self.assertEqual(ast_to_ir(parse_expression("x <= 0")).output, IRCompare("<=", IRVar("x"), IRConst(0.0)))

    def test_where_lowers_to_select_node(self):
        program = ast_to_ir(parse_expression("where(x > y, x, y)"))
        self.assertEqual(program.output, IRSelect(IRCompare(">", IRVar("x"), IRVar("y")), IRVar("x"), IRVar("y")))
        self.assertEqual(program.inputs, frozenset({"x", "y"}))
        reduced = ast_to_ir(parse_expression("sum(where(x > 0, x, 0))")).output
        positive_part = IRSelect(IRCompare(">", IRVar("x"), IRConst(0.0)), IRVar("x"), IRConst(0.0))
        self.assertEqual(reduced, IRReduce("sum", positive_part))

    def test_where_inputs_include_condition_and_branches(self):
        self.assertEqual(ast_to_ir(parse_expression("where(y > 0, x, 1)")).inputs, frozenset({"x", "y"}))


class TestKernelGen(unittest.TestCase):
    def test_emits_triton_ops(self):
        _, program = compile_expression("exp(x) + log(y)")
        code = generate_kernel(program)
        self.assertIn("_gk_exp(x)", code)
        self.assertIn("tl.log(y)", code)
        self.assertIn("tl.load", code)
        self.assertIn("tl.store", code)

    def test_emit_triton_sin(self):
        expr = IRCall("sin", (IRVar("x"),))
        self.assertEqual(emit_triton(expr), "tl.sin(x)")

    def test_small_integer_powers_expand_to_multiplication(self):
        self.assertEqual(emit_triton(ast_to_ir(parse_expression("x ** 3")).output), "(x * x * x)")
        self.assertEqual(emit_triton(ast_to_ir(parse_expression("x ** -2")).output), "(1.0 / (x * x))")
        self.assertEqual(emit_triton(ast_to_ir(parse_expression("x ** 0")).output), "1.0")

    def test_half_powers_use_sqrt(self):
        self.assertEqual(emit_triton(ast_to_ir(parse_expression("x ** 0.5")).output), "tl.sqrt(x)")
        self.assertEqual(emit_triton(ast_to_ir(parse_expression("x ** -0.5")).output), "tl.rsqrt(x)")

    def test_general_power_includes_helper(self):
        code, _ = compile_expression("x ** y")
        self.assertIn("out = _gk_pow(x, y)", code)
        self.assertIn("def _gk_pow(b, e):", code)
        self.assertNotIn("tl.math.pow", code)

    def test_helpers_only_included_when_called(self):
        code, _ = compile_expression("x * y")
        self.assertNotIn("_gk_", code)

    def test_inverse_trig_includes_dependent_helpers(self):
        code, _ = compile_expression("asin(x) + atan2(y, x)")
        for helper in ["_gk_atan(v)", "_gk_atan2(y, x)", "_gk_asin(v)"]:
            self.assertEqual(code.count(f"def {helper}:"), 1, helper)
        self.assertLess(code.index("def _gk_atan("), code.index("def _gk_atan2("))
        self.assertNotIn("_gk_acos", code)

    def test_arc_aliases(self):
        tree = parse_expression("arcsin(x) + arctan2(y, x)")
        self.assertEqual(tree.body.left.func.id, "asin")
        self.assertEqual(tree.body.right.func.id, "atan2")

    def test_reduction_uses_atomic_instead_of_store(self):
        code, _ = compile_expression("sum(x * y)")
        self.assertIn("out = (x * y)", code)
        self.assertIn("tl.atomic_add(out_ptr, tl.sum(tl.where(mask, out, 0.0), axis=0))", code)
        self.assertNotIn("tl.store", code)
        code, _ = compile_expression("min(x)")
        self.assertIn('tl.atomic_min(out_ptr, tl.min(tl.where(mask, out, float("inf")), axis=0))', code)

    def test_multi_output_mixes_store_and_reduction(self):
        code, _ = compile_program("out0 = x * y; out1 = max(x * y)")
        self.assertIn("tl.store(out0_ptr + offsets, out0, mask=mask)", code)
        self.assertIn("tl.atomic_max(out1_ptr, tl.max(", code)

    def test_emit_triton_multi_arg(self):
        expr = IRCall("max", (IRVar("x"), IRConst(1.0)))
        self.assertEqual(emit_triton(expr), "tl.maximum(x, 1.0, propagate_nan=tl.PropagateNan.ALL)")

    def test_constants_are_float_literals(self):
        # Triton types `2` as int32, which tl.log2/tl.floor/tl.sqrt reject.
        self.assertEqual(emit_triton(IRConst(2.0)), "2.0")
        self.assertEqual(emit_triton(IRConst(float("inf"))), 'float("inf")')

    def test_constants_are_rounded_to_float32(self):
        # The reference computes in float32: 1e20 is 1.0000000200408773e+20 and
        # 1e39 is inf. Triton would compute in float64 with an unrounded 1e39.
        self.assertEqual(emit_triton(IRConst(1e20)), "1.0000000200408773e+20")
        self.assertEqual(emit_triton(IRConst(1e39)), 'float("inf")')
        self.assertEqual(emit_triton(IRConst(-1e39)), 'float("-inf")')

    def test_constant_subexpressions_are_folded(self):
        # Triton would evaluate these in Python and raise ZeroDivisionError.
        self.assertEqual(_compile_out("atan2(1, 0)"), "out = 1.5707963705062866")
        self.assertEqual(_compile_out("x + 0 ** -1"), 'out = (x + float("inf"))')
        self.assertEqual(_compile_out("sqrt(-1) * x"), 'out = (float("nan") * x)')
        self.assertEqual(_compile_out("x ** (1 / 2)"), "out = tl.sqrt(x)")

    def test_unary_ops_keep_the_sign_of_zero(self):
        # Triton has no unary + on tensors, and computes -v as 0 - v.
        self.assertEqual(_compile_out("+x"), "out = x")
        self.assertEqual(_compile_out("-x"), "out = (x * -1.0)")
        self.assertEqual(_compile_out("-2 * x"), "out = (-2.0 * x)")

    def test_huge_integer_is_a_parse_error(self):
        with self.assertRaisesRegex(ParseError, "too large"):
            parse_expression("x * 1" + "0" * 400)

    def test_emit_comparisons(self):
        for source, expected in [
            ("x > y", "(x > y)"),
            ("x <= 0", "(x <= 0.0)"),
            ("x != y", "(x != y)"),
            ("x * 2 > y + 1", "((x * 2.0) > (y + 1.0))"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(emit_triton(ast_to_ir(parse_expression(source)).output), expected)

    def test_comparison_kernel_stores_mask(self):
        code, _ = compile_expression("x >= y")
        self.assertIn("out = (x >= y)", code)
        self.assertIn("tl.store(out_ptr + offsets, out, mask=mask)", code)

    def test_emit_where(self):
        for source, expected in [
            ("where(x > y, x, y)", "tl.where((x > y), x, y)"),
            ("where(x > 0, x, 0)", "tl.where((x > 0.0), x, 0.0)"),
            ("where(x <= y, sin(x), cos(y))", "tl.where((x <= y), tl.sin(x), tl.cos(y))"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(emit_triton(ast_to_ir(parse_expression(source)).output), expected)


def _compile_out(source):
    code, _ = compile_expression(source)
    return next(line.strip() for line in code.splitlines() if line.strip().startswith("out ="))


class TestEvaluator(unittest.TestCase):
    def test_matches_pytorch(self):
        x = torch.randn(128)
        y = torch.randn(128)
        tree = parse_expression("x * y + sin(x)")
        program = ast_to_ir(tree)
        ref = evaluate_ir(program, {"x": x, "y": y})
        expected = x * y + torch.sin(x)
        self.assertTrue(torch.allclose(ref, expected))

    def test_fused_expression(self):
        x = torch.randn(64)
        y = torch.randn(64)
        tree = parse_expression("(x + y) * (x - y)")
        ref = evaluate_ast(tree, {"x": x, "y": y})
        expected = (x + y) * (x - y)
        self.assertTrue(torch.allclose(ref, expected))

    def test_multi_arg_matches_pytorch(self):
        x = torch.randn(64)
        y = torch.randn(64)
        ref = evaluate_ast(parse_expression("max(x, y) - min(x, 0)"), {"x": x, "y": y})
        expected = torch.maximum(x, y) - torch.minimum(x, torch.zeros_like(x))
        self.assertTrue(torch.allclose(ref, expected))


    def test_reductions_match_pytorch(self):
        x = torch.randn(64)
        y = torch.randn(64)
        for source, expected in [
            ("sum(x * y)", torch.sum(x * y)),
            ("max(x - y)", torch.max(x - y)),
            ("min(sin(x))", torch.min(torch.sin(x))),
        ]:
            with self.subTest(source=source):
                ref = evaluate_ast(parse_expression(source), {"x": x, "y": y})
                self.assertEqual(ref.shape, (1,))
                self.assertTrue(torch.allclose(ref, expected.reshape(1)))

    def test_comparisons_evaluate_to_float_mask(self):
        x = torch.tensor([1.0, 2.0, float("nan"), 0.0, -0.0])
        y = torch.tensor([1.0, 3.0, float("nan"), -0.0, 1.0])
        for source, expected in [
            ("x > y", x > y),
            ("x >= y", x >= y),
            ("x < y", x < y),
            ("x <= y", x <= y),
            ("x == y", x == y),
            ("x != y", x != y),
            ("x * 2 > y + 1", x * 2 > y + 1),
        ]:
            with self.subTest(source=source):
                ref = evaluate_ast(parse_expression(source), {"x": x, "y": y})
                # Output buffers are float, so the reference is 1.0 / 0.0, not bool.
                self.assertEqual(ref.dtype, x.dtype)
                self.assertTrue(torch.equal(ref, expected.to(x.dtype)))

    def test_where_matches_torch_where(self):
        x = torch.randn(256)
        y = torch.randn(256)
        zero = torch.zeros_like(x)
        for source, expected in [
            ("where(x > y, x, y)", torch.where(x > y, x, y)),
            ("where(x > 0, x, 0)", torch.where(x > 0, x, zero)),
            ("where(x <= y, sin(x), cos(y))", torch.where(x <= y, torch.sin(x), torch.cos(y))),
            ("where(x <= 0, -x, x)", torch.abs(x)),
            ("sum(where(x > 0, x, 0))", torch.relu(x).sum().reshape(1)),
        ]:
            with self.subTest(source=source):
                ref = evaluate_ast(parse_expression(source), {"x": x, "y": y})
                self.assertTrue(torch.allclose(ref, expected))

    def test_where_discards_nan_from_unselected_branch(self):
        x = torch.tensor([-1.0, 0.0, 4.0])
        ref = evaluate_ast(parse_expression("where(x > 0, log(x), 0)"), {"x": x, "y": x})
        self.assertTrue(torch.allclose(ref, torch.tensor([0.0, 0.0, float(torch.log(torch.tensor(4.0)))])))


class TestCompiler(unittest.TestCase):
    def test_end_to_end_codegen(self):
        code, program = compile_expression("x * y - 2")
        self.assertIn("((x * y) - 2.0)", code)
        self.assertEqual(program.inputs, frozenset({"x", "y"}))


if __name__ == "__main__":
    unittest.main()
