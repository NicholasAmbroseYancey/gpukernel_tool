"""Tests for Level 3 DSL rewriting and Level 5 multi-output fusion."""

import ast
import unittest

import torch

from compiler import compile_expression, compile_program, is_multi_output, lower_program
from evaluator import evaluate_multi
from fusion import eliminate_dead_temps, fuse_outputs
from ir import (
    IRBinOp,
    IRCall,
    IRCompare,
    IRConst,
    IRSelect,
    IRVar,
    ast_to_ir,
    build_multi_program,
    expr_to_ir,
    reachable_temps,
)
from kernel_gen import generate_multi_kernel
from parser import parse_expression
from rewrite import preprocess_source, rewrite_ast


class TestRewrite(unittest.TestCase):
    def test_ln_alias(self):
        tree = parse_expression("ln(x) + y")
        self.assertIsInstance(tree.body, ast.BinOp)
        self.assertIsInstance(tree.body.left, ast.Call)
        self.assertEqual(tree.body.left.func.id, "log")

    def test_pow_function_to_binop(self):
        tree = parse_expression("pow(x, 2)")
        self.assertIsInstance(tree.body, ast.BinOp)
        self.assertIsInstance(tree.body.op, ast.Pow)

    def test_caret_power(self):
        tree = parse_expression("x^2 + y")
        self.assertIsInstance(tree.body, ast.BinOp)

    def test_log_exp_cancels(self):
        tree = rewrite_ast(parse_expression("log(exp(x))", rewrite=False))
        self.assertIsInstance(tree.body, ast.Name)
        self.assertEqual(tree.body.id, "x")

    def test_exp_log_is_not_cancelled(self):
        # exp(log(y)) is NaN for y < 0, so rewriting it to y changes results.
        tree = rewrite_ast(parse_expression("exp(log(y))", rewrite=False))
        self.assertIsInstance(tree.body, ast.Call)
        self.assertEqual(tree.body.func.id, "exp")

    def test_preprocess_source(self):
        self.assertEqual(preprocess_source("ln(x)^2"), "log(x)**2")


class TestFusion(unittest.TestCase):
    def test_shared_subexpression(self):
        a = IRBinOp("*", IRVar("x"), IRVar("y"))
        assignments = [("out0", a), ("out2", IRBinOp("+", a, IRCall("sin", (IRVar("x"),))))]
        temps, outputs = fuse_outputs(assignments)
        self.assertEqual(len(temps), 1)
        self.assertEqual(temps[0][0], "_t0")
        self.assertIsInstance(outputs[0][1], IRVar)
        self.assertEqual(outputs[0][1].name, "_t0")

    def test_fused_kernel_emits_temps(self):
        source = "\n".join([
            "out0 = x * y",
            "out1 = x + y",
            "out2 = x * y + sin(x)",
        ])
        code, program = compile_program(source)
        self.assertEqual(len(program.temps), 1)
        self.assertIn("_t0 =", code)
        self.assertIn("out0 = _t0", code)
        self.assertIn("out2 = (_t0 + tl.sin(x))", code)
        self.assertIn("out0_ptr", code)
        self.assertIn("tl.store(out1_ptr", code)

    def test_shared_comparison_becomes_temp(self):
        _, program = compile_program("out0 = x > y; out1 = where(x > y, x, y)")
        self.assertEqual([(t.name, t.expr) for t in program.temps], [("_t0", IRCompare(">", IRVar("x"), IRVar("y")))])
        self.assertEqual(program.outputs[1].expr, IRSelect(IRVar("_t0"), IRVar("x"), IRVar("y")))

    def test_fusion_looks_inside_where(self):
        code, program = compile_program("out0 = where(x * y > 0, x * y, 0); out1 = x * y + 1")
        xy = IRBinOp("*", IRVar("x"), IRVar("y"))
        self.assertEqual([(t.name, t.expr) for t in program.temps], [("_t0", xy)])
        self.assertEqual(
            program.outputs[0].expr,
            IRSelect(IRCompare(">", IRVar("_t0"), IRConst(0.0)), IRVar("_t0"), IRConst(0.0)),
        )
        self.assertIn("out0 = tl.where((_t0 > 0.0), _t0, 0.0)", code)


def _sin(expr):
    return IRCall("sin", (expr,))


class TestDeadTempElimination(unittest.TestCase):
    XY = IRBinOp("*", IRVar("x"), IRVar("y"))

    def test_fusion_temp_used_only_inside_another_temp_is_removed(self):
        # x * y repeats only inside the repeated sin(x * y), so once sin(x * y)
        # is _t0, nothing reads the x * y temp.
        source = "out0 = sin(x * y); out1 = cos(sin(x * y))"
        self.assertEqual([t.name for t in lower_program(source).temps], ["_t0", "_t1"])
        code, program = compile_program(source)
        self.assertEqual([(t.name, t.expr) for t in program.temps], [("_t0", _sin(self.XY))])
        self.assertNotIn("_t1", code)

    def test_temps_reached_through_other_temps_are_kept_in_order(self):
        program = build_multi_program(
            [("out0", IRBinOp("+", IRVar("_t1"), IRConst(1.0)))],
            [
                ("_t0", self.XY),
                ("_t1", _sin(IRVar("_t0"))),             # live: out0 reads it
                ("_t2", IRBinOp("+", IRVar("x"), IRVar("y"))),  # dead
                ("_t3", _sin(IRVar("_t2"))),             # dead, and reads a dead temp
            ],
        )
        live = eliminate_dead_temps(program)
        self.assertEqual([t.name for t in live.temps], ["_t0", "_t1"])
        self.assertEqual(live.outputs, program.outputs)

    def test_program_with_only_live_temps_is_unchanged(self):
        _, program = compile_program("out0 = x * y; out1 = x * y + sin(x)")
        self.assertEqual(eliminate_dead_temps(program), program)

    def test_inputs_only_read_by_dead_temps_are_dropped(self):
        program = build_multi_program([("out0", IRVar("x"))], [("_t0", IRBinOp("*", IRVar("y"), IRConst(2.0)))])
        self.assertEqual(eliminate_dead_temps(program).inputs, frozenset({"x"}))

    def test_outputs_are_unchanged(self):
        x = torch.randn(64)
        y = torch.randn(64)
        source = "out0 = sin(x * y); out1 = cos(sin(x * y)); out2 = where(x > y, sin(x * y), y)"
        before = evaluate_multi(lower_program(source), {"x": x, "y": y})
        after = evaluate_multi(eliminate_dead_temps(lower_program(source)), {"x": x, "y": y})
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]), name)

    def test_reachable_temps_follows_chains(self):
        temps = {"_t0": self.XY, "_t1": _sin(IRVar("_t0")), "_t2": IRVar("y")}
        self.assertEqual(reachable_temps([IRVar("_t1")], temps), {"_t0", "_t1"})
        self.assertEqual(reachable_temps([IRVar("x")], temps), set())


class TestMultiOutput(unittest.TestCase):
    def test_semicolon_program(self):
        self.assertTrue(is_multi_output("out0 = x * y; out1 = x + y"))

    def test_single_expression_not_multi(self):
        self.assertFalse(is_multi_output("x * y + sin(x)"))

    def test_evaluate_multi_matches_pytorch(self):
        source = "out0 = x * y; out1 = x + y; out2 = x * y + sin(x)"
        _, program = compile_program(source)
        x = torch.randn(32)
        y = torch.randn(32)
        outputs = evaluate_multi(program, {"x": x, "y": y})
        self.assertTrue(torch.allclose(outputs["out0"], x * y))
        self.assertTrue(torch.allclose(outputs["out1"], x + y))
        self.assertTrue(torch.allclose(outputs["out2"], x * y + torch.sin(x)))

    def test_evaluate_multi_with_select(self):
        x = torch.randn(64)
        y = torch.randn(64)
        for source, expected in [
            ("out0 = where(x > y, x, y); out1 = x + y", {"out0": torch.maximum(x, y), "out1": x + y}),
            # The shared comparison temp is a bool mask; out0 is stored as 1.0 / 0.0.
            ("out0 = x > y; out1 = where(x > y, x, y)", {"out0": (x > y).float(), "out1": torch.maximum(x, y)}),
        ]:
            with self.subTest(source=source):
                _, program = compile_program(source)
                outputs = evaluate_multi(program, {"x": x, "y": y})
                for name, value in expected.items():
                    self.assertEqual(outputs[name].dtype, x.dtype)
                    self.assertTrue(torch.equal(outputs[name], value), name)

    def test_auto_output_names(self):
        code, program = compile_program("x * y; x + y")
        self.assertEqual([item.name for item in program.outputs], ["out0", "out1"])
        self.assertIn("out0_ptr", generate_multi_kernel(program))


class TestLevel3Ops(unittest.TestCase):
    def test_exp_log_sin(self):
        code, _ = compile_expression("exp(x) + log(y)")
        self.assertIn("_gk_exp(x)", code)
        self.assertIn("tl.log(y)", code)

    def test_complex_dsl(self):
        code, _ = compile_expression("(x + y) * (x - y) + sin(x)")
        self.assertIn("tl.sin(x)", code)


if __name__ == "__main__":
    unittest.main()
