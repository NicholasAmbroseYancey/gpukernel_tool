"""Tests for Level 6 benchmarking and Level 7 optimizer planning."""

import unittest

from benchmark import BlockSizeResult, BenchmarkReport, MemoryStats, estimate_memory
from compiler import compile_program, lower_program
from ir import IRBinOp, IRCall, IRConst, IRVar, build_multi_program
from ir_analysis import ValueDeps, analyze_source, program_dependencies
from optimizer_plan import OptimizerPlan, parse_optimizer_plan
from report import save_text_report


class TestMemoryAnalysis(unittest.TestCase):
    def test_estimate_single_output(self):
        mem = estimate_memory(1_000_000, num_outputs=1)
        self.assertEqual(mem.input_bytes, 8_000_000)
        self.assertEqual(mem.output_bytes, 4_000_000)
        self.assertEqual(mem.io_bytes, 12_000_000)

    def test_estimate_multi_output(self):
        mem = estimate_memory(1024, num_outputs=3)
        self.assertEqual(mem.output_bytes, 1024 * 4 * 3)


class TestPytorchTiming(unittest.TestCase):
    def test_parsing_is_outside_the_timed_region(self):
        import torch
        from unittest.mock import patch

        import benchmark

        timed_calls = []

        def fake_median(fn):
            with patch("benchmark.parse_expression", side_effect=AssertionError("parsed while timing")), \
                 patch("benchmark.compile_program", side_effect=AssertionError("compiled while timing")):
                fn()
            timed_calls.append(fn)
            return 1.0

        x, y = torch.randn(8), torch.randn(8)
        with patch("benchmark._median_ms", side_effect=fake_median):
            benchmark.benchmark_pytorch("x * y + sin(x)", x, y)
            benchmark.benchmark_pytorch("out0 = x * y; out1 = x + y", x, y)
        self.assertEqual(len(timed_calls), 2)


class TestOptimizerPlan(unittest.TestCase):
    def test_parse_expression_and_block_size(self):
        plan = parse_optimizer_plan(
            "EXPRESSION: x * y + sin(x)\nBLOCK_SIZE: 512\nFUSE: yes\nREASON: fewer ops"
        )
        self.assertEqual(plan.expression, "x * y + sin(x)")
        self.assertEqual(plan.block_size, 512)
        self.assertTrue(plan.fuse)
        self.assertEqual(plan.reason, "fewer ops")

    def test_parse_program_block(self):
        plan = parse_optimizer_plan(
            "PROGRAM:\nout0 = x * y\nout1 = x + y\nBLOCK_SIZE: 256\nREASON: fusion"
        )
        self.assertIn("out0 = x * y", plan.program or "")
        self.assertIn("out1 = x + y", plan.program or "")
        self.assertEqual(plan.block_size, 256)

    def test_title_case_label_ends_program_block(self):
        plan = parse_optimizer_plan("PROGRAM:\nout0 = x * y\nout1 = x + y\nBlock_size: 512\nReason: fusion")
        self.assertEqual(plan.program, "out0 = x * y\nout1 = x + y")
        self.assertEqual(plan.block_size, 512)
        self.assertEqual(plan.reason, "fusion")

    def test_resolved_source_prefers_program(self):
        plan = OptimizerPlan(expression="x + y", program="out0 = x * y")
        self.assertEqual(plan.resolved_source("fallback"), "out0 = x * y")


class TestIRAnalysis(unittest.TestCase):
    SHARED = "out0 = x * y\nout1 = x + y\nout2 = x * y + sin(x)"

    def test_single_expression_analysis(self):
        summary = analyze_source("x * y + sin(x)")
        self.assertIn("mode=single-output", summary)
        self.assertIn("sin", summary)

    def test_multi_output_analysis(self):
        source = "out0 = x * y\nout1 = x + y\nout2 = x * y + sin(x)"
        summary = analyze_source(source)
        self.assertIn("mode=multi-output", summary)
        self.assertIn("shared_temps=1", summary)

    def test_dependencies_of_shared_temp(self):
        _, program = compile_program(self.SHARED)
        xy = ("x", "y")
        self.assertEqual(
            program_dependencies(program),
            [
                ValueDeps("_t0", "temp", inputs=xy, temps=(), all_inputs=xy, used_by=("out0", "out2")),
                ValueDeps("out0", "output", inputs=(), temps=("_t0",), all_inputs=xy, used_by=()),
                ValueDeps("out1", "output", inputs=xy, temps=(), all_inputs=xy, used_by=()),
                ValueDeps("out2", "output", inputs=("x",), temps=("_t0",), all_inputs=xy, used_by=()),
            ],
        )

    def test_dependencies_follow_temp_chains(self):
        program = build_multi_program(
            [("out0", IRBinOp("+", IRVar("_t1"), IRVar("y"))), ("out1", IRVar("y"))],
            [("_t0", IRBinOp("*", IRVar("x"), IRConst(2.0))), ("_t1", IRCall("sin", (IRVar("_t0"),)))],
        )
        deps = {d.name: d for d in program_dependencies(program)}
        # out0 needs _t0 only through _t1, and still counts as its consumer.
        self.assertEqual(deps["_t0"].used_by, ("out0",))
        self.assertEqual((deps["_t1"].temps, deps["_t1"].all_inputs), (("_t0",), ("x",)))
        out0 = deps["out0"]
        self.assertEqual((out0.inputs, out0.temps, out0.all_inputs), (("y",), ("_t1",), ("x", "y")))
        self.assertEqual(deps["out1"].all_inputs, ("y",))

    def test_dead_temp_has_no_consumers_before_elimination(self):
        deps = {d.name: d for d in program_dependencies(lower_program("out0 = sin(x * y); out1 = cos(sin(x * y))"))}
        self.assertEqual(deps["_t0"].used_by, ("out0", "out1"))
        self.assertEqual(deps["_t1"].used_by, ())

    def test_summary_lists_temps_and_dependencies(self):
        summary = analyze_source(self.SHARED)
        self.assertIn("temps:\n  _t0: (x * y)\n", summary)
        self.assertIn(
            "dependencies:\n"
            "  _t0 <- x, y  [used by: out0, out2]\n"
            "  out0 <- _t0  [inputs: x, y]\n"
            "  out1 <- x, y\n"
            "  out2 <- _t0, x  [inputs: x, y]",
            summary,
        )
        # Work inside a temp is counted once, as the kernel does it once.
        self.assertIn("binops={'*': 1, '+': 2}", summary)

    def test_summary_reports_dead_temps(self):
        summary = analyze_source("out0 = sin(x * y); out1 = cos(sin(x * y))")
        self.assertIn("shared_temps=1", summary)
        self.assertIn("dead_temps_removed=1 (_t1)", summary)
        self.assertNotIn("_t1 <-", summary)
        self.assertIn("dead_temps_removed=0", analyze_source(self.SHARED))

    def test_summary_reports_compares_and_selects(self):
        single = analyze_source("where(x > y, x, y)")
        for text in ["compares={'>': 1}", "selects=1", "expr: where((x > y), x, y)", "dependencies:\n  out <- x, y"]:
            self.assertIn(text, single)
        multi = analyze_source("out0 = x > y; out1 = where(x > y, x, y)")
        for text in ["compares={'>': 1}", "selects=1", "_t0: (x > y)", "_t0 <- x, y  [used by: out0, out1]"]:
            self.assertIn(text, multi)
        self.assertIn("compares={}", analyze_source("x * y"))


class TestReport(unittest.TestCase):
    def test_save_text_report(self):
        report = BenchmarkReport(
            source="x * y",
            n=1024,
            block_size=256,
            triton_ms=0.5,
            pytorch_ms=1.0,
            speedup=2.0,
            memory=MemoryStats(io_bytes=100, peak_bytes=200, input_bytes=80, output_bytes=20),
            block_size_sweep=[
                BlockSizeResult(block_size=128, median_ms=0.6, throughput_gels=1.7),
                BlockSizeResult(block_size=256, median_ms=0.5, throughput_gels=2.0),
            ],
        )
        path = save_text_report(report, directory="reports_test")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("speedup=2.00x", text)
        self.assertIn("block_size=256", text)

    def test_reports_for_different_sources_do_not_collide(self):
        paths = set()
        for source in ["x * y", "x + y", "x / y"]:
            report = BenchmarkReport(
                source=source, n=1024, block_size=256, triton_ms=0.5, pytorch_ms=1.0, speedup=2.0,
                memory=MemoryStats(io_bytes=0, peak_bytes=0, input_bytes=0, output_bytes=0),
            )
            paths.add(save_text_report(report, directory="reports_test"))
        self.assertEqual(len(paths), 3)


if __name__ == "__main__":
    unittest.main()
