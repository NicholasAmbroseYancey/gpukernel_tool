import argparse

from ai_optimizer import DEFAULT_CANDIDATES, DEFAULT_MAX_ROUNDS, run_ai_compiler
from benchmark import run_benchmark
from config import DEFAULT_N
from launch import DTYPES
from pipeline import run_pipeline
from report import save_speedup_graph, save_text_report


def read_input() -> str:
    print("Enter expression or multi-output program.")
    print("  Single: x * y + sin(x)")
    print("  Multi:  out0 = x * y; out1 = x + y; out2 = x * y + sin(x)")
    print("  (paste lines, then a blank line to finish)")
    lines: list[str] = []
    while True:
        try:
            line = input("> ")
        except EOFError:  # Piped input with no blank line at the end.
            return "\n".join(lines)
        if not line.strip():
            break
        lines.append(line)
    if not lines:
        return input("Enter expression: ").strip()
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI GPU expression compiler")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compile, verify, then benchmark vs PyTorch with BLOCK_SIZE autotune",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Full AI compiler: compile, benchmark, LLM optimize, re-benchmark",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"Benchmark tensor size (default {DEFAULT_N:,})",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM fix/optimize steps",
    )
    parser.add_argument(
        "--dtype",
        choices=list(DTYPES),
        default="float32",
        help="Input and output dtype; kernels compute in float32 (default float32)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_MAX_ROUNDS,
        help=f"Most optimizer rounds; stops earlier on a plateau (default {DEFAULT_MAX_ROUNDS})",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help=f"LLM plans per optimizer round; the fastest verified one is kept (default {DEFAULT_CANDIDATES})",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.candidates < 1:
        parser.error("--rounds and --candidates must be at least 1")

    source = read_input()

    if args.optimize:
        result = run_ai_compiler(
            source,
            n=args.n,
            max_rounds=args.rounds,
            candidates=args.candidates,
            use_llm=not args.no_llm,
            dtype=args.dtype,
        )
        mode = "multi-output" if result.multi else "single-output"
        print(f"\nMode: {mode}")
        print(f"Source: {result.source}")
        if not result.success:
            print("Compilation failed")
            exit(1)
        if result.benchmark:
            print("\nBenchmark:")
            print(result.benchmark.summary())
        if result.report_path:
            print(f"Report: {result.report_path}")
        if result.graph_path:
            print(f"Graph: {result.graph_path}")
        if result.plans:
            print(f"Optimizer rounds: {len(result.plans)}")
        print(f"Best BLOCK_SIZE: {result.block_size}")
        print("Saved optimized kernel")
        return

    # --benchmark also verifies every size in the sweep before timing.
    result = run_pipeline(source, use_llm=not args.no_llm, dtype=args.dtype, size_sweep=args.benchmark)
    mode = "multi-output" if result.multi else "single-output"
    print(f"\nMode: {mode}")
    print(f"Source: {result.expression}")
    print(f"Attempts: {result.attempts}")

    if not result.success:
        if result.last_feedback:
            print(f"Failed: {result.last_feedback.brief()}")
            print("\nStructured feedback:")
            print(result.last_feedback.to_prompt())
        exit(1)

    print("Kernel correct" + (" at every size in the sweep" if args.benchmark else ""))
    print("Saved kernel")

    if args.benchmark:
        try:
            bench = run_benchmark(result.expression, n=args.n, autotune=True, dtype=args.dtype)
            print("\nBenchmark:")
            print(bench.summary())
            print(f"Report: {save_text_report(bench)}")
            graph = save_speedup_graph(bench)
            if graph:
                print(f"Graph: {graph}")
        except RuntimeError as error:
            print(f"\nBenchmark skipped: {error}")


if __name__ == "__main__":
    main()
