"""Level 7: LLM-driven kernel optimization backend."""

from __future__ import annotations

from dataclasses import dataclass, field

from benchmark import BenchmarkReport, default_verify_sizes, run_benchmark, verify_correctness
from compiler import compile_expression, compile_program, is_multi_output
from ir_analysis import analyze_source
from kernel_writer import save_kernel_source
from ollama_client import OllamaError, generate
from optimizer_plan import OptimizerPlan, parse_optimizer_plan
from parser import ParseError, parse_program
from pipeline import run_pipeline
from prompt_builder import PlanAttempt, optimize_prompt
from report import save_speedup_graph, save_text_report
from verify import same_outputs


@dataclass
class AICompilerResult:
    success: bool
    source: str
    kernel_code: str
    benchmark: BenchmarkReport | None
    block_size: int
    plans: list[OptimizerPlan] = field(default_factory=list)
    report_path: str | None = None
    graph_path: str | None = None
    multi: bool = False


# A candidate must beat the current best by more than this relative
# margin to be accepted as an "improvement." Without this, the loop
# chases ordinary benchmark jitter instead of real speedups.
NOISE_MARGIN = 0.02  # 2%

# Stop the loop after this many consecutive rounds in which the LLM only
# proposes configurations that have already been tried.
MAX_REPEATED_PLANS = 2

# Stop after this many rounds in a row with no improvement.
PLATEAU_ROUNDS = 3

# Rounds and plans per round when the caller does not say.
DEFAULT_MAX_ROUNDS = 8
DEFAULT_CANDIDATES = 3

# Temperature for the second and later plans of a round. The first plan uses
# the client's default (0, deterministic), so a 1-candidate run is unchanged.
SAMPLE_TEMPERATURE = 0.7


class _ChangesMath(ValueError):
    """A plan that parses and compiles but computes something different."""


def classify_candidate(
    candidate_ms: float,
    best_ms: float,
    margin: float = NOISE_MARGIN,
) -> str:
    """Classify a candidate benchmark time against the current best.

    Returns "improved" (beats best by more than `margin`, relative),
    "within_margin" (faster than best, but not by enough to count),
    or "no_improvement" (not faster than best at all).
    """
    threshold = best_ms * (1 - margin)
    if candidate_ms < threshold:
        return "improved"
    if candidate_ms < best_ms:
        return "within_margin"
    return "no_improvement"


def plan_source(source: str, plan: OptimizerPlan) -> str:
    """The plan's source, in the same shape as `source`.

    The prompt's format has both EXPRESSION and PROGRAM, so a reply can fill in
    both. For a single-output source the PROGRAM would be rejected as changing
    the outputs, so the EXPRESSION is used.
    """
    if plan.expression and not is_multi_output(source):
        return plan.expression.strip()
    resolved = plan.resolved_source(source)
    if not is_multi_output(source) and is_multi_output(resolved):
        # `out0 = x * y` for a single-output source: keep the source's shape.
        assignments = parse_program(resolved)
        if len(assignments) == 1:
            return assignments[0][1].strip()
    return resolved


def apply_plan(source: str, plan: OptimizerPlan) -> tuple[str, str]:
    resolved = plan_source(source, plan)
    if is_multi_output(resolved):
        code, _ = compile_program(resolved)
    else:
        code, _ = compile_expression(resolved)
    return resolved, code


def run_ai_compiler(
    source: str,
    *,
    n: int = 1 << 20,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    candidates: int = DEFAULT_CANDIDATES,
    use_llm: bool = True,
    autotune: bool = True,
    dtype: str = "float32",
) -> AICompilerResult:
    """Compile, benchmark, then let the LLM propose faster versions.

    Each round asks for `candidates` plans: the first at the client's usual
    (deterministic) temperature, the rest at SAMPLE_TEMPERATURE so they differ.
    Every plan must compute the same outputs, pass verification at every size
    in the sweep, and beat the best time by more than NOISE_MARGIN; the
    fastest such plan of the round is kept. The loop stops after `max_rounds`,
    after MAX_REPEATED_PLANS rounds that only repeat earlier plans, or after
    PLATEAU_ROUNDS rounds in a row without an improvement
    (for any reason: invalid, repeated, failed or slower plans).
    """
    compile_result = run_pipeline(source, use_llm=use_llm, dtype=dtype, size_sweep=True)
    if not compile_result.success:
        return AICompilerResult(
            success=False,
            source=source,
            kernel_code=compile_result.kernel_code,
            benchmark=None,
            block_size=256,
            multi=compile_result.multi,
        )

    current_source = compile_result.expression
    current_code = compile_result.kernel_code
    save_kernel_source(current_code)

    benchmark = run_benchmark(current_source, n=n, autotune=autotune, dtype=dtype)
    best = _Candidate(current_source, current_code, benchmark)
    plans: list[OptimizerPlan] = []
    # Keyed on generated kernel source: the compiler is deterministic, so
    # the same code + BLOCK_SIZE is the same kernel however the LLM spelled it.
    tried: set[tuple[str, int]] = {(best.code, best.benchmark.block_size)}
    repeated_rounds = 0
    plateau_rounds = 0
    # Every plan and outcome, fed back into the next prompt so the LLM knows
    # what was already tried and why it was rejected.
    history: list[PlanAttempt] = []

    if not use_llm:
        return _finalize(best, plans, compile_result.multi)

    for round_idx in range(1, max_rounds + 1):
        prompt = optimize_prompt(
            source=best.source,
            benchmark=best.benchmark,
            ir_summary=analyze_source(best.source),
            round_idx=round_idx,
            history=history,
        )
        round_plans: list[OptimizerPlan] = []
        for sample in range(candidates):
            try:
                if sample == 0:
                    response = generate(prompt)
                else:
                    response = generate(prompt, temperature=SAMPLE_TEMPERATURE)
            except OllamaError as error:
                print(f"Optimizer round {round_idx}: LLM unavailable: {error}")
                break
            plan = parse_optimizer_plan(response)
            round_plans.append(plan)
            plans.append(plan)
            label = f"{round_idx}" if candidates == 1 else f"{round_idx}.{sample + 1}"
            print(f"Optimizer round {label}: {plan.summary()}")
        if not round_plans:
            print("  keeping best so far")
            break

        outcomes = [
            _evaluate_plan(plan, round_idx, best, current_source, tried, history, n=n, autotune=autotune, dtype=dtype)
            for plan in round_plans
        ]
        benchmarked = [item for item in outcomes if isinstance(item, _Candidate)]

        repeated_rounds = repeated_rounds + 1 if all(item == "repeat" for item in outcomes) else 0
        if repeated_rounds >= MAX_REPEATED_PLANS:
            print(f"  stopping early: {repeated_rounds} rounds of repeated plans in a row")
            break

        if benchmarked:
            fastest = min(benchmarked, key=lambda item: item.benchmark.triton_ms)
            verdict = classify_candidate(fastest.benchmark.triton_ms, best.benchmark.triton_ms)
            if verdict == "improved":
                print(
                    f"  improved: {best.benchmark.triton_ms:.4f} ms -> "
                    f"{fastest.benchmark.triton_ms:.4f} ms "
                    f"({fastest.benchmark.speedup:.2f}x vs PyTorch)"
                )
                best = fastest
                plateau_rounds = 0
                continue
        # Nothing faster this round: every plan was invalid, repeated, failed
        # verification or was slower. Each such round counts toward the plateau.
        plateau_rounds += 1
        if plateau_rounds >= PLATEAU_ROUNDS:
            print(f"  stopping early: no improvement in {plateau_rounds} rounds in a row")
            break

    save_kernel_source(best.code)
    return _finalize(best, plans, compile_result.multi)


@dataclass
class _Candidate:
    source: str
    code: str
    benchmark: BenchmarkReport


def _verified_at_all_sizes(source: str, *, block_size: int, dtype: str) -> bool:
    # The LLM shaped this kernel, so it runs in a child process with limits.
    return verify_correctness(
        source,
        block_size=block_size,
        dtype=dtype,
        sizes=default_verify_sizes(),
        isolated=True,
    )


def _evaluate_plan(
    plan: OptimizerPlan,
    round_idx: int,
    best: _Candidate,
    original_source: str,
    tried: set[tuple[str, int]],
    history: list[PlanAttempt],
    *,
    n: int,
    autotune: bool,
    dtype: str,
) -> _Candidate | str:
    """Check and benchmark one plan. Returns the benchmarked candidate, or why
    it was dropped: "invalid", "changes_math", "repeat" or "verify_failed"."""

    def record(outcome: str, detail: str = "") -> None:
        history.append(PlanAttempt(round_idx, plan.summary(), outcome, detail))

    try:
        candidate_source, candidate_code = apply_plan(best.source, plan)
        # verify_correctness only checks the kernel against the plan's own
        # source, so also check the plan still computes the original.
        if not same_outputs(original_source, candidate_source):
            raise _ChangesMath("plan changes what the kernel computes")
    except (ParseError, ValueError) as error:
        print(f"  skipped invalid plan: {error}")
        if isinstance(error, _ChangesMath):
            record("changes_math")
            return "changes_math"
        record("invalid", str(error))
        return "invalid"

    block_size = plan.block_size or best.benchmark.block_size
    key = (candidate_code, block_size)
    if key in tried:
        print(f"  skipped: already tried (block_size={block_size})")
        record("repeat", f"block_size={block_size}")
        return "repeat"
    tried.add(key)

    save_kernel_source(candidate_code)
    if not _verified_at_all_sizes(candidate_source, block_size=block_size, dtype=dtype):
        print("  skipped: verification failed")
        record("verify_failed")
        return "verify_failed"

    candidate_bench = run_benchmark(
        candidate_source,
        n=n,
        autotune=autotune and plan.block_size is None,
        block_size=plan.block_size,
        dtype=dtype,
    )
    # Autotune may land on a different BLOCK_SIZE than requested.
    tried.add((candidate_code, candidate_bench.block_size))
    verdict = classify_candidate(candidate_bench.triton_ms, best.benchmark.triton_ms)
    record(
        verdict,
        f"{candidate_bench.triton_ms:.4f} ms vs best {best.benchmark.triton_ms:.4f} ms, "
        f"block_size={candidate_bench.block_size}",
    )
    if verdict == "within_margin":
        threshold = best.benchmark.triton_ms * (1 - NOISE_MARGIN)
        print(
            f"  within noise margin: {candidate_bench.triton_ms:.4f} ms "
            f"(best {best.benchmark.triton_ms:.4f} ms, needs < {threshold:.4f} ms to count)"
        )
    elif verdict == "no_improvement":
        print(f"  no improvement: {candidate_bench.triton_ms:.4f} ms (best {best.benchmark.triton_ms:.4f} ms)")
    # Restore the best kernel's file; the caller saves the winner at the end.
    save_kernel_source(best.code)
    return _Candidate(candidate_source, candidate_code, candidate_bench)


def _finalize(best: _Candidate, plans: list[OptimizerPlan], multi: bool) -> AICompilerResult:
    report_path = save_text_report(best.benchmark)
    graph_path = save_speedup_graph(best.benchmark)
    return AICompilerResult(
        success=True,
        source=best.source,
        kernel_code=best.code,
        benchmark=best.benchmark,
        block_size=best.benchmark.block_size,
        plans=plans,
        report_path=report_path,
        graph_path=graph_path,
        multi=multi,
    )
