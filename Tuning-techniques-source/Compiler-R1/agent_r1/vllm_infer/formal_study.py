import argparse
import json
import math
import os
import signal
import subprocess
from contextlib import contextmanager
from pathlib import Path

from study_protocol import DEFAULT_BUDGET, TuningRun, canonical_flags

from . import binsize_api, project_time_api
from .config import INSTRUCTION_FOLLOWING


BUDGET = DEFAULT_BUDGET
MEASUREMENT_ERRORS = (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError)


class BudgetExpired(BaseException):
    pass


@contextmanager
def _deadline(run):
    def expire(signum, frame):
        raise BudgetExpired

    cwd = Path.cwd()
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, BUDGET - run.elapsed()))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        os.chdir(cwd)


def _direct_sampler(args):
    from openai import OpenAI
    from agent_r1.tool.tools.comiler_autotuning.instrcount_tool import InstrCountTool
    from .direct_size_multisample import extract_first_candidate

    client = OpenAI(api_key="EMPTY", base_url=args.api_base)
    tool = InstrCountTool(metric_type=args.metric).get_description()
    seed = int(os.environ["TUNING_SEED"]) if "TUNING_SEED" in os.environ else None

    def sample(prompt):
        reply = client.chat.completions.create(
            model=args.model, n=args.samples, seed=seed,
            messages=[{"role": "user", "content": INSTRUCTION_FOLLOWING + "Question: " + prompt}],
            tools=[tool], temperature=args.temperature, top_p=args.top_p,
            max_tokens=args.max_tokens, extra_body={"repetition_penalty": args.repetition_penalty},
        )
        for choice in sorted(reply.choices, key=lambda c: c.index):
            try:
                yield extract_first_candidate(choice.message)
            except (AttributeError, TypeError, ValueError):
                yield None

    return sample


def _collect(prompts, sample, run, diagnostics):
    unique = {}
    responses = invalid = 0
    for prompt in prompts:
        if run.expired():
            break
        for raw in sample(prompt):
            responses += 1
            try:
                flags = canonical_flags(raw) if raw else None
            except ValueError:
                flags = None
            if flags:
                unique[tuple(flags)] = flags
            else:
                invalid += 1
    diagnostics.update(inference_seconds=run.elapsed(), responses=responses,
                       invalid=invalid, distinct=len(unique))
    return unique.values()


def _positive(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def _evaluate(project, candidates, args, run, diagnostics):
    def text_size():
        return _positive(binsize_api.getCodeSize(project), "executable text size")

    def measure(build, reference=None):
        stats, digest = project_time_api._measure_build(
            build, reference, args.warmups, args.timed_runs, args.timeout
        )
        if reference is not None and digest != reference:
            raise RuntimeError("candidate output differs from -O3")
        return _positive(stats["median_s"], "runtime"), digest

    need_time = args.metric == "time" or args.constrained
    with project_time_api._exclusive_project_lock():
        if args.metric == "size":
            project_time_api._fresh_elf_build(project, ["-Oz"])
            oz = diagnostics["oz_text"] = text_size()
        if need_time:
            baseline = project_time_api._fresh_elf_build(project, ["-O3"])
            o3, reference = measure(baseline)
            diagnostics["o3_median_s"] = o3

        for flags in candidates:
            if run.expired():
                break
            item = {"flags": flags}
            diagnostics["evaluations"].append(item)
            try:
                build = project_time_api._fresh_elf_build(project, flags)
                if args.metric == "size":
                    item["text"] = text_size()
                    item["size_ratio"] = oz / item["text"]
                if need_time:
                    item["median_s"], _ = measure(build, reference)
                    item["time_ratio"] = o3 / item["median_s"]
            except MEASUREMENT_ERRORS as exc:
                item["error"] = str(exc)
                continue
            if args.constrained and item["time_ratio"] <= 1:
                item["infeasible"] = True
                continue
            item["new_best"] = run.consider(
                flags, item[args.metric + "_ratio"],
                secondary_ratio=item["time_ratio"] if args.constrained else None,
            )


def _cfsat_results(path, metric):
    selected = {}
    run_number = int(os.environ.get("TUNING_RUN", "1"))
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("technique") != "CFSAT" or row.get("compiler") != "clang"
                    or row.get("objective") != metric or row.get("constrained") is not False
                    or row.get("budget") != BUDGET
                    or type(row.get("run")) is not int or row["run"] != run_number
                    or row.get("status") != "ok" or row.get("secondary_ratio") is not None):
                continue
            project = row["project"]
            if project in selected:
                raise ValueError(f"duplicate CFSAT result for {project}, run {run_number}")
            if not isinstance(row["flags"], list) or canonical_flags(row["flags"]) != row["flags"]:
                raise ValueError(f"noncanonical CFSAT result at {path}:{line_number}")
            _positive(row["ratio"], "CFSAT ratio")
            if type(row["elapsed"]) not in (int, float) or not 0 <= row["elapsed"] <= BUDGET:
                raise ValueError(f"invalid CFSAT elapsed at {path}:{line_number}")
            selected[project] = (row, f"{path}:{line_number}")
    return selected


def study_project(project, prompts, args, sample, cfsat):
    run = TuningRun(project, "Compiler-R1", "clang", args.metric,
                    budget=BUDGET, constrained=args.constrained)
    diagnostics = {"project": project, "evaluations": [], "fallback_source": None}
    try:
        with _deadline(run):
            candidates = _collect(prompts, sample, run, diagnostics)
            if candidates and not run.expired():
                try:
                    _evaluate(project, candidates, args, run, diagnostics)
                except MEASUREMENT_ERRORS as exc:
                    diagnostics["baseline_error"] = str(exc)
    except BudgetExpired:
        diagnostics["budget_expired"] = True

    diagnostics["direct_best"] = run.best
    if not args.constrained and (run.best is None or run.best["ratio"] <= 1):
        if project in cfsat:
            row, source = cfsat[project]
            reuse = TuningRun(project, "Compiler-R1", "clang", args.metric, budget=BUDGET,
                              constrained=False)
            if not reuse.consider(row["flags"], row["ratio"], elapsed=row["elapsed"]):
                raise ValueError(f"invalid CFSAT measurement at {source}")
            run = reuse
            diagnostics["fallback_source"] = f"CFSAT {source}"
            run.metadata["fallback_source"] = diagnostics["fallback_source"]
        else:
            diagnostics["fallback_error"] = "no matching CFSAT measurement"
            run.best = None
    measured = any("time_ratio" in item for item in diagnostics["evaluations"])
    run.finish(measurement_failed=args.constrained and not measured)
    diagnostics["best"] = run.best
    return diagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Direct Compiler-R1 sampling and project-level executable optimization."
    )
    parser.add_argument("--input-file", nargs="+", required=True, help="ll_input prompt parquet(s)")
    parser.add_argument("--metric", "--objective", choices=("size", "time"), required=True)
    parser.add_argument("--constrained", action="store_true", help="require faster than -O3")
    parser.add_argument("--cfsat-results", type=Path, help="same-run RQ1 CFSAT JSONL")
    parser.add_argument("--project", help="limit to one project, e.g. polybench_gemm")
    parser.add_argument("--api-base", default="http://localhost:8001/v1")
    parser.add_argument("--model", default="agent")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.constrained and (args.metric != "size" or args.cfsat_results):
        parser.error("--constrained requires --metric size and forbids --cfsat-results")
    if min(args.samples, args.timed_runs, args.timeout, args.max_tokens) < 1 or args.warmups < 0:
        parser.error("invalid sample count, timing parameters or token limit")
    if not os.environ.get("TUNING_RESULTS"):
        parser.error("set TUNING_RESULTS to a fresh per-run JSONL path")
    output = Path(os.environ["TUNING_RESULTS"])
    if output.exists() and output.stat().st_size:
        parser.error(f"refusing to append to an earlier run: {output}")
    if len(set(project_time_api.load_tuning_flags())) != 117:
        parser.error("expected the shared 117 Clang passes")
    cfsat = _cfsat_results(args.cfsat_results, args.metric) if args.cfsat_results else {}

    import pandas as pd

    projects = {}
    for path in args.input_file:
        for _, row in pd.read_parquet(path).iterrows():
            filename = row["reward_model"]["ground_truth"]
            project = binsize_api._filename_to_project(filename)
            if project is None:
                parser.error(f"unknown benchmark: {filename}")
            if not args.project or args.project == project:
                prompt = next(msg["content"] for msg in row["prompt"] if msg["role"] == "user")
                projects.setdefault(project, []).append(prompt)
    if not projects:
        parser.error("no matching projects")
    sample = _direct_sampler(args)
    for project, prompts in projects.items():
        diagnostics = study_project(project, prompts, args, sample, cfsat)
        print(json.dumps(diagnostics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
