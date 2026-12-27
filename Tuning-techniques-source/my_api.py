import json
import os
from pathlib import Path
import random
import sys

from study_protocol import CLANG_FLAGS, GCC_FLAGS, ROOT, TuningRun, canonical_flags, positive, read_flags

sys.path.insert(0, str(ROOT / "Compiler-R1"))
from agent_r1.vllm_infer.binsize_api import (
    AbsolutePathRecorder, _is_clang, compileProject, getCodeSize, getExeTime,
    get_perf, write_log,
)


def format_flags(flags, compiler_path):
    tokens = flags.split() if isinstance(flags, str) else list(flags)
    if _is_clang(compiler_path):
        tokens = canonical_flags(tokens)
    return " ".join(tokens)


class ProjectEvaluator:
    def __init__(self, args, technique, log_file=None):
        self.project_name = args.project_name
        self.to_tune_compiler_path = getattr(args, "to_tune_compiler_path", None) or args.gcc_path
        self.tune_type = args.tune_type
        self.constrained_time_size = args.constrained_time_size
        self.log_file = Path(log_file) if log_file else None
        if os.environ.get("TUNING_RESULTS"):
            directory = Path(os.environ["TUNING_RESULTS"]).parent / "traces"
            self.log_file = directory / f"{technique}-{self.project_name}.jsonl"
        compiler = "clang" if _is_clang(self.to_tune_compiler_path) else "gcc"
        if self.constrained_time_size and (compiler, self.tune_type) != ("gcc", "time"):
            raise ValueError("--constrained_time_size requires GCC and --tune_type time")
        if self.tune_type not in ("time", "size"):
            raise ValueError("Expected time or size")
        flag_path = getattr(args, "flags_path", None) or getattr(args, "flag_path", None)
        if flag_path:
            flags = read_flags(flag_path)
            expected = CLANG_FLAGS if compiler == "clang" else GCC_FLAGS
            if len(flags) != len(expected) or set(flags) != set(expected):
                raise ValueError(f"Expected all {len(expected)} distinct {compiler} tuning flags")
            if technique == "PDCAT" and tuple(flags) != expected:
                raise ValueError("PDCAT sequence indices must match the training flag order")
        if "TUNING_SEED" in os.environ:
            random.seed(int(os.environ["TUNING_SEED"]))
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.base_perf = self._baseline(self.tune_type)
        self.default_perf = self.base_perf
        self.size_baseline = self._baseline("size") if self.constrained_time_size else None
        self.infeasible_count = 0
        self.run = TuningRun(self.project_name, technique, compiler, self.tune_type,
                             float(args.time_budget), self.constrained_time_size)
        self._log("baselines", primary=self.base_perf, size_oz=self.size_baseline)

    def _baseline(self, metric):
        level = "-O3" if metric == "time" else "-Oz"
        if compileProject(self.project_name, level, self.to_tune_compiler_path) is False:
            raise RuntimeError(f"{self.project_name}: {level} compilation failed")
        value = get_perf(self.project_name, metric, repeat_time=5)
        if not positive(value):
            raise RuntimeError(f"{self.project_name}: invalid {level} {metric}")
        return value

    def _log(self, event, **fields):
        if self.log_file:
            with self.log_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def evaluate(self, options, num_repeats=1):
        if self.run.expired():
            return False
        sequence = format_flags(options, self.to_tune_compiler_path)
        command = sequence if _is_clang(self.to_tune_compiler_path) else "-O2 " + sequence
        if compileProject(self.project_name, command, self.to_tune_compiler_path) is False:
            self._log("compile_failed", flags=sequence)
            return False
        if self.run.expired():
            return False
        secondary = None
        if self.constrained_time_size:
            size = get_perf(self.project_name, "size")
            if not positive(size):
                self._log("size_failed", flags=sequence)
                return False
            if self.run.expired():
                return False
            if size >= self.size_baseline:
                self.infeasible_count += 1
                self._log("infeasible", flags=sequence, size=size)
                return False
            secondary = self.size_baseline / size
        value = get_perf(self.project_name, self.tune_type, repeat_time=num_repeats)
        elapsed = self.run.elapsed()
        if elapsed > self.run.budget or not positive(value):
            self._log("timeout" if elapsed > self.run.budget else "measurement_failed",
                      elapsed=elapsed, flags=sequence)
            return False
        ratio = self.base_perf / value
        improved = self.run.consider(sequence, ratio, secondary, elapsed)
        self._log("candidate", elapsed=elapsed, flags=sequence, ratio=ratio,
                  secondary_ratio=secondary, improved=improved)
        return value

    def finish(self):
        result = self.run.finish(measurement_failed=not self.infeasible_count and self.run.best is None)
        self._log("final", **result)
        print(json.dumps(result, allow_nan=False))
        return result
