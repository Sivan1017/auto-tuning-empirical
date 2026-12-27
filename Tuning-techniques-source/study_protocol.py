import json
import math
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
CLANG_FLAGS_PATH = Path(os.environ.get("TUNING_CLANG_FLAGS", ROOT / "clang_tuning_flags.txt")).resolve()
GCC_FLAGS_PATH = ROOT / "gcc_tuning_flags.txt"
DEFAULT_BUDGET = 5000


def read_flags(path):
    return [s.strip() for s in Path(path).read_text().splitlines()
            if s.strip() and not s.lstrip().startswith("#")]


CLANG_FLAGS = tuple(read_flags(CLANG_FLAGS_PATH))
GCC_FLAGS = tuple(read_flags(GCC_FLAGS_PATH))
if (len(CLANG_FLAGS) != 117 or len(set(CLANG_FLAGS)) != 117
        or set(CLANG_FLAGS) != set(read_flags(ROOT / "clang_tuning_flags.txt"))):
    raise ValueError("The LLVM order must be a permutation of the 117 candidate passes")
if len(GCC_FLAGS) != 126 or len(set(GCC_FLAGS)) != 126:
    raise ValueError("Expected 126 distinct GCC options")


def canonical_flags(flags):
    if isinstance(flags, str):
        flags = flags.split()
    chosen = {"--" + flag.strip().lstrip("-") for flag in flags}
    unknown = chosen.difference(CLANG_FLAGS)
    if unknown:
        raise ValueError(f"Unknown LLVM passes: {sorted(unknown)}")
    return [flag for flag in CLANG_FLAGS if flag in chosen]


def positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


class TuningRun:
    def __init__(self, project, technique, compiler, objective, budget=DEFAULT_BUDGET,
                 constrained=False):
        if compiler not in ("gcc", "clang") or objective not in ("size", "time"):
            raise ValueError("Invalid compiler or objective")
        if constrained and (compiler, objective) not in (("gcc", "time"), ("clang", "size")):
            raise ValueError("Constraints require GCC/time or Clang/size")
        self.budget = float(budget)
        if not math.isfinite(self.budget) or self.budget < 0:
            raise ValueError("Invalid search budget")
        self.constrained = constrained
        self.metadata = dict(project=project, technique=technique, compiler=compiler,
                             objective=objective, constrained=constrained, budget=self.budget,
                             run=int(os.environ.get("TUNING_RUN", 1)))
        self.best = None
        self.started = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self.started

    def expired(self):
        return self.elapsed() >= self.budget

    def consider(self, flags, ratio, secondary_ratio=None, elapsed=None):
        elapsed = self.elapsed() if elapsed is None else elapsed
        if not 0 <= elapsed <= self.budget or not positive(ratio):
            return False
        if self.constrained and (not positive(secondary_ratio) or secondary_ratio <= 1):
            return False
        if self.best is not None:
            if ratio < self.best["ratio"]:
                return False
            if ratio == self.best["ratio"] and elapsed >= self.best["elapsed"]:
                return False
        if isinstance(flags, str):
            flags = flags.split()
        if self.metadata["compiler"] == "clang":
            flags = canonical_flags(flags)
        self.best = dict(flags=list(flags), ratio=ratio, secondary_ratio=secondary_ratio,
                         elapsed=elapsed)
        return True

    def finish(self, *, measurement_failed=False):
        row = dict(self.metadata, flags=None, ratio=None, secondary_ratio=None, elapsed=None,
                   status="no_feasible" if self.constrained and not measurement_failed else "no_result")
        if self.best is not None:
            row.update(self.best, status="ok")
        target = os.environ.get("TUNING_RESULTS")
        if target:
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        return row
