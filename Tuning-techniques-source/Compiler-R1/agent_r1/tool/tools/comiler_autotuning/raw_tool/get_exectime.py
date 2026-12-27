import os
import signal
import time
import tempfile
import subprocess
import statistics
from typing import List, Optional

from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_instrcount import GenerateOptimizedLLCode


_CLANG10_PATH = "/data/ningran/llvm-project/build-10/bin/clang++"

_LINK_FLAGS = ["-no-pie", "-w", "-lm", "-lpthread"]

_RUN_TIMEOUT_SEC = 10

_COMPILE_TIMEOUT_SEC = 60

_WARMUP_RUNS = 0

_TIMED_RUNS_DEFAULT = 3

_TRIM_FRACTION = 0.10


def _compile_ir_to_executable(
    optimized_ir: str,
    work_dir: str,
) -> Optional[str]:
    ir_path = os.path.join(work_dir, "program.ll")
    exe_path = os.path.join(work_dir, "program")

    with open(ir_path, "w") as f:
        f.write(optimized_ir)

    cmd = [_CLANG10_PATH, ir_path, "-o", exe_path] + _LINK_FLAGS
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            timeout=_COMPILE_TIMEOUT_SEC,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None

    return exe_path if os.path.isfile(exe_path) else None


def _run_once(exe_path: str, work_dir: str) -> Optional[float]:
    proc = None
    try:
        start = time.perf_counter()
        proc = subprocess.Popen(
            [exe_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=work_dir,
            start_new_session=True,
        )
        retcode = proc.wait(timeout=_RUN_TIMEOUT_SEC)
        elapsed = time.perf_counter() - start
        if retcode == 0:
            return elapsed
        return None
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        return None
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        return None


def _trimmed_median(samples: List[float], trim_fraction: float = _TRIM_FRACTION) -> Optional[float]:
    if not samples:
        return None
    samples = sorted(samples)
    n = len(samples)
    k = int(n * trim_fraction)
    trimmed = samples[k : n - k] if n - 2 * k > 0 else samples
    return statistics.median(trimmed)


def _time_executable(exe_path: str, work_dir: str, n_timed: int = _TIMED_RUNS_DEFAULT) -> Optional[float]:
    for _ in range(_WARMUP_RUNS):
        _run_once(exe_path, work_dir)

    samples = []
    fail = 0
    for _ in range(n_timed):
        t = _run_once(exe_path, work_dir)
        if t is not None:
            samples.append(t)
        else:
            fail += 1
        if fail > n_timed // 2:
            return None

    return _trimmed_median(samples)


def get_exectime(ll_code: str, *opt_flags, llvm_tools_path: str = None) -> Optional[float]:
    if llvm_tools_path is None:
        raise ValueError("llvm_tools_path must be provided")

    optimized_ir = GenerateOptimizedLLCode(ll_code, opt_flags, llvm_tools_path)
    if not optimized_ir:
        return None

    with tempfile.TemporaryDirectory() as work_dir:
        exe_path = _compile_ir_to_executable(optimized_ir, work_dir)
        if exe_path is None:
            return None
        return _time_executable(exe_path, work_dir)


def get_overO3(ll_code: str, opt_flags: List[str], llvm_tools_path: str = None) -> float:
    current_time = get_exectime(ll_code, *opt_flags, llvm_tools_path=llvm_tools_path)
    baseline_time = get_exectime(ll_code, *["-O3"], llvm_tools_path=llvm_tools_path)

    if current_time is None or baseline_time is None or baseline_time == 0.0:
        return 0.0

    return (baseline_time - current_time) / baseline_time
