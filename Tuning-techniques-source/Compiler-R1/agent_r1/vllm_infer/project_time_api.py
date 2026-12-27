from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from study_protocol import CLANG_FLAGS_PATH, canonical_flags

from agent_r1.vllm_infer.binsize_api import (
    AbsolutePathRecorder,
    _filename_to_project,
    compileProject,
)


_LOCK_FILE = Path(os.environ.get("PROJECT_TIME_LOCK", "/tmp/compiler_r1_project_time.lock"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tuning_flags(path: Path = CLANG_FLAGS_PATH) -> List[str]:
    flags = [line.strip() for line in path.read_text().splitlines()]
    return [flag for flag in flags if flag and not flag.startswith("#")]


def normalize_candidate_flags(flags: Iterable[str]) -> List[str]:
    requested = [flag.strip() for flag in flags]
    if len(requested) == 1 and requested[0] in ("-O3", "--O3", "-Oz", "--Oz"):
        return ["-" + requested[0].lstrip("-")]
    if not requested:
        raise ValueError("candidate pass sequence is empty")
    return canonical_flags(requested)


@contextlib.contextmanager
def _exclusive_project_lock() -> Iterable[None]:
    _LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK_FILE.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _project_family(project: str) -> str:
    if project.startswith("cbench_"):
        return "cbench"
    if project.startswith("polybench_"):
        return "polybench"
    if project.startswith("cpu2017_"):
        return "cpu2017"
    if project.startswith("others_"):
        return "others"
    raise ValueError(f"unsupported benchmark project: {project}")


def _fresh_elf_build(project: str, flags: Sequence[str]) -> Dict[str, Any]:
    canonical = normalize_candidate_flags(flags)
    paths = AbsolutePathRecorder()
    family = _project_family(project)
    run_dir = Path(paths.project_name_to_runpath[project])
    exe_path = Path(paths.project_name_to_exepath[project])
    build_dir = run_dir / ".clang-pass-build"
    optimized_bc = build_dir / "optimized.bc"
    linked_bc = build_dir / "linked.bc"

    for artifact in (exe_path, optimized_bc, linked_bc):
        try:
            artifact.unlink()
        except FileNotFoundError:
            pass

    started_ns = time.time_ns()
    result = compileProject(project, " ".join(canonical), paths.to_tune_clang_path)
    finished_ns = time.time_ns()
    if result is False:
        raise RuntimeError(f"compileProject failed for {project}: {canonical}")
    if not exe_path.is_file():
        raise RuntimeError(f"fresh executable was not created: {exe_path}")
    stat = exe_path.stat()
    if stat.st_mtime_ns < started_ns:
        raise RuntimeError("executable predates requested build")
    with exe_path.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise RuntimeError(f"build product is not ELF: {exe_path}")

    llvm_artifact: Optional[Path] = None
    if family != "cpu2017":
        llvm_artifact = optimized_bc
        if not llvm_artifact.is_file():
            raise RuntimeError(f"expected LLVM artifact missing: {llvm_artifact}")
        if llvm_artifact.stat().st_mtime_ns < started_ns:
            raise RuntimeError("LLVM artifact predates requested build")

    return {
        "project": project,
        "family": family,
        "requested_flags": list(flags),
        "canonical_flags": canonical,
        "build_flags": canonical,
        "compiler": paths.to_tune_clang_path,
        "build_started_ns": started_ns,
        "build_finished_ns": finished_ns,
        "executable": str(exe_path),
        "executable_size": stat.st_size,
        "executable_mtime_ns": stat.st_mtime_ns,
        "executable_sha256": _sha256(exe_path),
        "llvm_artifact": str(llvm_artifact) if llvm_artifact else None,
        "llvm_artifact_sha256": _sha256(llvm_artifact) if llvm_artifact else None,
        "run_dir": str(run_dir),
    }


def _command_for_project(project: str) -> Tuple[List[str], Optional[str]]:
    if project.startswith("cbench_"):
        output_names = {
            "cbench_consumer_jpeg_c": "output_large_encode.jpeg",
            "cbench_consumer_jpeg_d": "output_large_decode.ppm",
            "cbench_network_dijkstra": "output_large.dat",
            "cbench_security_blowfish_d": "output_large.txt",
            "cbench_security_blowfish_e": "output_large.enc",
            "cbench_security_rijndael_e": "output_large.enc",
        }
        return ["./__run", "1"], output_names.get(project, "ftmp_out")
    if project.startswith("polybench_"):
        return ["./a.out"], None
    if project == "others_coremark":
        return ["./coremark.exe", "0x0", "0x0", "0x66", "50000", "7", "1", "2000"], None
    if project == "others_lulesh":
        return ["./lulesh2.0", "-s", "30"], None
    if project == "others_minife":
        return ["./miniFE.x", "nx=50", "ny=50", "nz=50"], None
    raise ValueError(f"no direct-run command for {project}")


_DYNAMIC_OUTPUT = re.compile(
    r"(?i)(time|seconds?|ticks|iterations/sec|performance|rate|grind|mflops|bandwidth|rusage)"
)


def _normalized_output(project: str, stdout: bytes, stderr: bytes, file_data: bytes) -> bytes:
    data = file_data if project.startswith("cbench_") else stdout + b"\n" + stderr
    lines = data.decode("utf-8", errors="replace").splitlines()
    if project == "others_coremark":
        keep = re.compile(
            r"(?i)^(CoreMark Size|seedcrc|\[0\]crc(?:list|matrix|state|final)|Correct operation validated)"
        )
        lines = [line.strip() for line in lines if keep.search(line.strip())]
        if not any("crcfinal" in line.lower() for line in lines):
            raise RuntimeError("CoreMark produced no final workload CRC")
        data = ("\n".join(lines) + "\n").encode()
    elif project == "others_lulesh":
        keep = re.compile(
            r"(?i)^(Problem size|MPI tasks|Iteration count|Final Origin Energy|"
            r"MaxAbsDiff|TotalAbsDiff|MaxRelDiff)\s*="
        )
        lines = [line.strip() for line in lines if keep.search(line.strip())]
        data = ("\n".join(lines) + "\n").encode()
    elif project.startswith("others_"):
        data = ("\n".join(line for line in lines if not _DYNAMIC_OUTPUT.search(line)) + "\n").encode()
    return data


def _run_direct_once(project: str, run_dir: Path, timeout: int) -> Tuple[float, str, int]:
    command, output_name = _command_for_project(project)
    output_path = run_dir / output_name if output_name else None
    if output_path:
        try:
            output_path.unlink()
        except FileNotFoundError:
            pass
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=run_dir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"benchmark exited {completed.returncode}: {' '.join(command)}")
    file_data = b""
    if output_path:
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"benchmark produced no non-empty {output_name}")
        file_data = output_path.read_bytes()
    normalized = _normalized_output(project, completed.stdout, completed.stderr, file_data)
    if not normalized.strip():
        raise RuntimeError("benchmark produced no correctness-checkable output")
    return elapsed, hashlib.sha256(normalized).hexdigest(), len(normalized)


def _spec_command(project: str) -> str:
    spec = project[len("cpu2017_"):]
    cfg = f"{project}_clang_myconfig.cfg"
    return (
        f"source shrc && runcpu --config={cfg} --threads=1 --tune=peak "
        f"--size=train --action=run {spec}"
    )


def _run_spec_once(project: str, run_dir: Path, timeout: int) -> Tuple[float, str, int]:
    command = _spec_command(project)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=run_dir,
        shell=True,
        executable=AbsolutePathRecorder().bash_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    elapsed = time.perf_counter() - started
    text = completed.stdout.decode("utf-8", errors="replace")
    if completed.returncode != 0 or re.search(r"(?i)\b(error|failed|failure)\b", text):
        raise RuntimeError(f"SPEC run failed for {project}")
    stable = "\n".join(line for line in text.splitlines() if not _DYNAMIC_OUTPUT.search(line))
    return elapsed, hashlib.sha256(stable.encode()).hexdigest(), len(stable)


def _measure_build(
    build: Dict[str, Any],
    expected_output_sha256: Optional[str],
    warmups: int,
    timed_runs: int,
    timeout: int,
) -> Tuple[Dict[str, Any], str]:
    project = build["project"]
    run_dir = Path(build["run_dir"])
    runner = _run_spec_once if project.startswith("cpu2017_") else _run_direct_once
    observed_hash: Optional[str] = None
    output_size = 0
    for _ in range(warmups):
        _, current_hash, output_size = runner(project, run_dir, timeout)
        if expected_output_sha256 and current_hash != expected_output_sha256:
            raise RuntimeError("warmup output differs from -O3 reference output")
        observed_hash = current_hash
    samples: List[float] = []
    for _ in range(timed_runs):
        elapsed, current_hash, output_size = runner(project, run_dir, timeout)
        if expected_output_sha256 and current_hash != expected_output_sha256:
            raise RuntimeError("timed output differs from -O3 reference output")
        if observed_hash and current_hash != observed_hash:
            raise RuntimeError("benchmark output changed between repeated runs")
        observed_hash = current_hash
        samples.append(elapsed)
    if not samples or observed_hash is None:
        raise RuntimeError("no successful benchmark timing samples")
    mean = statistics.mean(samples)
    return {
        "command": _spec_command(project) if project.startswith("cpu2017_") else " ".join(_command_for_project(project)[0]),
        "warmups": warmups,
        "timed_runs": timed_runs,
        "samples_s": samples,
        "median_s": statistics.median(samples),
        "mean_s": mean,
        "min_s": min(samples),
        "max_s": max(samples),
        "cv_pct": (statistics.pstdev(samples) / mean * 100.0) if len(samples) > 1 and mean else 0.0,
        "all_exit_codes_zero": True,
        "normalized_output_size": output_size,
        "normalized_output_sha256": observed_hash,
    }, observed_hash


def evaluate_project_time_vs_o3(
    filename: str,
    candidate_flags: Iterable[str],
    warmups: int = 1,
    timed_runs: int = 5,
    timeout: int = 300,
) -> Dict[str, Any]:
    project = _filename_to_project(filename)
    if project is None:
        raise ValueError(f"cannot map ll_input filename to benchmark project: {filename}")
    candidate = normalize_candidate_flags(candidate_flags)
    if candidate == ["-O3"]:
        return {
            "status": "success", "filename": filename, "project": project,
            "candidate": {"flags": candidate}, "improvement_vs_o3": 0.0,
            "improvement_vs_o3_pct": 0.0, "fallback": True,
        }
    with _exclusive_project_lock():
        baseline_build = _fresh_elf_build(project, ["-O3"])
        baseline_run, reference_hash = _measure_build(
            baseline_build, None, warmups, timed_runs, timeout
        )
        candidate_build = _fresh_elf_build(project, candidate)
        candidate_run, candidate_hash = _measure_build(
            candidate_build, reference_hash, warmups, timed_runs, timeout
        )
    if candidate_hash != reference_hash:
        raise RuntimeError("candidate output does not match -O3 reference output")
    baseline_time = baseline_run["median_s"]
    candidate_time = candidate_run["median_s"]
    improvement = (baseline_time - candidate_time) / baseline_time
    return {
        "status": "success",
        "filename": filename,
        "project": project,
        "baseline": {"flags": ["-O3"], "build": baseline_build, "run": baseline_run},
        "candidate": {"flags": candidate, "build": candidate_build, "run": candidate_run},
        "correctness": {"same_normalized_output_sha256": True, "output_sha256": reference_hash},
        "improvement_vs_o3": improvement,
        "improvement_vs_o3_pct": improvement * 100.0,
    }


def write_result_json(result: Dict[str, Any], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, target)
