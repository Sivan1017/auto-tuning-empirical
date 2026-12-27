#!/usr/bin/env python3

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import pathlib
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT.parent))
from study_protocol import CLANG_FLAGS_PATH

DEFAULT_SOURCE = "/data/ningran/abstract_exp_result/CompilerDream/best_results.json"
DEFAULT_FLAGS = str(CLANG_FLAGS_PATH)
DEFAULT_IR_ROOT = "/data/ningran/auto-tuning-dataset/ll_input"
AUTOTUNE_DATASET_ROOT = "/data/ningran/auto-tuning-dataset"
AUTOTUNE_CLANG = "/data/ningran/llvm-project/build-10/bin/clang-10"
AUTOTUNE_LIBOMP_DIR = "/data/ningran/llvm-project/build/clang+llvm-9.0.0-x86_64-linux-gnu-ubuntu-18.04/lib"
CPU2017_EXE_NAME = {
    "600.perlbench_s": "perlbench_s",
    "602.gcc_s": "sgcc",
    "605.mcf_s": "mcf_s",
    "619.lbm_s": "lbm_s",
    "620.omnetpp_s": "omnetpp_s",
    "623.xalancbmk_s": "xalancbmk_s",
    "625.x264_s": "x264_s",
    "631.deepsjeng_s": "deepsjeng_s",
    "638.imagick_s": "imagick_s",
    "641.leela_s": "leela_s",
    "644.nab_s": "nab_s",
    "657.xz_s": "xz_s",
}
CPU2017_OPENMP_PROJECTS = {"619.lbm_s", "638.imagick_s", "644.nab_s", "657.xz_s"}
TERMINAL_STATUSES = {"ok", "invalid", "skipped"}


def _run_checked(args, timeout, description, cwd=None):
    result = subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    if result.returncode:
        stdout = result.stdout.decode(errors="replace")
        stderr = result.stderr.decode(errors="replace")
        detail = (stderr or stdout).strip()
        raise RuntimeError(
            f"{description} failed with exit code {result.returncode}: {detail[-4000:]}"
        )
    return result


def _optimize(input_ir, output_bc, opt_args, clang_path, timeout):
    opt = str(pathlib.Path(clang_path).resolve().parent / "opt")
    _run_checked(
        [opt, *opt_args, str(input_ir), "-o", str(output_bc)],
        timeout,
        f"opt {' '.join(opt_args) if opt_args else '<empty pipeline>'}",
    )


def _build(input_bc, dataset, project, paths, clang_path, timeout):
    clang = clang_path
    if dataset == "others" and project in ("lulesh", "minife"):
        clang = str(pathlib.Path(clang_path).resolve().parent / "clang++")
    link_flags = ["-no-pie", "-lm", "-lpthread", "-lstdc++"]
    if dataset == "cbench" and project in ("consumer_mad", "office_ghostscript"):
        link_flags.append("-lz")
    if dataset == "cpu2017":
        link_flags.append("-lz")
        if project in CPU2017_OPENMP_PROJECTS:
            link_flags.extend([
                f"-L{AUTOTUNE_LIBOMP_DIR}",
                f"-Wl,-rpath,{AUTOTUNE_LIBOMP_DIR}",
                "-lomp",
            ])
    _run_checked(
        [clang, str(input_bc), *link_flags, "-o", paths["exe"]],
        timeout,
        f"link {dataset}__{project}",
    )
    exe = pathlib.Path(paths["exe"])
    if not exe.is_file():
        raise RuntimeError(f"link reported success but executable is missing: {exe}")
    return exe


def _shell(command):
    return ["/bin/bash", "-lc", command]


def _autotune_run_args(dataset, project, paths):
    run_dir = shlex.quote(paths["run_dir"])
    if dataset == "polybench":
        return _shell(f"cd {run_dir} && ./a.out 2>output.txt")
    if dataset == "cbench":
        return _shell(f"cd {run_dir} && ./__run 1")
    if dataset == "others":
        commands = {
            "coremark": "./coremark.exe 0x0 0x0 0x66 0 7 1 2000",
            "lulesh": "./lulesh2.0 -s 30",
            "minife": "./miniFE.x nx=50 ny=50 nz=50",
        }
        return _shell(f"cd {run_dir} && {commands[project]}")
    if dataset == "cpu2017":
        return [
            str(pathlib.Path(paths["spec_base"]) / "bin" / "specinvoke"),
            "-d", paths["run_dir"],
            "-f", "speccmds.cmd",
            "-q",
            "-e", "speccmds.err",
            "-o", "speccmds.stdout",
        ]
    raise ValueError(f"Unsupported project: {dataset}__{project}")


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def atomic_json(path, value):
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load_canonical_flags(path):
    flags = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            value = line.strip()
            if value and not value.startswith("#"):
                flags.append("-" + value.lstrip("-"))
    if len(flags) != 117 or len(flags) != len(set(flags)):
        raise ValueError(
            f"Expected 117 unique canonical flags, found {len(flags)} "
            f"entries and {len(set(flags))} unique entries in {path}"
        )
    return flags


def canonicalize_sequence(source_sequence, canonical_flags):
    normalized = ["-" + value.lstrip("-") for value in source_sequence]
    requested = set(normalized)
    canonical_set = set(canonical_flags)
    enabled = [flag for flag in canonical_flags if flag in requested]
    ignored = sorted(requested - canonical_set)
    return enabled, ignored


def strict_project_paths(dataset, project):
    if dataset != "cpu2017":
        root = pathlib.Path(AUTOTUNE_DATASET_ROOT)
        if dataset == "polybench":
            return {
                "project_name": f"polybench_{project}",
                "run_dir": str(root / "polyBench"),
                "exe": str(root / "polyBench" / "a.out"),
            }
        if dataset == "cbench":
            run_dir = root / "cBench" / project / "src"
            return {
                "project_name": f"cbench_{project}",
                "run_dir": str(run_dir),
                "exe": str(run_dir / "a.out"),
            }
        if dataset == "others":
            rel = {
                "coremark": ("coremark", "coremark.exe"),
                "lulesh": ("LULESH", "lulesh2.0"),
                "minife": ("miniFE-2.1.0/ref/src", "miniFE.x"),
            }[project]
            run_dir = root / "others" / rel[0]
            return {
                "project_name": f"others_{project}",
                "run_dir": str(run_dir),
                "exe": str(run_dir / rel[1]),
            }
        raise ValueError(f"Unsupported dataset: {dataset}")

    spec_base = pathlib.Path(AUTOTUNE_DATASET_ROOT) / "cpu2017"
    run_dir = (
        spec_base
        / "benchspec"
        / "CPU"
        / project
        / "run"
        / "run_peak_train_mytest-m64.0000"
    )
    if not run_dir.is_dir():
        raise FileNotFoundError(f"CPU2017 train run directory is missing: {run_dir}")
    if not (run_dir / "speccmds.cmd").is_file():
        raise FileNotFoundError(f"CPU2017 train speccmds.cmd is missing: {run_dir}")
    exe_name = CPU2017_EXE_NAME[project]
    return {
        "project_name": f"cpu2017_{project}",
        "run_dir": str(run_dir),
        "exe": str(run_dir / f"{exe_name}_peak.mytest-m64"),
        "spec_base": str(spec_base),
    }


def observable_file(dataset, paths):
    if dataset == "polybench":
        return pathlib.Path(paths["run_dir"]) / "output.txt"
    return None


def run_once(dataset, project, paths, timeout):
    command = _autotune_run_args(dataset, project, paths)
    cwd = paths["run_dir"] if dataset == "cpu2017" else None
    observed = observable_file(dataset, paths)
    if observed and observed.exists():
        observed.unlink()
    start = time.perf_counter()
    result = _run_checked(
        command,
        timeout,
        f"run {dataset}__{project}",
        cwd=cwd,
    )
    elapsed = time.perf_counter() - start
    observed_hash = sha256_file(observed) if observed and observed.is_file() else None
    return {
        "seconds": elapsed,
        "stdout_sha256": sha256_bytes(result.stdout),
        "stderr_sha256": sha256_bytes(result.stderr),
        "observable_sha256": observed_hash,
    }


def install_executable(snapshot, destination):
    shutil.copy2(snapshot, destination)


def measure_one(item, flags, args):
    benchmark = item["benchmark"]
    dataset, project = benchmark.split("__", 1)
    ir_path = pathlib.Path(args.ir_root) / dataset / f"{benchmark}.ll"
    if not ir_path.is_file():
        raise FileNotFoundError(f"Merged project IR is missing: {ir_path}")
    paths = strict_project_paths(dataset, project)
    fixed_exe = pathlib.Path(paths["exe"])
    fixed_exe.parent.mkdir(parents=True, exist_ok=True)
    original_existed = fixed_exe.is_file()

    with tempfile.TemporaryDirectory(prefix=f"size-to-time-{dataset}-{project}-") as tmp_name:
        tmp = pathlib.Path(tmp_name)
        original_exe = tmp / "original.exe"
        baseline_bc = tmp / "baseline_O3.bc"
        baseline_exe = tmp / "baseline_O3.exe"
        candidate_bc = tmp / "candidate_size_sequence.bc"
        candidate_exe = tmp / "candidate_size_sequence.exe"
        if original_existed:
            shutil.copy2(fixed_exe, original_exe)

        try:
            print(f"  compiling baseline: opt -O3", flush=True)
            _optimize(ir_path, baseline_bc, ["-O3"], AUTOTUNE_CLANG, args.build_timeout)
            _build(
                baseline_bc, dataset, project, paths, AUTOTUNE_CLANG,
                args.build_timeout,
            )
            shutil.copy2(fixed_exe, baseline_exe)
            print(f"  baseline executable ready: {fixed_exe}", flush=True)

            print(f"  compiling candidate: {len(flags)} canonical flags", flush=True)
            _optimize(ir_path, candidate_bc, flags, AUTOTUNE_CLANG, args.build_timeout)
            _build(
                candidate_bc, dataset, project, paths, AUTOTUNE_CLANG,
                args.build_timeout,
            )
            shutil.copy2(fixed_exe, candidate_exe)
            print(f"  candidate executable ready: {fixed_exe}", flush=True)

            warmups = {"baseline_O3": [], "candidate_size_sequence": []}
            for _ in range(args.warmups):
                install_executable(baseline_exe, fixed_exe)
                warmups["baseline_O3"].append(
                    run_once(dataset, project, paths, args.run_timeout)["seconds"]
                )
                install_executable(candidate_exe, fixed_exe)
                warmups["candidate_size_sequence"].append(
                    run_once(dataset, project, paths, args.run_timeout)["seconds"]
                )

            samples = {"baseline_O3": [], "candidate_size_sequence": []}
            details = {"baseline_O3": [], "candidate_size_sequence": []}
            for pair_index in range(args.repeats):
                variants = (
                    (("baseline_O3", baseline_exe),
                     ("candidate_size_sequence", candidate_exe))
                    if pair_index % 2 == 0
                    else (("candidate_size_sequence", candidate_exe),
                          ("baseline_O3", baseline_exe))
                )
                for label, snapshot in variants:
                    install_executable(snapshot, fixed_exe)
                    detail = run_once(dataset, project, paths, args.run_timeout)
                    details[label].append(detail)
                    samples[label].append(detail["seconds"])
                print(
                    f"  measured pair {pair_index + 1}/{args.repeats}: "
                    f"O3={samples['baseline_O3'][-1]:.6f}s, "
                    f"candidate={samples['candidate_size_sequence'][-1]:.6f}s",
                    flush=True,
                )

            baseline_median = float(statistics.median(samples["baseline_O3"]))
            candidate_median = float(
                statistics.median(samples["candidate_size_sequence"])
            )
            if baseline_median <= 0 or candidate_median <= 0:
                raise RuntimeError("A non-positive runtime measurement was produced")

            baseline_observables = {
                detail["observable_sha256"] for detail in details["baseline_O3"]
                if detail["observable_sha256"] is not None
            }
            candidate_observables = {
                detail["observable_sha256"]
                for detail in details["candidate_size_sequence"]
                if detail["observable_sha256"] is not None
            }
            observable_match = (
                baseline_observables == candidate_observables
                if baseline_observables or candidate_observables
                else None
            )
            if observable_match is False:
                raise RuntimeError(
                    "Baseline and candidate produced different observable output hashes"
                )

            return {
                "status": "ok",
                "finished_at": now_iso(),
                "source_ir": str(ir_path),
                "run_dir": paths["run_dir"],
                "input_scale": "train" if dataset == "cpu2017" else "project_harness",
                "time_metric": "median(-O3 runtime) / median(size-sequence runtime)",
                "repeats": args.repeats,
                "warmups_per_variant": args.warmups,
                "warmup_samples_sec": warmups,
                "baseline_O3_samples_sec": samples["baseline_O3"],
                "candidate_samples_sec": samples["candidate_size_sequence"],
                "baseline_O3_median_sec": baseline_median,
                "candidate_median_sec": candidate_median,
                "time_speedup_vs_O3": baseline_median / candidate_median,
                "baseline_exe_sha256": sha256_file(baseline_exe),
                "candidate_exe_sha256": sha256_file(candidate_exe),
                "run_details": details,
                "observable_output_match": observable_match,
                "alternating_order": True,
            }
        finally:
            if original_existed and original_exe.is_file():
                shutil.copy2(original_exe, fixed_exe)
            elif not original_existed and fixed_exe.exists():
                fixed_exe.unlink()


def write_views(output_dir, source_items, results, config):
    atomic_json(output_dir / "results.json", results)
    ordered = [(item["benchmark"], results.get(item["benchmark"], {})) for item in source_items]
    csv_tmp = output_dir / "summary.csv.tmp"
    with open(csv_tmp, "w", encoding="utf-8", newline="") as stream:
        fields = [
            "benchmark", "status", "size_score_vs_Oz", "num_enabled_flags",
            "baseline_O3_median_sec", "candidate_median_sec",
            "time_speedup_vs_O3", "input_scale", "optimization_sequence",
            "error_or_reason",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for benchmark, value in ordered:
            writer.writerow({
                "benchmark": benchmark,
                "status": value.get("status", "pending"),
                "size_score_vs_Oz": value.get("size_score_vs_Oz", ""),
                "num_enabled_flags": value.get("num_enabled_flags", ""),
                "baseline_O3_median_sec": value.get("baseline_O3_median_sec", ""),
                "candidate_median_sec": value.get("candidate_median_sec", ""),
                "time_speedup_vs_O3": value.get("time_speedup_vs_O3", ""),
                "input_scale": value.get("input_scale", ""),
                "optimization_sequence": " ".join(value.get("optimization_sequence", [])),
                "error_or_reason": value.get("error", value.get("reason", "")),
            })
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(csv_tmp, output_dir / "summary.csv")

    ok_values = [value for _, value in ordered if value.get("status") == "ok"]
    positives = [
        {
            "benchmark": benchmark,
            "time_speedup_vs_O3": value["time_speedup_vs_O3"],
            "size_score_vs_Oz": value["size_score_vs_Oz"],
            "num_enabled_flags": value["num_enabled_flags"],
            "optimization_sequence": value["optimization_sequence"],
        }
        for benchmark, value in ordered
        if value.get("status") == "ok" and value["time_speedup_vs_O3"] > 1.0
    ]
    statuses = {}
    for _, value in ordered:
        status = value.get("status", "pending")
        statuses[status] = statuses.get(status, 0) + 1
    geomean = None
    if ok_values:
        geomean = math.exp(
            sum(math.log(value["time_speedup_vs_O3"]) for value in ok_values)
            / len(ok_values)
        )
    atomic_json(output_dir / "time_positive_sequences.json", positives)
    atomic_json(output_dir / "summary.json", {
        "updated_at": now_iso(),
        "metric": "median(-O3 runtime) / median(size-sequence runtime)",
        "total_benchmarks": len(source_items),
        "status_counts": statuses,
        "completed": sum(statuses.get(s, 0) for s in TERMINAL_STATUSES),
        "time_speedup_gt_1_count": len(positives),
        "geomean_time_speedup_vs_O3_of_ok_results": geomean,
        "config": config,
    })


def parse_args():
    parser = argparse.ArgumentParser(
        description="Post-hoc diagnostic only: time previously selected size winners, not a tuning run."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--canonical-flags", default=DEFAULT_FLAGS)
    parser.add_argument("--ir-root", default=DEFAULT_IR_ROOT)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--build-timeout", type=float, default=3600)
    parser.add_argument("--run-timeout", type=float, default=3600)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.repeats <= 0 or args.warmups < 0:
        raise ValueError("repeats must be positive and warmups must be non-negative")
    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = open(output_dir / "run.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another evaluator already owns {output_dir}/run.lock") from exc
    lock_stream.write(f"pid={os.getpid()} started_at={now_iso()}\n")
    lock_stream.flush()

    def stop_handler(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)

    with open(args.source, encoding="utf-8") as stream:
        source_items = json.load(stream)
    if not isinstance(source_items, list):
        raise TypeError("The source result file must contain a JSON list")
    canonical_flags = load_canonical_flags(args.canonical_flags)
    results_path = output_dir / "results.json"
    if results_path.is_file():
        with open(results_path, encoding="utf-8") as stream:
            results = json.load(stream)
    else:
        results = {}
    config = {
        "purpose": "posthoc_diagnostic_only",
        "source": str(pathlib.Path(args.source).resolve()),
        "canonical_flags": str(pathlib.Path(args.canonical_flags).resolve()),
        "canonical_flag_count": len(canonical_flags),
        "sequence_policy": "membership from Size-best result; fixed canonical 117 order",
        "cpu2017_input": "strict train; no test fallback",
        "baseline": "opt -O3",
        "metric": "median(-O3 runtime) / median(size-sequence runtime)",
        "repeats": args.repeats,
        "warmups_per_variant": args.warmups,
        "build_timeout_sec_per_command": args.build_timeout,
        "run_timeout_sec_per_command": args.run_timeout,
        "started_or_resumed_at": now_iso(),
    }
    atomic_json(output_dir / "config.json", config)
    write_views(output_dir, source_items, results, config)
    print(json.dumps(config, ensure_ascii=False), flush=True)

    attempted = 0
    for index, item in enumerate(source_items, 1):
        benchmark = item["benchmark"]
        old_status = results.get(benchmark, {}).get("status")
        if old_status in TERMINAL_STATUSES or (
            old_status == "failed" and not args.retry_failed
        ):
            print(f"[{index}/{len(source_items)}] {benchmark}: resume skip ({old_status})", flush=True)
            continue
        if args.limit is not None and attempted >= args.limit:
            break
        attempted += 1
        size_result = item.get("size", {})
        if size_result.get("status") != "ok":
            results[benchmark] = {
                "status": "skipped",
                "finished_at": now_iso(),
                "reason": "No valid final Size-best sequence is available",
                "source_size_status": size_result.get("status"),
            }
            write_views(output_dir, source_items, results, config)
            print(f"[{index}/{len(source_items)}] {benchmark}: skipped (no Size sequence)", flush=True)
            continue

        source_sequence = size_result.get("optimization_sequence") or []
        sequence, ignored = canonicalize_sequence(source_sequence, canonical_flags)
        common = {
            "started_at": now_iso(),
            "size_score_vs_Oz": size_result.get("reduction_vs_Oz"),
            "source_num_enabled_flags": len(source_sequence),
            "num_enabled_flags": len(sequence),
            "source_optimization_sequence": source_sequence,
            "optimization_sequence": sequence,
            "ignored_noncanonical_flags": ignored,
            "sequence_order": "117 canonical fixed order",
        }
        results[benchmark] = {"status": "in_progress", **common}
        write_views(output_dir, source_items, results, config)
        print(
            f"[{index}/{len(source_items)}] {benchmark}: start, "
            f"{len(sequence)} flags ({len(ignored)} ignored)",
            flush=True,
        )
        try:
            measured = measure_one(item, sequence, args)
            results[benchmark] = {**common, **measured}
            print(
                f"[{index}/{len(source_items)}] {benchmark}: ok, "
                f"time speedup={measured['time_speedup_vs_O3']:.6f}",
                flush=True,
            )
        except Exception as exc:
            results[benchmark] = {
                "status": "failed",
                "finished_at": now_iso(),
                **common,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            print(
                f"[{index}/{len(source_items)}] {benchmark}: FAILED: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        write_views(output_dir, source_items, results, config)

    write_views(output_dir, source_items, results, config)
    print(f"finished at {now_iso()}", flush=True)


if __name__ == "__main__":
    main()
