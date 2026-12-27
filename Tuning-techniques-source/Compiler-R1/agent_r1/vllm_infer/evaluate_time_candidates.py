#!/usr/bin/env python3

import argparse
import contextlib
import json
import time
from pathlib import Path

from agent_r1.vllm_infer import project_time_api as api


def measure(build, reference_hash, warmups, runs, timeout):
    return api._measure_build(build, reference_hash, warmups, runs, timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--screen-warmups", type=int, default=1)
    parser.add_argument("--screen-runs", type=int, default=3)
    parser.add_argument("--final-warmups", type=int, default=1)
    parser.add_argument("--final-runs", type=int, default=7)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--no-global-lock", action="store_true")
    parser.add_argument("--eligibility-results")
    parser.add_argument("--min-screen-ratio", type=float, default=1.0)
    args = parser.parse_args()

    source = []
    for input_name in args.input:
        source.extend(
            json.loads(line) for line in Path(input_name).read_text().splitlines() if line.strip()
        )
    if args.eligibility_results:
        previous = {
            row["filename"]: row
            for row in (
                json.loads(line)
                for line in Path(args.eligibility_results).read_text().splitlines()
                if line.strip()
            )
        }
        source = [
            row for row in source
            if previous.get(row["filename"], {}).get("status") == "success"
            and not previous[row["filename"]].get("strictly_better_than_o3")
        ]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if target.exists():
        completed = {json.loads(line)["filename"] for line in target.read_text().splitlines() if line.strip()}
    done_now = 0
    for row_index, row in enumerate(source):
        if args.max_records is not None and done_now >= args.max_records:
            break
        filename = row["filename"]
        if filename in completed:
            continue
        started = time.perf_counter()
        record = {
            "filename": filename, "samples_requested": row["samples_requested"],
            "responses_received": row["responses_received"],
            "candidates_unique": row["candidates_unique"],
            "inference_seconds": row["inference_seconds"],
            "screening": [], "ga_executed": False,
        }
        try:
            project = api._filename_to_project(filename)
            if project is None:
                raise RuntimeError("cannot map filename to project")
            candidates = []
            for raw in row["candidates"]:
                try:
                    normalized = api.normalize_candidate_flags(raw)
                except Exception as exc:
                    record["screening"].append({"flags": raw, "status": "invalid", "error": str(exc)})
                    continue
                if normalized not in candidates and normalized != ["-O3"]:
                    candidates.append(normalized)
            lock_context = contextlib.nullcontext() if args.no_global_lock else api._exclusive_project_lock()
            with lock_context:
                baseline_build = api._fresh_elf_build(project, ["-O3"])
                baseline_run, reference_hash = measure(
                    baseline_build, None, args.screen_warmups, args.screen_runs, args.timeout
                )
                baseline_median = baseline_run["median_s"]
                valid = []
                for flags in candidates:
                    item = {"flags": flags}
                    try:
                        build = api._fresh_elf_build(project, flags)
                        run, output_hash = measure(
                            build, reference_hash, args.screen_warmups, args.screen_runs, args.timeout
                        )
                        ratio = baseline_median / run["median_s"]
                        item.update({"status": "success", "run": run, "speedup_ratio": ratio})
                        valid.append((ratio, flags))
                    except Exception as exc:
                        item.update({"status": "failed", "error": str(exc)})
                    record["screening"].append(item)

                valid.sort(reverse=True, key=lambda value: value[0])
                screen_best = valid[0] if valid else None
                if screen_best is not None and screen_best[0] > args.min_screen_ratio:
                    best_flags = screen_best[1]
                    final_baseline_build = api._fresh_elf_build(project, ["-O3"])
                    final_baseline_run, final_hash = measure(
                        final_baseline_build, None, args.final_warmups, args.final_runs, args.timeout
                    )
                    final_candidate_build = api._fresh_elf_build(project, best_flags)
                    final_candidate_run, candidate_hash = measure(
                        final_candidate_build, final_hash, args.final_warmups, args.final_runs, args.timeout
                    )
                    if candidate_hash != final_hash:
                        raise RuntimeError("final candidate output differs from -O3")
                    final_ratio = final_baseline_run["median_s"] / final_candidate_run["median_s"]
                else:
                    best_flags = ["-O3"]
                    final_baseline_run = baseline_run
                    final_candidate_run = baseline_run
                    final_ratio = 1.0
                record.update({
                    "status": "success", "project": project,
                    "screen_baseline": baseline_run,
                    "screen_best_ratio": screen_best[0] if screen_best else None,
                    "best_pass_sequence": best_flags,
                    "baseline_run": final_baseline_run,
                    "candidate_run": final_candidate_run,
                    "speedup_ratio_o3_over_candidate": final_ratio,
                    "strictly_better_than_o3": final_ratio > 1.0,
                    "speedup_pct": (final_ratio - 1.0) * 100.0,
                })
        except Exception as exc:
            record.update({"status": "failed", "error": str(exc), "strictly_better_than_o3": False})
        record["evaluation_seconds"] = time.perf_counter() - started
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{row_index+1}/{len(source)}] {filename}: {record['status']} "
              f"speedup={record.get('speedup_ratio_o3_over_candidate')} "
              f"eval={record['evaluation_seconds']:.1f}s", flush=True)
        completed.add(filename)
        done_now += 1


if __name__ == "__main__":
    main()
