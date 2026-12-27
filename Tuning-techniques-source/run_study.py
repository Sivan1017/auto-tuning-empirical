import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess

from study_protocol import CLANG_FLAGS, GCC_FLAGS, DEFAULT_BUDGET, positive


RUNS = range(1, 6)


def launch(command, output, seed):
    if not command:
        raise ValueError("Specify the tuning command after --")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    files = []
    for index in RUNS:
        folder = output / f"run-{index}"
        folder.mkdir()
        path = folder / "results.jsonl"
        env = dict(os.environ, TUNING_RESULTS=str(path), TUNING_RUN=str(index),
                   TUNING_SEED=str(seed + index - 1))
        args = [arg.replace("{run}", str(index)).replace("{run_dir}", str(folder))
                for arg in command]
        subprocess.run(args, env=env, check=True)
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Run {index} did not produce any project measurements")
        files.append(path)
    return files


def load_records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def flag_states(row):
    flags = set(row["flags"])
    if row["compiler"] == "clang":
        if flags.difference(CLANG_FLAGS):
            raise ValueError("Unexpected LLVM flag")
        return {f: f in flags for f in CLANG_FLAGS}
    states = {}
    for flag in GCC_FLAGS:
        negative = "-fno-" + flag[2:]
        if (flag in flags) == (negative in flags):
            raise ValueError(f"Missing or ambiguous GCC flag state: {flag}")
        states[flag] = flag in flags
    return states


def flag_differences(rows):
    groups = ([], [])
    for row in rows:
        if row["status"] == "ok":
            groups[int(row["ratio"] > 1)].append(flag_states(row))
    other, both = groups
    if not other or not both:
        return {}
    return {f: 100 * (statistics.mean(r[f] for r in both) -
                      statistics.mean(r[f] for r in other)) for f in both[0]}


def summarize(rows):
    settings = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["compiler"], row["objective"], row["constrained"], row["technique"])
        index = row["run"]
        trials = settings[key][row["project"]]
        if index not in RUNS or index in trials:
            raise ValueError(f"Invalid or duplicate run {index}: {key}, {row['project']}")
        if row["budget"] != DEFAULT_BUDGET:
            raise ValueError("Study summaries require a 5000 second search budget")
        if row["status"] == "ok":
            if not positive(row["ratio"]) or not 0 <= row["elapsed"] <= row["budget"]:
                raise ValueError("Invalid or out-of-budget result")
            if row["constrained"] and (not positive(row["secondary_ratio"]) or row["secondary_ratio"] <= 1):
                raise ValueError("Infeasible result labeled as successful")
        elif not row["constrained"] or row["status"] != "no_feasible":
            raise ValueError(f"Incomplete measurement: {key}, {row['project']}, run {index}")
        trials[index] = row
    if not settings:
        raise ValueError("No measurements")

    summary = []
    gaps = defaultdict(list)
    cohorts = {}
    for key, by_project in sorted(settings.items()):
        compiler, objective, constrained, technique = key
        if cohorts.setdefault(key[:3], set(by_project)) != set(by_project):
            raise ValueError(f"Different project sets in {key[:3]}")
        for project, trials in by_project.items():
            if set(trials) != set(RUNS):
                raise ValueError(f"Missing independent runs for {key}, {project}")
        item = dict(compiler=compiler, objective=objective, constrained=constrained,
                    technique=technique, projects=len(by_project))
        if constrained:
            trials = [row for runs in by_project.values() for row in runs.values()]
            valid = [row for row in trials if row["status"] == "ok"]
            both = sum(row["ratio"] > 1 for row in valid)
            item.update(mean_feasible_projects=len(valid) / len(RUNS),
                        mean_both_improved_projects=both / len(RUNS),
                        both_improved_rate=both / len(trials))
            gaps[compiler].append(flag_differences(valid))
        else:
            averages = {p: statistics.mean(r["ratio"] for r in runs.values())
                        for p, runs in by_project.items()}
            suites = defaultdict(list)
            for project, value in averages.items():
                suites[project.split("_", 1)[0]].append(value)
            item.update(geomean=statistics.geometric_mean(averages.values()),
                        suites={s: statistics.geometric_mean(v) for s, v in suites.items()},
                        project_ratios=averages)
            if technique not in ("Compiler-R1", "CompilerDream"):
                times = [statistics.mean(r["elapsed"] for r in runs.values())
                         for runs in by_project.values()]
                cuts = (statistics.quantiles(times, n=100, method="inclusive")
                        if len(times) > 1 else times * 99)
                item["convergence_seconds"] = {f"P{k}": cuts[k - 1] for k in (25, 50, 75, 90)}
        summary.append(item)

    associations = {}
    for compiler, techniques in gaps.items():
        if not all(techniques):
            associations[compiler] = None
            continue
        means = {f: statistics.mean(t[f] for t in techniques) for f in techniques[0]}
        associations[compiler] = [
            dict(flag=f, state="on" if gap > 0 else "off", difference_pp=abs(gap))
            for f, gap in sorted(means.items(), key=lambda pair: -abs(pair[1])) if gap
        ]
    return dict(settings=summary, flag_associations=associations)


def main():
    parser = argparse.ArgumentParser(
        description="Run five independent searches or combine their per-project JSONL records."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="Launch a study entry point in five fresh processes")
    run.add_argument("--output", type=Path, required=True, help="New experiment directory")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("command", nargs=argparse.REMAINDER,
                     help="Command after --; {run} and {run_dir} are substituted per trial")
    report = sub.add_parser("summarize")
    report.add_argument("files", nargs="+", type=Path, help="Per-run JSONL files")
    args = parser.parse_args()
    if args.action == "run":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        files = launch(command, args.output, args.seed)
    else:
        files = args.files
    result = json.dumps(summarize(load_records(files)), indent=2, allow_nan=False)
    if args.action == "run":
        (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
