import os
import sys
import csv
import ast
import time
import queue
import subprocess
from pathlib import Path

csv.field_size_limit(sys.maxsize)

project_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project_root), str(project_root.parents[1])]

from study_protocol import CLANG_FLAGS_PATH, TuningRun, positive
from LLVMEnv.SearchMethods.ProjectEval import step1_filename_to_project
from LLVMEnv.SearchMethods.GA import LeverageSyner_GA_generic
from shell.ga_runtime import ensure_parallel_workspaces, run_paths

METRIC = os.environ.get('CFSAT_METRIC', 'time').strip().lower()
if METRIC not in {'time', 'size'}:
    raise SystemExit(f"CFSAT_METRIC 必须是 time 或 size,实际为 {METRIC!r}")
SIZE_TRAIN_ROOT = os.environ.get('CFSAT_SIZE_TRAIN_ROOT', project_root.parent / 'cfsat' / 'output')
if METRIC == 'time':
    LABEL_CSV = os.path.join(project_root, 'output', 'Phase4_llinput_Sel_Label.csv')
    PASSSEQ_CSV = os.path.join(project_root, 'output', 'Phase2_Cluspairs_Passseq.csv')
    EDGES_CSV = os.path.join(project_root, 'output', 'Phase2_Cluster_Synerpairs.csv')
    REFERENCE_FLAG = '-O3'
else:
    LABEL_CSV = os.path.join(project_root, 'output', 'Phase4_llinput_size_Sel_Label.csv')
    PASSSEQ_CSV = os.path.join(SIZE_TRAIN_ROOT, 'Phase2_Cluspairs_Passseq.csv')
    EDGES_CSV = os.path.join(SIZE_TRAIN_ROOT, 'Phase2_Cluster_Synerpairs.csv')
    REFERENCE_FLAG = '-Oz'
FLAGS117    = CLANG_FLAGS_PATH

GENERATIONS = int(os.environ.get('GA_GENERATIONS', '0'))
MAXPOP      = int(os.environ.get('GA_MAXPOP', '0'))
REPEAT      = int(os.environ.get('GA_REPEAT', '1'))
TIME_BUDGET = float(os.environ.get('GA_TIME_BUDGET', '5000'))
MAXLEN      = 117
PROGRESS_EVERY = max(1, int(os.environ.get('GA_PROGRESS_EVERY', '10')))
EVAL_WORKERS = max(1, int(os.environ.get('GA_EVAL_WORKERS', '1')))
EXCLUDE_DATASETS = {
    item.strip().lower()
    for item in os.environ.get('GA_EXCLUDE_DATASETS', '').split(',')
    if item.strip()
}
INCLUDE_PROJECTS = {
    item.strip().lower()
    for item in os.environ.get('GA_INCLUDE_PROJECTS', '').split(',')
    if item.strip()
}

OUT_CSV = os.environ.get(
    'GA_OUTPUT_CSV',
    os.path.join(project_root, 'output',
                 'Phase4_llinput_geannvp_GAResult_117.csv' if METRIC == 'time'
                 else 'Phase4_llinput_size_geannvp_GAResult_117.csv'),
)
TRACE_CSV = os.environ.get(
    'GA_TRACE_CSV',
    os.path.join(project_root, 'output',
                 'Phase4_llinput_geannvp_GATrace_117.csv' if METRIC == 'time'
                 else 'Phase4_llinput_size_geannvp_GATrace_117.csv'),
)

DATASET_ORDER = {'polybench': 0, 'others': 1, 'cbench': 2, 'cpu2017': 3}
if METRIC == 'time':
    HEADER = ['Dataset', 'Project', 'ClusterLabel', 't_O0', 't_O3', 't_best',
              'SpeedupOverO3', 'SpeedupOverO0', 'O3ToBestRatio',
              'BestSeqLength', 'Evaluations',
              'SearchSeconds', 'BestSeq']
    TRACE_HEADER = ['Dataset', 'Project', 'ClusterLabel', 'ElapsedSeconds',
                    'Generation', 'Evaluation', 'CandidateTime', 'CandidateLength',
                    'CandidateSpeedupOverO3', 'CandidateSpeedupOverO0', 'CandidateSeq',
                    'BestTime', 'BestLength', 'BestSpeedupOverO3', 'BestSpeedupOverO0',
                    'CandidateO3ToCandidateRatio', 'O3ToBestRatio', 'BestSeq']
else:
    HEADER = ['Dataset', 'Project', 'ClusterLabel', 'size_O0', 'size_Oz', 'size_best',
              'ReductionOverOz', 'ReductionOverO0', 'OzToBestRatio',
              'BestSeqLength', 'Evaluations', 'SearchSeconds', 'BestSeq']
    TRACE_HEADER = ['Dataset', 'Project', 'ClusterLabel', 'ElapsedSeconds',
                    'Generation', 'Evaluation', 'CandidateSize', 'CandidateLength',
                    'CandidateReductionOverOz', 'CandidateReductionOverO0', 'CandidateSeq',
                    'BestSize', 'BestLength', 'BestReductionOverOz', 'BestReductionOverO0',
                    'CandidateOzToCandidateRatio', 'OzToBestRatio', 'BestSeq']


def load_labels(path):
    out = {}
    with open(path, encoding='utf-8-sig') as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            out[row[0]] = int(row[1])
    return out


def load_cluster_pass_sequences(path):
    d = {}
    with open(path, encoding='utf-8-sig') as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            label = int(row[0])
            d.setdefault(label, []).append(ast.literal_eval(row[1]))
    return d


def load_edges(path):
    d = {}
    with open(path, encoding='utf-8-sig') as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            d[int(row[0])] = ast.literal_eval(row[1])
    return d


def load_ordered_flags(path):
    with open(path, encoding='utf-8') as f:
        flags = [line.strip() for line in f
                 if line.strip() and not line.lstrip().startswith('#')]
    if len(flags) != 117 or len({flag.lstrip('-') for flag in flags}) != 117:
        raise ValueError(f'{path} 必须包含 117 个不重复的 pass,实际为 {len(flags)}')
    return flags


def load_done_projects(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding='utf-8-sig') as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if row:
                    done.add(row[1])
    return done


def validate_existing_header(path, expected):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, encoding='utf-8-sig', newline='') as f:
        actual = next(csv.reader(f), None)
    if actual != expected:
        raise SystemExit(
            f'输出文件表头与 metric={METRIC} 不匹配，拒绝混写: {path}\n'
            f'expected={expected}\nactual={actual}'
        )


def safe_speedup(base, best):
    if base in (float('inf'),) or best in (float('inf'),) or base <= 0:
        return float('nan')
    return (base - best) / base


def safe_ratio(base, best):
    if base in (float('inf'),) or best in (float('inf'),) or best <= 0:
        return float('nan')
    return base / best


def main():
    with run_paths(METRIC, OUT_CSV, TRACE_CSV) as paths:
        run_projects(*paths)


def run_projects(output_csv, trace_csv, workspace):
    flt = sys.argv[1].lower() if len(sys.argv) > 1 else ''

    required = [LABEL_CSV, PASSSEQ_CSV, EDGES_CSV, FLAGS117]
    missing = [str(path) for path in required if not os.path.isfile(path)]
    if missing:
        raise SystemExit('缺少运行输入文件:\n  ' + '\n  '.join(missing))
    labels = load_labels(LABEL_CSV)
    pass_seqs = load_cluster_pass_sequences(PASSSEQ_CSV)
    edges = load_edges(EDGES_CSV)
    ordered_flags = load_ordered_flags(FLAGS117)
    validate_existing_header(output_csv, HEADER)
    validate_existing_header(trace_csv, TRACE_HEADER)
    done = load_done_projects(output_csv)

    items = []
    for fname, label in labels.items():
        dataset = fname.split('/')[0]
        if dataset.lower() in EXCLUDE_DATASETS:
            continue
        proj = step1_filename_to_project(fname)
        if INCLUDE_PROJECTS and proj.lower() not in INCLUDE_PROJECTS:
            continue
        if flt and flt not in fname.lower():
            continue
        items.append((DATASET_ORDER.get(dataset, 9), dataset, proj, label))
    items.sort()

    new_file = not os.path.exists(output_csv) or os.path.getsize(output_csv) == 0
    out = open(output_csv, 'a', newline='', encoding='utf-8')
    writer = csv.writer(out)
    if new_file:
        writer.writerow(HEADER)
        out.flush()

    trace_new = not os.path.exists(trace_csv) or os.path.getsize(trace_csv) == 0
    trace_out = open(trace_csv, 'a', newline='', encoding='utf-8')
    trace_writer = csv.writer(trace_out)
    if trace_new:
        trace_writer.writerow(TRACE_HEADER)
        trace_out.flush()

    print(f"[cfg] metric={METRIC} reference={REFERENCE_FLAG} GA gens={GENERATIONS} "
          f"maxpop={MAXPOP or 'all'} repeat={REPEAT} "
          f"maxlen={MAXLEN} budget={TIME_BUDGET:.0f}s flags={len(ordered_flags)} "
          f"workers={EVAL_WORKERS} exclude={sorted(EXCLUDE_DATASETS) or 'none'} "
          f"待跑={len(items)} 已完成={len(done)}", flush=True)
    print(f"[inputs] labels={LABEL_CSV} passseq={PASSSEQ_CSV} edges={EDGES_CSV}",
          flush=True)

    for _, dataset, proj, label in items:
        if proj in done:
            print(f"[skip] {proj} (已完成)", flush=True)
            continue
        run = TuningRun(proj, 'CFSAT', 'clang', METRIC, budget=TIME_BUDGET, constrained=False)
        if label not in pass_seqs:
            print(f"[WARN] {proj}: 簇 {label} 无 pass 序列,跳过", flush=True)
            run.finish()
            done.add(proj)
            continue

        population = pass_seqs[label]
        if MAXPOP > 0:
            population = population[:MAXPOP]
        cluster_edges = edges.get(label, [])

        effective_workers = EVAL_WORKERS
        workspace_roots = ensure_parallel_workspaces(dataset, effective_workers, workspace)
        available_slots = queue.Queue()
        for slot in range(effective_workers):
            available_slots.put(slot)

        def measure(path):
            slot = available_slots.get()
            try:
                env = os.environ.copy()
                env['CFSAT_DATASET_ROOT'] = workspace_roots[slot]
                if dataset == 'cpu2017':
                    env['PATH'] = (os.path.join(project_root, 'shell', 'spec_tools') +
                                   os.pathsep + env.get('PATH', ''))
                result = subprocess.run(
                    [sys.executable, '-B', os.path.join(os.path.dirname(__file__), 'project_eval_worker.py'),
                     proj, str(REPEAT), repr(path), METRIC],
                    cwd=os.path.dirname(__file__), env=env,
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    return float('inf')
                value = float(result.stdout.strip().splitlines()[-1])
                return value if positive(value) else float('inf')
            except Exception:
                return float('inf')
            finally:
                available_slots.put(slot)

        t0 = time.time()
        baseline_o0 = measure([])
        if baseline_o0 == float('inf'):
            print(f"[FAIL] {proj}: O0 编译/运行失败,跳过", flush=True)
            writer.writerow([dataset, proj, label, 'inf'] + [''] * (len(HEADER) - 4))
            out.flush()
            run.finish()
            done.add(proj)
            continue

        baseline_ref = measure([REFERENCE_FLAG])
        if baseline_ref == float('inf'):
            print(f"[FAIL] {proj}: {REFERENCE_FLAG} 编译/测量失败,跳过", flush=True)
            writer.writerow([dataset, proj, label, f"{baseline_o0:.6f}", 'inf'] +
                            [''] * (len(HEADER) - 5))
            out.flush()
            run.finish()
            done.add(proj)
            continue
        last_logged_best = [float('inf')]

        def write_trace(record):
            trace_writer.writerow([
                dataset, proj, label, f"{record['elapsed_seconds']:.6f}",
                record['generation'], record['evaluation'],
                f"{record['candidate_time']:.6f}", record['candidate_length'],
                f"{safe_speedup(baseline_ref, record['candidate_time']):.6f}",
                f"{safe_speedup(baseline_o0, record['candidate_time']):.6f}",
                record['candidate_path'],
                f"{record['best_time']:.6f}", record['best_length'],
                f"{safe_speedup(baseline_ref, record['best_time']):.6f}",
                f"{safe_speedup(baseline_o0, record['best_time']):.6f}",
                f"{safe_ratio(baseline_ref, record['candidate_time']):.6f}",
                f"{safe_ratio(baseline_ref, record['best_time']):.6f}",
                record['best_path'],
            ])
            trace_out.flush()
            improved = record['best_time'] < last_logged_best[0]
            if improved or record['evaluation'] % PROGRESS_EVERY == 0:
                print(
                    f"[progress] {proj} eval={record['evaluation']} "
                    f"gen={record['generation']} elapsed={record['elapsed_seconds']:.1f}s "
                    f"cur={record['candidate_time']:.6f}{'s' if METRIC == 'time' else 'B'} "
                    f"len={record['candidate_length']} "
                    f"best={record['best_time']:.6f}{'s' if METRIC == 'time' else 'B'} "
                    f"bestlen={record['best_length']} "
                    f"improveRef={safe_speedup(baseline_ref, record['best_time']):+.4f}",
                    flush=True,
                )
            last_logged_best[0] = record['best_time']

        search_start = time.monotonic()
        best_path, best_value, _, history = LeverageSyner_GA_generic(
            cluster_edges, population, measure,
            generations=GENERATIONS, ori=baseline_o0,
            max_path_length=MAXLEN, ordered_flags=ordered_flags,
            time_budget=TIME_BUDGET, trace_callback=write_trace,
            evaluation_workers=effective_workers,
        )
        search_seconds = time.monotonic() - search_start
        for item in history:
            elapsed = item['elapsed_seconds']
            value = item['candidate_time']
            if 0 <= elapsed <= TIME_BUDGET and positive(value):
                run.consider(item['candidate_path'], baseline_ref / value,
                             secondary_ratio=None, elapsed=elapsed)
        run.finish()

        improve_ref = safe_speedup(baseline_ref, best_value)
        improve_o0 = safe_speedup(baseline_o0, best_value)
        common = [dataset, proj, label, f"{baseline_o0:.6f}", f"{baseline_ref:.6f}",
                  f"{best_value:.6f}" if best_value != float('inf') else 'inf',
                  f"{improve_ref:.4f}", f"{improve_o0:.4f}"]
        common.append(f"{safe_ratio(baseline_ref, best_value):.6f}")
        writer.writerow(common + [len(best_path), len(history),
                                  f"{search_seconds:.3f}", best_path])
        out.flush()
        done.add(proj)
        print(f"[ok] {proj} label={label} metric={METRIC} O0={baseline_o0:.3f} "
              f"{REFERENCE_FLAG}={baseline_ref:.3f} best={best_value:.3f} "
              f"improveRef={improve_ref:+.3f} improveO0={improve_o0:+.3f} len={len(best_path)} "
              f"evals={len(history)} search={search_seconds:.0f}s "
              f"({time.time()-t0:.0f}s)", flush=True)

    out.close()
    trace_out.close()
    print("[done] 结果 ->", output_csv, flush=True)
    print("[done] 轨迹 ->", trace_csv, flush=True)


if __name__ == '__main__':
    main()
