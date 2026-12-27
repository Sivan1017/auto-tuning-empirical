#!/usr/bin/env python3
import ast
import csv
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parents[1])]
from study_protocol import CLANG_FLAGS_PATH, TuningRun, positive
from LLVMEnv.SearchMethods.ConstrainedGA import size_primary_time_constrained_ga
from LLVMEnv.SearchMethods.ProjectEval import step1_filename_to_project
from shell.ga_runtime import ensure_parallel_workspaces as ensure_workspaces, run_paths

SIZE_TRAIN_ROOT = os.environ.get('CFSAT_SIZE_TRAIN_ROOT', ROOT.parent / 'cfsat' / 'output')
LABEL_CSV = os.path.join(ROOT, 'output/Phase4_llinput_size_Sel_Label.csv')
PASSSEQ_CSV = os.path.join(SIZE_TRAIN_ROOT, 'Phase2_Cluspairs_Passseq.csv')
EDGES_CSV = os.path.join(SIZE_TRAIN_ROOT, 'Phase2_Cluster_Synerpairs.csv')
FLAGS117 = CLANG_FLAGS_PATH

TIME_BUDGET = float(os.environ.get('GA_TIME_BUDGET', '5000'))
EVAL_WORKERS = max(1, int(os.environ.get('GA_EVAL_WORKERS', '1')))
CANDIDATE_REPEATS = max(3, int(os.environ.get('GA_SECONDARY_TIME_REPEATS', '3')))
VALIDATION_REPEATS = max(5, int(os.environ.get('GA_FINAL_TIME_REPEATS', '5')))
FINAL_VALIDATE_LIMIT = max(1, int(os.environ.get('GA_FINAL_VALIDATE_LIMIT', '20')))
GENERATIONS = int(os.environ.get('GA_GENERATIONS', '0'))
PROGRESS_EVERY = max(1, int(os.environ.get('GA_PROGRESS_EVERY', '10')))
FILTER = sys.argv[1].lower() if len(sys.argv) > 1 else ''
SHARD_COUNT = max(1, int(os.environ.get('GA_SHARD_COUNT', '1')))
SHARD_INDEX = int(os.environ.get('GA_SHARD_INDEX', '0'))
if not 0 <= SHARD_INDEX < SHARD_COUNT:
    raise ValueError(
        f'GA_SHARD_INDEX must be in [0, {SHARD_COUNT}), got {SHARD_INDEX}')
OUT_CSV = os.environ.get(
    'GA_OUTPUT_CSV',
    os.path.join(ROOT, 'output/Phase4_size_primary_time_constraint_GAResult_117.csv'))
TRACE_CSV = os.environ.get(
    'GA_TRACE_CSV',
    os.path.join(ROOT, 'output/Phase4_size_primary_time_constraint_GATrace_117.csv'))
DONE_CSVS = [
    path for path in os.environ.get('GA_DONE_CSVS', '').split(os.pathsep)
    if path
]

RESULT_FIELDS = [
    'Dataset', 'Project', 'ClusterLabel', 'Status', 'SizeOz', 'TimeO3',
    'SearchLoadedTimeO3',
    'BestSize', 'BestTime', 'SizeOzToBestRatio', 'TimeO3ToBestRatio',
    'BestSeqLength', 'Evaluations', 'FeasibleEvaluations', 'RejectedEvaluations',
    'GenerationsCompleted', 'SearchSeconds', 'StopReason', 'O3TimeRuns',
    'SearchLoadedO3Medians', 'BestTimeRuns', 'BestSeq',
]
TRACE_FIELDS = [
    'Dataset', 'Project', 'ClusterLabel', 'ElapsedSeconds', 'Generation',
    'Evaluation', 'Feasible', 'CandidateSize', 'CandidateTime',
    'CandidateSizeRatioOverOz', 'CandidateTimeRatioOverO3', 'CandidateLength',
    'CandidateSeq', 'BestSize', 'BestTime', 'BestSizeRatioOverOz',
    'BestTimeRatioOverO3', 'BestLength', 'BestSeq',
]
ORDER = {'polybench': 0, 'others': 1, 'cbench': 2, 'cpu2017': 3}


def load_labels():
    result = {}
    with open(LABEL_CSV, encoding='utf-8-sig') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            result[row[0]] = int(row[1])
    return result


def load_sequences():
    result = {}
    with open(PASSSEQ_CSV, encoding='utf-8-sig') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            result.setdefault(int(row[0]), []).append(ast.literal_eval(row[1]))
    return result


def load_edges():
    result = {}
    csv.field_size_limit(sys.maxsize)
    with open(EDGES_CSV, encoding='utf-8-sig') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            result[int(row[0])] = ast.literal_eval(row[1])
    return result


def load_flags():
    with open(FLAGS117) as f:
        flags = [x.strip() for x in f if x.strip() and not x.lstrip().startswith('#')]
    if len(flags) != 117 or len({x.lstrip('-') for x in flags}) != 117:
        raise RuntimeError(f'expected exactly 117 unique flags, got {len(flags)}')
    return flags


def validate_header(path, fields):
    if os.path.isfile(path) and os.path.getsize(path):
        with open(path, newline='') as f:
            actual = next(csv.reader(f))
        if actual != fields:
            raise RuntimeError(f'header mismatch for {path}')


def done_projects(paths):
    result = set()
    for path in dict.fromkeys(paths):
        if not os.path.isfile(path) or not os.path.getsize(path):
            continue
        validate_header(path, RESULT_FIELDS)
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                project = row.get('Project', '').strip()
                if project:
                    result.add(project)
    return result


def select_shard(items, filter_text, shard_count, shard_index):
    selected = [item for position, item in enumerate(items)
                if position % shard_count == shard_index]
    if filter_text:
        selected = [item for item in selected
                    if filter_text in item[2].lower()
                    or filter_text in item[1].lower()]
    return selected


def median(values):
    return statistics.median(float(x) for x in values)


def ratio(reference, value):
    if not math.isfinite(value) or value <= 0:
        return float('nan')
    return reference / value


def number(value):
    return '' if not math.isfinite(value) else f'{value:.6f}'


def main():
    with run_paths('size-primary', OUT_CSV, TRACE_CSV) as paths:
        run_projects(*paths)


def run_projects(output_csv, trace_csv, workspace):
    labels, sequences, edges, flags = load_labels(), load_sequences(), load_edges(), load_flags()
    items = []
    for filename, label in labels.items():
        dataset = filename.split('/', 1)[0]
        project = step1_filename_to_project(filename)
        items.append((ORDER.get(dataset, 9), dataset, project, label))
    items.sort()
    universe_size = len(items)
    items = select_shard(items, FILTER, SHARD_COUNT, SHARD_INDEX)
    validate_header(output_csv, RESULT_FIELDS); validate_header(trace_csv, TRACE_FIELDS)
    done = set() if os.environ.get('TUNING_RESULTS') else done_projects([output_csv, *DONE_CSVS])
    result_new = not os.path.isfile(output_csv) or not os.path.getsize(output_csv)
    trace_new = not os.path.isfile(trace_csv) or not os.path.getsize(trace_csv)
    result_file = open(output_csv, 'a', newline=''); result_writer = csv.DictWriter(result_file, RESULT_FIELDS)
    trace_file = open(trace_csv, 'a', newline=''); trace_writer = csv.DictWriter(trace_file, TRACE_FIELDS)
    if result_new: result_writer.writeheader(); result_file.flush()
    if trace_new: trace_writer.writeheader(); trace_file.flush()
    print(f'[cfg] objective=size constraint=time<O3 budget={TIME_BUDGET:.0f}s '
          f'workers={EVAL_WORKERS} candidate_time_repeats={CANDIDATE_REPEATS} '
          f'validation_repeats={VALIDATION_REPEATS} flags={len(flags)} '
          f'projects={len(items)} universe={universe_size} already_done={len(done)} '
          f'shard={SHARD_INDEX}/{SHARD_COUNT}', flush=True)

    for _, dataset, project, label in items:
        if project in done:
            print(f'[skip] {project}', flush=True); continue
        run = TuningRun(project, 'CFSAT', 'clang', 'size', budget=TIME_BUDGET, constrained=True)
        if label not in sequences:
            print(f'[WARN] {project}: no sequences for cluster {label}', flush=True)
            run.finish(measurement_failed=True)
            done.add(project)
            continue
        roots = ensure_workspaces(dataset, EVAL_WORKERS, workspace)
        slots = queue.Queue()
        for slot in range(EVAL_WORKERS): slots.put(slot)

        def measure(path, repeats=CANDIDATE_REPEATS):
            slot = slots.get()
            try:
                env = os.environ.copy(); env['CFSAT_DATASET_ROOT'] = roots[slot]
                if dataset == 'cpu2017':
                    env['PATH'] = os.path.join(ROOT, 'shell/spec_tools') + os.pathsep + env.get('PATH', '')
                process = subprocess.run(
                    [sys.executable, '-B', os.path.join(ROOT, 'shell/project_eval_size_time_worker.py'),
                     project, str(repeats), repr(path)],
                    cwd=os.path.join(ROOT, 'shell'), env=env, capture_output=True, text=True)
                if process.returncode:
                    return {'size': float('inf'), 'time': float('inf'), 'time_runs': []}
                return json.loads(process.stdout.strip().splitlines()[-1])
            except Exception:
                return {'size': float('inf'), 'time': float('inf'), 'time_runs': []}
            finally:
                slots.put(slot)

        started = time.time()
        print(f'[baseline] {project}: measuring serial -O3 time ({VALIDATION_REPEATS} runs)', flush=True)
        o3_before = measure(['-O3'], VALIDATION_REPEATS)
        print(f'[baseline] {project}: measuring {EVAL_WORKERS} loaded -O3 baselines '
              f'({CANDIDATE_REPEATS} runs each)', flush=True)
        with ThreadPoolExecutor(max_workers=EVAL_WORKERS) as executor:
            loaded_o3 = list(executor.map(
                lambda _: measure(['-O3'], CANDIDATE_REPEATS), range(EVAL_WORKERS)))
        loaded_o3_medians = [float(item['time']) for item in loaded_o3
                             if positive(item['time'])]
        print(f'[baseline] {project}: measuring -Oz size', flush=True)
        oz = measure(['-Oz'], 1)
        time_o3_search = (median(loaded_o3_medians)
                          if len(loaded_o3_medians) == EVAL_WORKERS else float('inf'))
        size_oz = float(oz['size'])
        print(f'[baseline] {project}: serialO3={number(float(o3_before["time"]))}s '
              f'loadedO3={number(time_o3_search)}s loaded_samples={len(loaded_o3_medians)} '
              f'sizeOz={number(size_oz)}B', flush=True)
        if not all(map(positive, (o3_before['time'], time_o3_search, size_oz))):
            result_writer.writerow({'Dataset': dataset, 'Project': project,
                                    'ClusterLabel': label, 'Status': 'BASELINE_FAILED',
                                    'SizeOz': number(size_oz),
                                    'TimeO3': number(float(o3_before['time'])),
                                    'SearchLoadedTimeO3': number(time_o3_search),
                                    'SearchLoadedO3Medians': loaded_o3_medians})
            result_file.flush(); done.add(project)
            run.finish(measurement_failed=True)
            print(f'[FAIL] {project}: baseline failed', flush=True); continue

        last_best = [float('inf')]
        def write_trace(record):
            best_size, best_time = record['best_size'], record['best_time']
            trace_writer.writerow({
                'Dataset': dataset, 'Project': project, 'ClusterLabel': label,
                'ElapsedSeconds': f"{record['elapsed_seconds']:.6f}",
                'Generation': record['generation'], 'Evaluation': record['evaluation'],
                'Feasible': int(record['feasible']),
                'CandidateSize': number(record['candidate_size']),
                'CandidateTime': number(record['candidate_time']),
                'CandidateSizeRatioOverOz': number(ratio(size_oz, record['candidate_size'])),
                'CandidateTimeRatioOverO3': number(ratio(time_o3_search, record['candidate_time'])),
                'CandidateLength': record['candidate_length'], 'CandidateSeq': record['candidate_path'],
                'BestSize': number(best_size), 'BestTime': number(best_time),
                'BestSizeRatioOverOz': number(ratio(size_oz, best_size)),
                'BestTimeRatioOverO3': number(ratio(time_o3_search, best_time)),
                'BestLength': record['best_length'], 'BestSeq': record['best_path'],
            }); trace_file.flush()
            improved = best_size < last_best[0]
            if improved or record['evaluation'] % PROGRESS_EVERY == 0:
                print(f"[progress] {project} eval={record['evaluation']} gen={record['generation']} "
                      f"elapsed={record['elapsed_seconds']:.1f}s feasible={int(record['feasible'])} "
                      f"cur_size={number(record['candidate_size'])} cur_time={number(record['candidate_time'])} "
                      f"best_size={number(best_size)} best_time={number(best_time)}", flush=True)
            last_best[0] = best_size

        search = size_primary_time_constrained_ga(
            edges.get(label, []), sequences[label], measure, time_o3_search,
            generations=GENERATIONS, max_path_length=117, ordered_flags=flags,
            time_budget=TIME_BUDGET, trace_callback=write_trace,
            evaluation_workers=EVAL_WORKERS)

        print(f'[validate] {project}: remeasuring -O3 after search', flush=True)
        o3_after = measure(['-O3'], VALIDATION_REPEATS)
        o3_runs = list(o3_before.get('time_runs', [])) + list(o3_after.get('time_runs', []))
        robust_o3 = (median(o3_runs) if len(o3_runs) == VALIDATION_REPEATS * 2
                     and all(map(positive, o3_runs)) else float('nan'))
        first_elapsed = {}
        sizes = {}
        for item in search['history']:
            if not item['feasible'] or not 0 <= item['elapsed_seconds'] <= TIME_BUDGET:
                continue
            candidate = tuple(item['candidate_path'])
            first_elapsed.setdefault(candidate, item['elapsed_seconds'])
            sizes[candidate] = min(sizes.get(candidate, float('inf')), item['candidate_size'])
        candidates = sorted(sizes, key=sizes.get)
        final = None
        validated = False
        for candidate in candidates[:FINAL_VALIDATE_LIMIT]:
            if not positive(robust_o3):
                break
            checked = measure(list(candidate), VALIDATION_REPEATS)
            if not positive(checked['size']) or not positive(checked['time']):
                continue
            validated = True
            if checked['time'] < robust_o3:
                final = {'path': list(candidate), **checked}
                run.consider(final['path'], size_oz / checked['size'],
                             secondary_ratio=robust_o3 / checked['time'],
                             elapsed=first_elapsed[candidate])
                break
        measured = any(positive(x['candidate_size']) and positive(x['candidate_time'])
                       for x in search['history'])
        failed = not positive(robust_o3) or not measured or (bool(candidates) and not validated)
        run.finish(measurement_failed=failed)
        status = ('MEASUREMENT_FAILED' if failed else 'OK' if final else
                  'NO_FEASIBLE_CANDIDATE' if not candidates else 'NO_ROBUST_FEASIBLE_CANDIDATE')
        best_size = float(final['size']) if final else float('inf')
        best_time = float(final['time']) if final else float('inf')
        best_path = final['path'] if final else []
        result_writer.writerow({
            'Dataset': dataset, 'Project': project, 'ClusterLabel': label, 'Status': status,
            'SizeOz': number(size_oz), 'TimeO3': number(robust_o3),
            'SearchLoadedTimeO3': number(time_o3_search),
            'BestSize': number(best_size), 'BestTime': number(best_time),
            'SizeOzToBestRatio': number(ratio(size_oz, best_size)),
            'TimeO3ToBestRatio': number(ratio(robust_o3, best_time)),
            'BestSeqLength': len(best_path), 'Evaluations': search['evaluations'],
            'FeasibleEvaluations': search['feasible_evaluations'],
            'RejectedEvaluations': search['rejected_evaluations'],
            'GenerationsCompleted': search['generations_completed'],
            'SearchSeconds': f"{search['search_seconds']:.3f}",
            'StopReason': search['stop_reason'], 'O3TimeRuns': o3_runs,
            'SearchLoadedO3Medians': loaded_o3_medians,
            'BestTimeRuns': final.get('time_runs', []) if final else [], 'BestSeq': best_path,
        }); result_file.flush(); done.add(project)
        print(f'[result] {project} status={status} sizeOz={size_oz:.0f} timeO3={robust_o3:.6f}s '
              f'bestSize={number(best_size)} bestTime={number(best_time)} '
              f'sizeRatio={number(ratio(size_oz,best_size))} '
              f'timeRatio={number(ratio(robust_o3,best_time))} len={len(best_path)} '
              f'evals={search["evaluations"]} feasible={search["feasible_evaluations"]} '
              f'totalElapsed={time.time()-started:.1f}s', flush=True)
    result_file.close(); trace_file.close()
    print(f'[done] results={output_csv}', flush=True); print(f'[done] trace={trace_csv}', flush=True)


if __name__ == '__main__':
    main()
