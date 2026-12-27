#!/usr/bin/env python3
import ast
import csv
import math
import os
import shutil
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault(
    'CFSAT_DATASET_ROOT',
    os.path.join(ROOT, '.ga_parallel_workspaces', 'worker_0') + os.sep,
)
from LLVMEnv.SearchMethods import ProjectEval as pe

OUTPUT = os.path.join(ROOT, 'output')
TIME_FILES = [
    os.path.join(OUTPUT, 'Phase4_llinput_geannvp_GAResult_117_formal_20260827.csv'),
    os.path.join(OUTPUT, 'Phase4_llinput_time_cpu2017_GAResult_117_formal_20260901.csv'),
]
CHECKPOINT = os.path.join(OUTPUT, 'TimeBestSeq_remeasure3_77_20260903.csv')
SUMMARY = os.path.join(OUTPUT, 'PerformanceRatio_time_size_77_20260903.csv')
BACKUP_SUFFIX = '.before_bestseq_remeasure3_20260903'
CHECKPOINT_FIELDS = [
    'Dataset', 'Project', 'SequenceLength', 'Run1', 'Run2', 'Run3',
    'MedianBestTime', 'Sequence',
]


def load_formal_rows():
    items = []
    for path in TIME_FILES:
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            items.append((path, row, ast.literal_eval(row['BestSeq'])))
    if len(items) != 77 or len({row['Project'] for _, row, _ in items}) != 77:
        raise RuntimeError('expected 77 unique time results')
    return items


def load_done():
    if not os.path.exists(CHECKPOINT):
        return {}
    with open(CHECKPOINT, newline='') as f:
        return {row['Project']: row for row in csv.DictReader(f)
                if row.get('MedianBestTime') not in ('', 'inf')}


def append_checkpoint(row):
    exists = os.path.exists(CHECKPOINT) and os.path.getsize(CHECKPOINT) > 0
    with open(CHECKPOINT, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def atomic_rewrite(path, fields, rows):
    backup = path + BACKUP_SUFFIX
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    fd, temp = tempfile.mkstemp(prefix='.remeasure_', suffix='.csv', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def measure(project, sequence):
    ok = pe.my_api.compileProject(project, ' '.join(sequence), pe.CLANG_PATH)
    if ok is False:
        return []
    runs = []
    attempts = 0
    while len(runs) < 3 and attempts < 5:
        attempts += 1
        value = pe.my_api.getExeTime(project)
        if value is not False and value is not None and value != -1:
            value = float(value)
            if math.isfinite(value) and value > 0:
                runs.append(value)
                print(f'[run] {project} {len(runs)}/3 = {value:.6f}s', flush=True)
            else:
                print(f'[retry] {project}: invalid time {value}', flush=True)
        else:
            print(f'[retry] {project}: run failed', flush=True)
    return runs


def update_outputs(done):
    for path in TIME_FILES:
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if 'O3ToBestRatio' not in fields:
            fields.append('O3ToBestRatio')
        for row in rows:
            median = float(done[row['Project']]['MedianBestTime'])
            row['t_best'] = f'{median:.6f}'
            row['SpeedupOverO3'] = f'{(float(row["t_O3"]) - median) / float(row["t_O3"]):.4f}'
            row['SpeedupOverO0'] = f'{(float(row["t_O0"]) - median) / float(row["t_O0"]):.4f}'
            row['O3ToBestRatio'] = f'{float(row["t_O3"]) / median:.6f}'
        atomic_rewrite(path, fields, rows)

    with open(SUMMARY, newline='') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for row in rows:
        row['Time_O3_to_Best'] = next(
            f'{float(formal["t_O3"]) / float(done[row["Project"]]["MedianBestTime"]):.6f}'
            for _, formal, _ in load_formal_rows() if formal['Project'] == row['Project']
        )
    atomic_rewrite(SUMMARY, fields, rows)


def main():
    items = load_formal_rows()
    done = load_done()
    print(f'[cfg] projects=77 repeats=3 serial=1 completed={len(done)} pending={77-len(done)}', flush=True)
    for index, (_, row, sequence) in enumerate(items, 1):
        project = row['Project']
        if project in done:
            print(f'[skip] {index}/77 {project}', flush=True)
            continue
        print(f'[build] {index}/77 {project} length={len(sequence)}', flush=True)
        runs = measure(project, sequence)
        if len(runs) != 3:
            print(f'[FAIL] {project}: obtained {len(runs)}/3 valid runs; stop for diagnosis', flush=True)
            raise SystemExit(2)
        median = statistics.median(runs)
        record = {
            'Dataset': row['Dataset'], 'Project': project,
            'SequenceLength': len(sequence),
            'Run1': f'{runs[0]:.6f}', 'Run2': f'{runs[1]:.6f}',
            'Run3': f'{runs[2]:.6f}', 'MedianBestTime': f'{median:.6f}',
            'Sequence': sequence,
        }
        append_checkpoint(record)
        done[project] = record
        print(f'[median] {index}/77 {project} = {median:.6f}s', flush=True)
    update_outputs(done)
    print('[done] all 77 medians applied to formal time results and ratio summary', flush=True)


if __name__ == '__main__':
    main()
