#!/usr/bin/env python3
import ast
import csv
import math
import os
import shutil
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('CFSAT_DATASET_ROOT', os.path.join(ROOT, '.ga_parallel_workspaces', 'worker_0') + os.sep)
from LLVMEnv.SearchMethods import ProjectEval as pe

OUTPUT = os.path.join(ROOT, 'output')
SUMMARY = os.path.join(OUTPUT, 'PerformanceRatio_time_size_77_20260903.csv')
TIME_FILES = [
    os.path.join(OUTPUT, 'Phase4_llinput_geannvp_GAResult_117_formal_20260827.csv'),
    os.path.join(OUTPUT, 'Phase4_llinput_time_cpu2017_GAResult_117_formal_20260901.csv'),
]
CHECKPOINT = os.path.join(OUTPUT, 'TimeHighRatio_remeasure3_20260903.csv')
BACKUP_SUFFIX = '.before_highratio_remeasure3_20260903'
FIELDS = ['Dataset', 'Project', 'OldRatio', 'O3Run1', 'O3Run2', 'O3Run3',
          'O3Median', 'BestRun1', 'BestRun2', 'BestRun3', 'BestMedian',
          'NewRatio', 'BestSeqLength', 'BestSeq']


def load_targets():
    by_project = {}
    for path in TIME_FILES:
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                by_project[row['Project']] = (path, row)
    with open(SUMMARY, newline='') as f:
        ratios = {row['Project']: float(row['Time_O3_to_Best']) for row in csv.DictReader(f)}
    targets = []
    for project, old_ratio in ratios.items():
        if old_ratio > 1.5:
            path, row = by_project[project]
            targets.append((path, row, old_ratio, ast.literal_eval(row['BestSeq'])))
    return targets


def load_done():
    if not os.path.exists(CHECKPOINT):
        return {}
    with open(CHECKPOINT, newline='') as f:
        return {row['Project']: row for row in csv.DictReader(f) if row.get('NewRatio')}


def executable_is_real_elf(project):
    path = pe.my_api.AbsolutePathRecorder().project_name_to_exepath[project]
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False, path
        with open(path, 'rb') as f:
            return f.read(4) == b'\x7fELF', path
    except OSError:
        return False, path


def build_and_run(project, sequence, label):
    print(f'[build] {project} {label} length={len(sequence)}', flush=True)
    ok = pe.my_api.compileProject(project, ' '.join(sequence), pe.CLANG_PATH)
    elf_ok, exe = executable_is_real_elf(project)
    if ok is False or not elf_ok:
        raise RuntimeError(f'{project} {label}: build did not produce a real ELF: {exe}')
    print(f'[elf] {project} {label} {exe} size={os.path.getsize(exe)}', flush=True)
    runs = []
    attempts = 0
    while len(runs) < 3 and attempts < 5:
        attempts += 1
        value = pe.my_api.getExeTime(project)
        if value is not False and value is not None and value != -1:
            value = float(value)
            if math.isfinite(value) and value > 0:
                runs.append(value)
                print(f'[run] {project} {label} {len(runs)}/3 = {value:.6f}s', flush=True)
                continue
        print(f'[retry] {project} {label}: invalid/failed run attempt {attempts}', flush=True)
    if len(runs) != 3:
        raise RuntimeError(f'{project} {label}: only {len(runs)}/3 valid runs')
    return runs


def append(row):
    exists = os.path.exists(CHECKPOINT) and os.path.getsize(CHECKPOINT) > 0
    with open(CHECKPOINT, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def atomic_rewrite(path, fields, rows):
    backup = path + BACKUP_SUFFIX
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    fd, temp = tempfile.mkstemp(prefix='.highratio_', suffix='.csv', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def update_outputs(done):
    ratio_by_project = {}
    for path in TIME_FILES:
        with open(path, newline='') as f:
            reader = csv.DictReader(f); fields = list(reader.fieldnames or []); rows = list(reader)
        for row in rows:
            if row['Project'] not in done:
                ratio_by_project[row['Project']] = row['O3ToBestRatio']
                continue
            measured = done[row['Project']]
            o3, best = float(measured['O3Median']), float(measured['BestMedian'])
            row['t_O3'], row['t_best'] = f'{o3:.6f}', f'{best:.6f}'
            row['SpeedupOverO3'] = f'{(o3-best)/o3:.4f}'
            row['SpeedupOverO0'] = f'{(float(row["t_O0"])-best)/float(row["t_O0"]):.4f}'
            row['O3ToBestRatio'] = f'{o3/best:.6f}'
            ratio_by_project[row['Project']] = row['O3ToBestRatio']
        atomic_rewrite(path, fields, rows)
    with open(SUMMARY, newline='') as f:
        reader = csv.DictReader(f); fields = list(reader.fieldnames or []); rows = list(reader)
    for row in rows:
        row['Time_O3_to_Best'] = ratio_by_project[row['Project']]
    atomic_rewrite(SUMMARY, fields, rows)


def main():
    targets, done = load_targets(), load_done()
    print(f'[cfg] threshold=>1.5 targets={len(targets)} repeats=3 serial=1 completed={len(done)}', flush=True)
    for index, (_, source, old_ratio, sequence) in enumerate(targets, 1):
        project = source['Project']
        if project in done:
            print(f'[skip] {index}/{len(targets)} {project}', flush=True)
            continue
        print(f'[project] {index}/{len(targets)} {project} old_ratio={old_ratio:.6f}', flush=True)
        o3_runs = build_and_run(project, ['-O3'], 'O3')
        best_runs = build_and_run(project, sequence, 'BestSeq')
        o3, best = statistics.median(o3_runs), statistics.median(best_runs)
        record = {
            'Dataset': source['Dataset'], 'Project': project, 'OldRatio': f'{old_ratio:.6f}',
            **{f'O3Run{i+1}': f'{v:.6f}' for i, v in enumerate(o3_runs)},
            'O3Median': f'{o3:.6f}',
            **{f'BestRun{i+1}': f'{v:.6f}' for i, v in enumerate(best_runs)},
            'BestMedian': f'{best:.6f}', 'NewRatio': f'{o3/best:.6f}',
            'BestSeqLength': len(sequence), 'BestSeq': sequence,
        }
        append(record); done[project] = record
        print(f'[result] {index}/{len(targets)} {project} O3={o3:.6f}s best={best:.6f}s ratio={o3/best:.6f}', flush=True)
    update_outputs(done)
    print('[done] strict high-ratio remeasurement applied', flush=True)


if __name__ == '__main__':
    main()
