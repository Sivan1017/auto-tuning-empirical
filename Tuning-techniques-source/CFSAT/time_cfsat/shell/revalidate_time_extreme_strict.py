#!/usr/bin/env python3
import ast
import csv
import hashlib
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRICT_ROOT = os.path.join(ROOT, '.strict_time_remeasure_workspace') + os.sep
os.environ['CFSAT_DATASET_ROOT'] = STRICT_ROOT
sys.path.insert(0, ROOT)
from LLVMEnv.SearchMethods import ProjectEval as pe

OUTPUT_DIR = os.path.join(ROOT, 'output')
SUMMARY = os.path.join(OUTPUT_DIR, 'PerformanceRatio_time_size_77_20260903.csv')
TIME_FILE = os.path.join(OUTPUT_DIR, 'Phase4_llinput_geannvp_GAResult_117_formal_20260827.csv')
CHECKPOINT = os.path.join(OUTPUT_DIR, 'TimeExtremeStrict_remeasure5_20260903.csv')
BACKUP_SUFFIX = '.before_extreme_strict_remeasure5_20260903'
FIELDS = ['Project', 'Status', 'OldRatio', 'O3Runs', 'O3Median', 'O3ElfSHA256',
          'BestRuns', 'BestMedian', 'BestElfSHA256', 'OutputSHA256',
          'NewRatio', 'BestSeqLength', 'BestSeq']


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def targets():
    with open(SUMMARY, newline='') as f:
        selected = {r['Project']: float(r['Time_O3_to_Best']) for r in csv.DictReader(f)
                    if float(r['Time_O3_to_Best']) > 1.5}
    with open(TIME_FILE, newline='') as f:
        rows = {r['Project']: r for r in csv.DictReader(f)}
    return [(rows[p], ratio, ast.literal_eval(rows[p]['BestSeq']))
            for p, ratio in selected.items()]


def load_done():
    if not os.path.exists(CHECKPOINT):
        return {}
    with open(CHECKPOINT, newline='') as f:
        return {r['Project']: r for r in csv.DictReader(f) if r.get('Status')}


def artifact_signature(project):
    runpath = pe.my_api.AbsolutePathRecorder().project_name_to_runpath[project]
    names = ['output.txt'] if project.startswith('polybench_') else ['ftmp_out', 'output.txt']
    values = []
    for name in names:
        path = os.path.join(runpath, name)
        if not os.path.isfile(path):
            raise RuntimeError(f'{project}: expected output missing: {path}')
        values.append(f'{name}:{os.path.getsize(path)}:{digest(path)}')
    return '|'.join(values)


def fresh_build(project, sequence, label):
    recorder = pe.my_api.AbsolutePathRecorder()
    exe = recorder.project_name_to_exepath[project]
    if not os.path.abspath(exe).startswith(os.path.abspath(STRICT_ROOT) + os.sep):
        raise RuntimeError(f'refuse to touch executable outside strict workspace: {exe}')
    if os.path.exists(exe):
        os.unlink(exe)
    started_ns = time.time_ns()
    result = pe.my_api.compileProject(project, ' '.join(sequence), pe.CLANG_PATH)
    if result is False or not os.path.isfile(exe) or os.path.getsize(exe) <= 0:
        raise RuntimeError(f'{project} {label}: build failed or executable missing: {exe}')
    with open(exe, 'rb') as f:
        if f.read(4) != b'\x7fELF':
            raise RuntimeError(f'{project} {label}: output is not ELF: {exe}')
    if os.stat(exe).st_mtime_ns + 1_000_000_000 < started_ns:
        raise RuntimeError(f'{project} {label}: executable timestamp predates build')
    sha = digest(exe)
    print(f'[elf] {project} {label} path={exe} bytes={os.path.getsize(exe)} sha256={sha}', flush=True)
    return exe, sha


def run_five(project, exe, elf_sha, label):
    recorder = pe.my_api.AbsolutePathRecorder()
    cwd = recorder.project_name_to_runpath[project]
    if project.startswith('polybench_'):
        command = ['bash', '-c', './a.out 2>output.txt']
    elif project == 'cbench_office_stringsearch1':
        command = ['./__run', '1']
    else:
        raise RuntimeError(f'no strict runner configured for {project}')
    runs, signatures = [], []
    for index in range(5):
        before = digest(exe)
        start = time.monotonic()
        result = subprocess.run(command, cwd=cwd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=600)
        elapsed = time.monotonic() - start
        after = digest(exe)
        if result.returncode != 0 or before != elf_sha or after != elf_sha:
            raise RuntimeError(f'{project} {label} run {index+1}: exit/hash validation failed')
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f'{project} {label} run {index+1}: invalid time {elapsed}')
        signature = artifact_signature(project)
        runs.append(elapsed); signatures.append(signature)
        print(f'[run] {project} {label} {index+1}/5={elapsed:.6f}s output={signature}', flush=True)
    if len(set(signatures)) != 1:
        raise RuntimeError(f'{project} {label}: output differs between repeated runs')
    return runs, signatures[0]


def append(row):
    exists = os.path.exists(CHECKPOINT) and os.path.getsize(CHECKPOINT) > 0
    with open(CHECKPOINT, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row); f.flush(); os.fsync(f.fileno())


def atomic_rewrite(path, fields, rows):
    backup = path + BACKUP_SUFFIX
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    fd, temp = tempfile.mkstemp(prefix='.strict_', suffix='.csv', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def apply(done):
    with open(TIME_FILE, newline='') as f:
        reader = csv.DictReader(f); fields = list(reader.fieldnames or []); rows = list(reader)
    ratios = {}
    for row in rows:
        if row['Project'] in done:
            m = done[row['Project']]
            o3 = float(m['O3Median'])
            row['t_O3'] = f'{o3:.6f}'
            if m['Status'] == 'VALID':
                best = float(m['BestMedian'])
                row['t_best'] = f'{best:.6f}'
                row['SpeedupOverO3'] = f'{(o3-best)/o3:.4f}'
                row['SpeedupOverO0'] = f'{(float(row["t_O0"])-best)/float(row["t_O0"]):.4f}'
                row['O3ToBestRatio'] = f'{o3/best:.6f}'
            else:
                row['t_best'] = ''
                row['SpeedupOverO3'] = ''
                row['SpeedupOverO0'] = ''
                row['O3ToBestRatio'] = ''
        ratios[row['Project']] = row['O3ToBestRatio']
    atomic_rewrite(TIME_FILE, fields, rows)
    with open(SUMMARY, newline='') as f:
        reader = csv.DictReader(f); sfields = list(reader.fieldnames or []); summary = list(reader)
    for row in summary:
        if row['Project'] in ratios: row['Time_O3_to_Best'] = ratios[row['Project']]
    atomic_rewrite(SUMMARY, sfields, summary)


def main():
    selected, done = targets(), load_done()
    print(f'[cfg] targets={len(selected)} repeats=5 fresh_workspace=1 output_validation=sha256 completed={len(done)}', flush=True)
    for index, (source, old_ratio, sequence) in enumerate(selected, 1):
        project = source['Project']
        if project in done:
            print(f'[skip] {index}/{len(selected)} {project}', flush=True); continue
        print(f'[project] {index}/{len(selected)} {project} old_ratio={old_ratio:.6f}', flush=True)
        o3_exe, o3_elf = fresh_build(project, ['-O3'], 'O3')
        o3_runs, o3_output = run_five(project, o3_exe, o3_elf, 'O3')
        best_exe, best_elf = fresh_build(project, sequence, 'BestSeq')
        best_runs, best_output = run_five(project, best_exe, best_elf, 'BestSeq')
        o3, best = statistics.median(o3_runs), statistics.median(best_runs)
        valid = o3_output == best_output
        status = 'VALID' if valid else 'INVALID_OUTPUT'
        record = {'Project': project, 'Status': status, 'OldRatio': f'{old_ratio:.6f}',
                  'O3Runs': o3_runs, 'O3Median': f'{o3:.6f}', 'O3ElfSHA256': o3_elf,
                  'BestRuns': best_runs, 'BestMedian': f'{best:.6f}',
                  'BestElfSHA256': best_elf, 'OutputSHA256': o3_output,
                  'NewRatio': f'{o3/best:.6f}' if valid else '', 'BestSeqLength': len(sequence),
                  'BestSeq': sequence}
        append(record); done[project] = record
        print(f'[result] {index}/{len(selected)} {project} status={status} O3={o3:.6f}s '
              f'best={best:.6f}s ratio={o3/best:.6f}', flush=True)
    apply(done)
    print('[done] strict extreme-ratio results applied', flush=True)


if __name__ == '__main__':
    main()
