#!/usr/bin/env python3
import ast
import csv
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault('CFSAT_DATASET_ROOT', os.path.join(ROOT, '.ga_parallel_workspaces', 'worker_0') + os.sep)
from LLVMEnv.SearchMethods import ProjectEval as pe

RESULT = os.path.join(ROOT, 'output', 'Phase4_llinput_time_cpu2017_GAResult_117_formal_20260901.csv')
TRACE = os.path.join(ROOT, 'output', 'Phase4_llinput_time_cpu2017_GATrace_117_formal_20260901.csv')
OUT = os.path.join(ROOT, 'output', 'cpu2017_time_length_reproduction_20260901.csv')
PROJECTS = {'cpu2017_605.mcf_s', 'cpu2017_657.xz_s'}


def load_configs():
    configs = {}
    with open(RESULT, newline='') as f:
        for row in csv.DictReader(f):
            if row['Project'] in PROJECTS:
                configs[row['Project']] = {
                    'o3': ['-O3'],
                    'best': ast.literal_eval(row['BestSeq']),
                }
    longest = {project: [] for project in PROJECTS}
    with open(TRACE, newline='') as f:
        for row in csv.DictReader(f):
            project = row['Project']
            if project not in PROJECTS:
                continue
            seq = ast.literal_eval(row['CandidateSeq'])
            if len(seq) > len(longest[project]):
                longest[project] = seq
    for project in PROJECTS:
        configs[project]['longest'] = longest[project]
    return configs


def main():
    configs = load_configs()
    with open(OUT, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Project', 'Configuration', 'SequenceLength',
                         'Run1', 'Run2', 'Run3', 'Median', 'Sequence'])
        f.flush()
        for project in sorted(configs):
            for name in ('o3', 'best', 'longest'):
                seq = configs[project][name]
                print(f'[build] {project} {name} length={len(seq)}', flush=True)
                ok = pe.my_api.compileProject(project, ' '.join(seq), pe.CLANG_PATH)
                if ok is False:
                    writer.writerow([project, name, len(seq), 'inf', 'inf', 'inf', 'inf', seq])
                    f.flush()
                    print(f'[FAIL] {project} {name}', flush=True)
                    continue
                runs = []
                for index in range(3):
                    value = pe.my_api.getExeTime(project)
                    runs.append(float(value) if value != -1 else float('inf'))
                    print(f'[run] {project} {name} {index + 1}/3 = {runs[-1]:.6f}s', flush=True)
                median = statistics.median(runs)
                writer.writerow([project, name, len(seq), *[f'{x:.6f}' for x in runs],
                                 f'{median:.6f}', seq])
                f.flush()
                print(f'[median] {project} {name} = {median:.6f}s', flush=True)
    print(f'[done] {OUT}', flush=True)


if __name__ == '__main__':
    main()
