#!/usr/bin/env python3
import ast
import json
import math
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root.parents[1])]
from LLVMEnv.SearchMethods import ProjectEval as pe


project = sys.argv[1]
repeats = int(sys.argv[2])
sequence = ast.literal_eval(sys.argv[3])
result = {'size': float('inf'), 'time': float('inf'), 'time_runs': []}
cwd = os.getcwd()
try:
    ok = pe.my_api.compileProject(project, ' '.join(sequence), pe.CLANG_PATH)
    if ok is not False:
        size = pe.my_api.get_perf(project, 'size')
        runs = []
        for _ in range(repeats):
            value = pe.my_api.getExeTime(project)
            if value is False or value is None or value == -1:
                runs = []
                break
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                runs = []
                break
            runs.append(value)
        if size is not False and size is not None and float(size) > 0 and len(runs) == repeats:
            ordered = sorted(runs)
            middle = len(ordered) // 2
            median = (ordered[middle] if len(ordered) % 2 else
                      (ordered[middle - 1] + ordered[middle]) / 2)
            result = {'size': float(size), 'time': median, 'time_runs': runs}
finally:
    try:
        os.chdir(cwd)
    except Exception:
        pass
print(json.dumps(result, allow_nan=True))
