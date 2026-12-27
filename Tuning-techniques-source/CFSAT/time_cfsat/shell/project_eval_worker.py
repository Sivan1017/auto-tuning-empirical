import ast
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root.parents[1])]

from LLVMEnv.SearchMethods.ProjectEval import (
    get_project_size_perf, get_project_time_perf, CLANG_PATH,
)


project = sys.argv[1]
repeat = int(sys.argv[2])
passes = ast.literal_eval(sys.argv[3])
metric = sys.argv[4].lower() if len(sys.argv) > 4 else 'time'
if metric == 'time':
    value = get_project_time_perf(project, passes, CLANG_PATH, repeat=repeat)
elif metric == 'size':
    value = get_project_size_perf(project, passes, CLANG_PATH)
else:
    raise SystemExit(f'unsupported metric: {metric!r}; expected time or size')
print(value)
