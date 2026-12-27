import math
import os
import sys
from pathlib import Path

MY_API_DIR = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, MY_API_DIR)

import my_api
from study_protocol import CLANG_FLAGS_PATH

_paths = my_api.AbsolutePathRecorder()
LOCAL_DATASET_ROOT = os.environ.get('CFSAT_DATASET_ROOT') or _paths.projectsFolder
CLANG_PATH = os.environ.get('CLANG_PATH') or _paths.to_tune_clang_path
RUN_TIMEOUT = int(os.environ.get('CFSAT_RUN_TIMEOUT', '600'))


def step1_filename_to_project(filename):
    base = os.path.basename(filename)
    if base.endswith('.ll'):
        base = base[:-3]
    return base.replace('__', '_', 1)


def _optflags_str(pass_sequence):
    if isinstance(pass_sequence, (list, tuple)):
        return ' '.join(str(x) for x in pass_sequence)
    return str(pass_sequence)


def get_project_time_perf(project_name, pass_sequence, compiler_path=CLANG_PATH, repeat=1):
    optflags = _optflags_str(pass_sequence)
    cwd = os.getcwd()
    try:
        ok = my_api.compileProject(project_name, optflags, compiler_path)
        if ok is False:
            return float('inf')
        t = my_api.get_perf(project_name, 'time', repeat)
        t = float(t)
        return t if math.isfinite(t) and t > 0 else float('inf')
    except Exception:
        return float('inf')
    finally:
        try:
            os.chdir(cwd)
        except Exception:
            pass


def get_project_size_perf(project_name, pass_sequence, compiler_path=CLANG_PATH):
    optflags = _optflags_str(pass_sequence)
    cwd = os.getcwd()
    try:
        ok = my_api.compileProject(project_name, optflags, compiler_path)
        if ok is False:
            return float('inf')
        size = my_api.get_perf(project_name, 'size')
        if size is False or size is None:
            return float('inf')
        size = float(size)
        if not math.isfinite(size) or size <= 0:
            return float('inf')
        return size
    except Exception:
        return float('inf')
    finally:
        try:
            os.chdir(cwd)
        except Exception:
            pass
