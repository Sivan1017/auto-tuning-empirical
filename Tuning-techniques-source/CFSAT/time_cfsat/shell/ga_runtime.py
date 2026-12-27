import os
import random
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from LLVMEnv.SearchMethods.ProjectEval import LOCAL_DATASET_ROOT


@contextmanager
def run_paths(name, output, trace):
    if "TUNING_SEED" in os.environ:
        random.seed(int(os.environ["TUNING_SEED"]))
    target = os.environ.get('TUNING_RESULTS')
    if target:
        results = Path(target).absolute()
        results.parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(
            dir=results.parent, prefix=f'{results.stem}.cfsat-{name}-'))
        output, trace = directory / 'results.csv', directory / 'trace.csv'
    else:
        for path in (output, trace):
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    base = os.environ.get('GA_WORKSPACE_BASE')
    if base:
        base = Path(base).absolute()
        base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix='cfsat-') as workspace:
        yield output, trace, workspace


def ensure_parallel_workspaces(dataset, workers, workspace):
    family = {'polybench': 'polyBench', 'cbench': 'cBench',
              'others': 'others', 'cpu2017': 'cpu2017'}[dataset]
    source = Path(LOCAL_DATASET_ROOT) / family
    roots = []
    for slot in range(workers):
        root = Path(workspace) / f'worker_{slot}'
        target = root / family
        if not target.exists():
            print(f'[workspace] copy {family} -> worker_{slot}', flush=True)
            root.mkdir(exist_ok=True)
            if sys.platform.startswith('linux'):
                subprocess.run(['cp', '-a', '--reflink=auto', source, target], check=True)
            else:
                shutil.copytree(source, target, symlinks=True)
            if dataset == 'cbench':
                for relative in ('consumer_mad/src/audio_esd.c',
                                 'security_pgp_d/src/gettime.c',
                                 'security_pgp_e/src/gettime.c'):
                    path = target / relative
                    if path.is_file() and not Path(str(path) + '.disabled').exists():
                        path.rename(str(path) + '.disabled')
        roots.append(str(root) + os.sep)
    return roots
