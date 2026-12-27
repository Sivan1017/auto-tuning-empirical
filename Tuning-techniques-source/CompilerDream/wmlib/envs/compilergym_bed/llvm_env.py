import os
import enum
from functools  import reduce
import compiler_gym.wrappers
import compiler_gym.datasets
import compiler_gym
import compiler_gym.envs
import compiler_gym.envs.llvm.datasets
from compiler_gym.envs.llvm import make_benchmark
from itertools import chain, islice, cycle
from typing import *
from compiler_gym.wrappers import CompilerEnvWrapper
from .wrappers import *
from .llvm_programl_env import *
from .utils import random_with_replacement, random_id_iter, find_file
from random import shuffle
from copy import deepcopy
import json
import re
import subprocess

from .utils import fix_range, POJUrisReordered


_COMPILERDREAM_CONDA_LIB = "/data/ningran/anaconda3/envs/compilerdream/lib"
if os.path.isdir(_COMPILERDREAM_CONDA_LIB):
    _ld_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if _COMPILERDREAM_CONDA_LIB not in _ld_paths:
        os.environ["LD_LIBRARY_PATH"] = (
            _COMPILERDREAM_CONDA_LIB
            if not os.environ.get("LD_LIBRARY_PATH")
            else _COMPILERDREAM_CONDA_LIB + ":" + os.environ["LD_LIBRARY_PATH"]
        )


RUNTIME_BUILD_TIMEOUT = 60
RUNTIME_RUN_TIMEOUT = 60
RUNTIME_DEFAULT_BUILD_ARGS = ["$CC", "$IN", "-o", "a.out",
                              "-no-pie", "-lstdc++", "-lm", "-lpthread"]
RUNTIME_DEFAULT_RUN_ARGS = ["./a.out"]
AUTOTUNE_DATASET_ROOT = os.path.abspath(os.environ.get("TUNING_DATASET_ROOT", "/data/ningran/auto-tuning-dataset"))
AUTOTUNE_LL_INPUT_ROOT = os.path.join(AUTOTUNE_DATASET_ROOT, "ll_input")
AUTOTUNE_CLANG = os.environ.get("CLANG_PATH", "/data/ningran/llvm-project/build-10/bin/clang-10")
AUTOTUNE_BUILD_TIMEOUT = 300
AUTOTUNE_RUN_TIMEOUT = 300
AUTOTUNE_LIBOMP_DIR = "/data/ningran/llvm-project/build/clang+llvm-9.0.0-x86_64-linux-gnu-ubuntu-18.04/lib"

POLYBENCH_NAME_TO_PATH = {
    "correlation": "datamining/correlation",
    "covariance": "datamining/covariance",
    "gemm": "linear-algebra/blas/gemm",
    "gemver": "linear-algebra/blas/gemver",
    "gesummv": "linear-algebra/blas/gesummv",
    "symm": "linear-algebra/blas/symm",
    "syr2k": "linear-algebra/blas/syr2k",
    "syrk": "linear-algebra/blas/syrk",
    "trmm": "linear-algebra/blas/trmm",
    "2mm": "linear-algebra/kernels/2mm",
    "3mm": "linear-algebra/kernels/3mm",
    "atax": "linear-algebra/kernels/atax",
    "bicg": "linear-algebra/kernels/bicg",
    "doitgen": "linear-algebra/kernels/doitgen",
    "mvt": "linear-algebra/kernels/mvt",
    "cholesky": "linear-algebra/solvers/cholesky",
    "durbin": "linear-algebra/solvers/durbin",
    "gramschmidt": "linear-algebra/solvers/gramschmidt",
    "lu": "linear-algebra/solvers/lu",
    "ludcmp": "linear-algebra/solvers/ludcmp",
    "trisolv": "linear-algebra/solvers/trisolv",
    "deriche": "medley/deriche",
    "floyd-warshall": "medley/floyd-warshall",
    "nussinov": "medley/nussinov",
    "adi": "stencils/adi",
    "fdtd-2d": "stencils/fdtd-2d",
    "heat-3d": "stencils/heat-3d",
    "jacobi-1d": "stencils/jacobi-1d",
    "jacobi-2d": "stencils/jacobi-2d",
    "seidel-2d": "stencils/seidel-2d",
}

CPU2017_EXE_NAME = {
    "600.perlbench_s": "perlbench_s",
    "602.gcc_s": "sgcc",
    "605.mcf_s": "mcf_s",
    "619.lbm_s": "lbm_s",
    "620.omnetpp_s": "omnetpp_s",
    "623.xalancbmk_s": "xalancbmk_s",
    "625.x264_s": "x264_s",
    "631.deepsjeng_s": "deepsjeng_s",
    "638.imagick_s": "imagick_s",
    "641.leela_s": "leela_s",
    "644.nab_s": "nab_s",
    "657.xz_s": "xz_s",
}

CPU2017_OPENMP_PROJECTS = {
    "619.lbm_s",
    "638.imagick_s",
    "644.nab_s",
    "657.xz_s",
}


def _shell_cmd(command):
    return ["/bin/bash", "-lc", command]


def _quote(value):
    import shlex
    return shlex.quote(str(value))


def _project_from_ll_path(path):
    name = os.path.splitext(os.path.basename(path))[0]
    if ".part" in name:
        raise ValueError(f"Split IR part is not a runnable project-level benchmark: {path}")
    if "__" not in name:
        raise ValueError(f"Autotune ll_input name must be '<dataset>__<project>.ll': {path}")
    dataset, project = name.split("__", 1)
    return dataset, project


def _llvm_tool_from_clang(clang_path, tool):
    clang_dir = os.path.dirname(clang_path)
    if not clang_dir:
        return tool
    return os.path.join(clang_dir, tool)


def _materialize_ll_as_bc(path, clang_path=AUTOTUNE_CLANG):
    if not path.endswith(".ll"):
        return path
    cache_dir = os.path.join(os.path.dirname(path), ".compilerdream_bc")
    os.makedirs(cache_dir, exist_ok=True)
    bc_path = os.path.join(cache_dir, os.path.basename(path)[:-3] + ".bc")
    if os.path.exists(bc_path) and os.path.getmtime(bc_path) >= os.path.getmtime(path):
        return bc_path
    llvm_as = _llvm_tool_from_clang(clang_path, "llvm-as")
    res = subprocess.run([llvm_as, path, "-o", bc_path], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"llvm-as failed for {path}: {res.stderr}")
    return bc_path


def _autotune_project_paths(dataset, project):
    if dataset == "polybench":
        return {
            "project_name": f"polybench_{project}",
            "run_dir": os.path.join(AUTOTUNE_DATASET_ROOT, "polyBench"),
            "exe": os.path.join(AUTOTUNE_DATASET_ROOT, "polyBench", "a.out"),
        }
    if dataset == "cbench":
        src_dir = os.path.join(AUTOTUNE_DATASET_ROOT, "cBench", project, "src")
        return {
            "project_name": f"cbench_{project}",
            "run_dir": src_dir,
            "exe": os.path.join(src_dir, "a.out"),
        }
    if dataset == "others":
        others_base = os.path.join(AUTOTUNE_DATASET_ROOT, "others")
        rel = {
            "coremark": ("coremark", "coremark.exe"),
            "lulesh": ("LULESH", "lulesh2.0"),
            "minife": ("miniFE-2.1.0/ref/src", "miniFE.x"),
        }[project]
        return {
            "project_name": f"others_{project}",
            "run_dir": os.path.join(others_base, rel[0]),
            "exe": os.path.join(others_base, rel[0], rel[1]),
        }
    if dataset == "cpu2017":
        spec_base = os.path.join(AUTOTUNE_DATASET_ROOT, "cpu2017")
        exe_name = CPU2017_EXE_NAME[project]
        run_root = os.path.join(spec_base, "benchspec", "CPU", project, "run")
        run_dirs = [
            os.path.join(run_root, f"run_peak_train_mytest-m64.0000"),
            os.path.join(run_root, f"run_peak_test_mytest-m64.0000"),
        ]
        run_dir = next((p for p in run_dirs if os.path.isdir(p)), run_dirs[-1])
        return {
            "project_name": f"cpu2017_{project}",
            "run_dir": run_dir,
            "exe": os.path.join(run_dir, f"{exe_name}_peak.mytest-m64"),
            "spec_base": spec_base,
        }
    raise ValueError(f"Unsupported autotune dataset: {dataset}")


def _autotune_build_args(dataset, project, paths, clang_path, compile_args=None):
    clang = clang_path
    if dataset == "others" and project in ("lulesh", "minife"):
        clang_dir = os.path.dirname(clang_path)
        clang = os.path.join(clang_dir, "clang++") if clang_dir else "clang++"
    compile_args = compile_args or []
    link_flags = ["-no-pie", "-lm", "-lpthread", "-lstdc++"]
    if dataset == "cbench" and project in ("consumer_mad", "office_ghostscript"):
        link_flags.append("-lz")
    if dataset == "cpu2017":
        link_flags.append("-lz")
        if project in CPU2017_OPENMP_PROJECTS:
            link_flags.extend([
                f"-L{AUTOTUNE_LIBOMP_DIR}",
                f"-Wl,-rpath,{AUTOTUNE_LIBOMP_DIR}",
                "-lomp",
            ])
    return [clang, "$IN", *compile_args, *link_flags, "-o", paths["exe"]]


def _autotune_run_args(dataset, project, paths):
    run_dir = _quote(paths["run_dir"])
    if dataset == "polybench":
        return _shell_cmd(f"cd {run_dir} && ./a.out 2>output.txt")
    if dataset == "cbench":
        return _shell_cmd(f"cd {run_dir} && ./__run 1")
    if dataset == "others":
        if project == "coremark":
            return _shell_cmd(f"cd {run_dir} && ./coremark.exe 0x0 0x0 0x66 50000 7 1 2000")
        if project == "lulesh":
            return _shell_cmd(f"cd {run_dir} && ./lulesh2.0 -s 30")
        if project == "minife":
            return _shell_cmd(f"cd {run_dir} && ./miniFE.x nx=50 ny=50 nz=50")
    if dataset == "cpu2017":
        specinvoke = os.path.join(paths["spec_base"], "bin", "specinvoke")
        return [
            specinvoke,
            "-d", paths["run_dir"],
            "-f", "speccmds.cmd",
            "-q",
            "-e", "speccmds.err",
            "-o", "speccmds.stdout",
        ]
    raise ValueError(f"Unsupported autotune project: {dataset}__{project}")


def make_autotune_runtime_benchmark(uri_or_path,
                                    clang_path=AUTOTUNE_CLANG,
                                    build_timeout=AUTOTUNE_BUILD_TIMEOUT,
                                    run_timeout=AUTOTUNE_RUN_TIMEOUT,
                                    compile_args=None):
    from compiler_gym.service.proto import BenchmarkDynamicConfig, Command

    path = uri_or_path[len("file://"):] if isinstance(uri_or_path, str) and \
        uri_or_path.startswith("file://") else uri_or_path
    dataset, project = _project_from_ll_path(path)
    paths = _autotune_project_paths(dataset, project)
    bench_path = _materialize_ll_as_bc(path, clang_path)
    bench = make_benchmark(bench_path)
    bench.proto.dynamic_config.MergeFrom(
        BenchmarkDynamicConfig(
            build_cmd=Command(
                argument=_autotune_build_args(dataset, project, paths, clang_path, compile_args=compile_args),
                outfile=[paths["exe"]],
                timeout_seconds=build_timeout,
            ),
            run_cmd=Command(
                argument=_autotune_run_args(dataset, project, paths),
                timeout_seconds=run_timeout,
            ),
        )
    )
    return bench


def ensure_autotune_metadata(root=AUTOTUNE_LL_INPUT_ROOT, metadata_name="metadata_autotune.json"):
    metadata_path = os.path.join(root, metadata_name)
    if os.path.exists(metadata_path):
        return metadata_path
    entries = []
    for subset in ("polybench", "others", "cbench", "cpu2017"):
        subset_dir = os.path.join(root, subset)
        if not os.path.isdir(subset_dir):
            continue
        for file in sorted(os.listdir(subset_dir)):
            if not file.endswith(".ll"):
                continue
            if re.search(r"\.part\d+\.ll$", file):
                continue
            entries.append(os.path.join(subset, file))
    with open(metadata_path, "w") as f:
        json.dump(entries, f, indent=2)
    print("Autotune metadata write to", metadata_path, "count", len(entries))
    return metadata_path


def make_runtime_benchmark(uri_or_path,
                           build_args=None,
                           run_args=None,
                           build_timeout=RUNTIME_BUILD_TIMEOUT,
                           run_timeout=RUNTIME_RUN_TIMEOUT):
    from compiler_gym.service.proto import BenchmarkDynamicConfig, Command

    path = uri_or_path[len("file://"):] if isinstance(uri_or_path, str) and \
        uri_or_path.startswith("file://") else uri_or_path
    bench = make_benchmark(path)
    if build_args is None:
        build_args = list(RUNTIME_DEFAULT_BUILD_ARGS)
    if run_args is None:
        run_args = list(RUNTIME_DEFAULT_RUN_ARGS)
    bench.proto.dynamic_config.MergeFrom(
        BenchmarkDynamicConfig(
            build_cmd=Command(argument=build_args, outfile=["a.out"],
                              timeout_seconds=build_timeout),
            run_cmd=Command(argument=run_args, timeout_seconds=run_timeout),
        )
    )
    return bench


class DatasetNames(enum.Enum):
    csmith = 0
    github = 1
    tensorflow = 2
    all = 3
    suball = 1003
    suball_extend = 1004
    cbench = 4
    csmith_github_tensorflow = 5
    linux = 6
    poj = 7
    anghabench = 8
    blas = 9
    chstone = 10
    clgen = 11
    mibench = 12
    npb = 13
    opencv = 14
    llvm_stress = 15
    coreset_nvp_test = 16
    coreset_nvp_zeroshot = 17
    cbench22 = 18
    null = 100
    file_dataset = 101
    single_file = 102
    multiple = 103


class BenchmarksManageWrapper(CompilerEnvWrapper):

    def __init__(self,
                 env: CompilerEnv,
                 dataset: DatasetNames = DatasetNames.csmith,
                 start: int = 0,
                 total: int = -1,
                 offset: int = 0,
                 step: int = 1,
                 if_random: bool = False,
                 if_cycle: bool = True,
                 dataset_path: str = None,
                 metadata_name: str = None,
                 auto_switch_benchmark=True,
                 iterate_seed = 0,
                 programl_max_node=MAX_NODES,
                 programl_max_edge=MAX_EDGES,
                 file_dataset_select=None,
                 runnable=False,
                 runtime_benchmark_kind="default",
                 runtime_clang_path=AUTOTUNE_CLANG,
                 runtime_build_timeout=RUNTIME_BUILD_TIMEOUT,
                 runtime_run_timeout=RUNTIME_RUN_TIMEOUT,
                 ):
        super().__init__(env)
        self.dataset = dataset
        self.start, self.total, self.offset, self.gap = start, total, offset, step
        self.if_cycle, self.if_random = if_cycle, if_random
        self.auto_switch_benchmark = auto_switch_benchmark
        self.runnable = runnable
        self.runtime_benchmark_kind = runtime_benchmark_kind
        self.runtime_clang_path = runtime_clang_path
        self.runtime_build_timeout = runtime_build_timeout
        self.runtime_run_timeout = runtime_run_timeout
        self._last_benchmark = None
        self.iterate_seed = iterate_seed
        self.programl_max_node, self.programl_max_edge = programl_max_node, programl_max_edge
        if self.dataset == DatasetNames.file_dataset or self.dataset == DatasetNames.single_file:
            assert dataset_path, "file_dataset must specify path to the files."
        self.dataset_path = dataset_path
        self.metadata_name = metadata_name
        self.file_dataset_select = file_dataset_select
        
        self.dataset_name = str(dataset).split(".")[1]
        if self.dataset is DatasetNames.file_dataset or self.dataset is DatasetNames.single_file:
            self.dataset_name = "file::" + self.dataset_path

        if dataset == DatasetNames.null:
            return
        else:
            self.benchmarks, self.benchmark_count = self.get_benchmark_iterator(dataset) 
        if if_cycle and not if_random:
            self.benchmarks = cycle(self.benchmarks)
        dataset_show_name = \
            dataset_path if dataset == DatasetNames.single_file or dataset == DatasetNames.file_dataset\
                else str(dataset).split('.')[-1]
        end = start+total if total>=0 else self.benchmark_count
        import os
        print(
            f"[{self.env.name}] Loaded {self.benchmark_count} benchmarks from {dataset_show_name} st:{start}-tot:{total}-step:{step}-offset:{offset}-pid:{os.getpid()}"
            + (f"-seed:{self.benchmarks.seed}" if hasattr(self.benchmarks, 'seed') else ""))

    def get_benchmark_iterator(self, dataset:DatasetNames):
        if dataset == DatasetNames.null:
            return None, None
        elif dataset == DatasetNames.single_file:
            return  self.singleBenchmarkFile(
                path=self.dataset_path, 
            )
        elif dataset == DatasetNames.file_dataset:
            name_suffix = ".ll" if self.runtime_benchmark_kind == "autotune_ll_input" else ".bc"
            return self.benchmarkIterFromFile(
                start=self.start, total=self.total, path=self.dataset_path,
                offset=self.offset, step=self.gap, random=self.if_random,
                name_suffix=name_suffix, programl_max_node=self.programl_max_node,
                programl_max_edge=self.programl_max_edge, metadata_name = self.metadata_name,
                file_dataset_select=self.file_dataset_select,
            )
        elif dataset == DatasetNames.suball_extend:
            builtin_data_iter, builtin_data_len = self.benchmarkIterFromDataset(
                dataset=DatasetNames.suball, start=self.start, total=self.total, offset=self.offset, step=self.gap, random=self.if_random
            )
            file_data_iter, file_data_len = self.benchmarkIterFromFile(
                start=self.start, total=self.total * 2, path=self.dataset_path,
                offset=self.offset, step=self.gap, random=self.if_random,
                name_suffix=".bc", programl_max_node=self.programl_max_node,
                programl_max_edge=self.programl_max_edge, metadata_name = self.metadata_name,
                file_dataset_select=self.file_dataset_select,
            )
            print("Suball_extend: builtin:", builtin_data_len, "file:", file_data_len)
            return chain(builtin_data_iter, file_data_iter), builtin_data_len + file_data_len
        else:
            return self.benchmarkIterFromDataset(
                dataset=dataset, start=self.start, total=self.total, offset=self.offset, step=self.gap, random=self.if_random
            )
    
    def benchmarkCount(self):
        return self.benchmark_count

    def benchmarkName(self):
        return str(self.benchmark)
    
    def datasetName(self):
        return self.dataset_name

    def reset(self, switch_benchmark=None, **kwargs):
        if switch_benchmark is None:
            switch_benchmark = self.auto_switch_benchmark
        self.step_count = 0
        self.actions_hist = []
        if switch_benchmark:
            benchmark = next(self.benchmarks)
        elif self.runnable or self.runtime_benchmark_kind == "autotune_ll_input":
            benchmark = self._last_benchmark
        else:
            benchmark = str(self.env.benchmark)
        self.total_reward = 0.0
        MAX_RETRY = 128
        for i in range(MAX_RETRY):
            try:
                bench_arg = benchmark
                if isinstance(bench_arg, str) and \
                        self.runtime_benchmark_kind == "autotune_ll_input":
                    if self.runnable:
                        bench_arg = make_autotune_runtime_benchmark(
                            bench_arg,
                            clang_path=self.runtime_clang_path,
                            build_timeout=self.runtime_build_timeout,
                            run_timeout=self.runtime_run_timeout,
                        )
                    else:
                        path = bench_arg[len("file://"):] \
                            if bench_arg.startswith("file://") else bench_arg
                        bench_arg = make_benchmark(_materialize_ll_as_bc(
                            path, self.runtime_clang_path))
                elif self.runnable and isinstance(bench_arg, str):
                    bench_arg = make_runtime_benchmark(
                        bench_arg,
                        build_timeout=self.runtime_build_timeout,
                        run_timeout=self.runtime_run_timeout,
                    )
                obs = self.env.reset(benchmark=bench_arg, **kwargs)
                if self.env.observation['IrInstructionCountO0'] <= 0:
                    raise Exception(f"Empty benchmark:{benchmark}")
                if self.runnable or self.runtime_benchmark_kind == "autotune_ll_input":
                    self._last_benchmark = bench_arg
                return obs
            except Exception as e:
                print(
                    f"[Warning] reset() failed, retrying...({i}/{MAX_RETRY}) {benchmark}:{e}")
                benchmark = next(self.benchmarks)

        raise Exception(f"[Error] Failed to reset enviornment!({benchmark})")

    def fork(self):
        fork_env = BenchmarksManageWrapper(
            self.env.fork(),
            dataset=DatasetNames.null,
            start=self.start,
            total=self.total,
            offset=self.offset,
            step=self.gap,
            if_random=self.if_random,
            if_cycle=self.if_cycle,
            dataset_path=self.dataset_path,
            metadata_name=self.metadata_name,
            auto_switch_benchmark=self.auto_switch_benchmark,
            programl_max_node=self.programl_max_node,
            iterate_seed = self.iterate_seed,
            programl_max_edge=self.programl_max_edge,
            file_dataset_select=self.file_dataset_select,
            runnable=self.runnable,
            runtime_benchmark_kind=self.runtime_benchmark_kind,
            runtime_clang_path=self.runtime_clang_path,
            runtime_build_timeout=self.runtime_build_timeout,
            runtime_run_timeout=self.runtime_run_timeout,
        )
        fork_env.dataset = self.dataset
        fork_env.dataset_name = self.dataset_name
        fork_env.benchmarks = copy.copy(self.benchmarks)
        fork_env._last_benchmark = self._last_benchmark
        return fork_env

    def skip_benchmark(self):
        return next(self.benchmarks)
    
    def switch_benchmark(self):
        try:
            self.env.reset(benchmark=next(self.benchmarks))
            return True
        except StopIteration as e:
            return False

    def singleBenchmarkFile(
        self,
        path: str,
    ):
        if not os.path.exists(path):
            print(f"[Error] file \'{path}\' not exists.")
            return None, None
        itera = [make_benchmark(path)]
        count = 1
        return iter(itera), count

    def benchmarkIterFromFile(
        self,
        start: int,
        total: int,
        path: str,
        offset: int = 0,
        step:  int = 1,
        random: bool=False,
        name_suffix: str = ".bc",
        metadata_name = None,
        programl_max_node = MAX_NODES,
        programl_max_edge = MAX_EDGES,
        file_dataset_select = None,
    ):
        file_name_list = []
        loaded = False
        
        if file_dataset_select is not None:
            with open(os.path.join(path, "datasets.json"), 'r') as f:
                datasets_dict = json.load(f)
                metadata_name = datasets_dict[file_dataset_select]
        
        if metadata_name is None: metadata_name = "metadata.json"
        metadata_name = find_file(path, metadata_name)
        
        if metadata_name is not None and os.path.exists(metadata_name):
            with open(metadata_name, 'r') as f:
                file_name_list = json.loads(f.read())
                print("Metadata loaded from", metadata_name)
                loaded = True
        else:
            metadata_name = os.path.join(path, "metadata.json")
            for dirpath, dirs, files in os.walk(path):
                for file in files:
                    prefix, suffix = os.path.splitext(file)
                    if name_suffix is None or name_suffix == suffix:
                        file_name_list.append(file)
                            
            def key_func(file_path: str):
                import re
                file_path = os.path.basename(file_path)
                number = re.findall("\d+", str(file_path))
                number = [0]+number
                MOD_V = 998244353
                POW_V = 19260817
                if not number:
                    return -1
                tot = 0
                for i in number:
                    tot = tot * POW_V + int(i)
                return tot*MOD_V + \
                    reduce(lambda x,y: (x*POW_V+y)%MOD_V, bytearray(file_path, encoding='utf-8'))
            file_name_list.sort(key=key_func)

        max_node, max_edge = programl_max_node, programl_max_edge

        if max_node and max_edge:
            programl_info_path = os.path.join(path, "programl_info.json")
            if os.path.exists(programl_info_path):
                with open(programl_info_path, "r") as f:
                    info = json.loads(f.read())
                    data: dict = info['data']

                    def filter_func(file_path: str):
                        file_name = os.path.split(file_path)[-1]
                        info = data.get(file_name)
                        if not info:
                            return False
                        return info[0] <= max_node and info[1] <= max_edge
                    file_name_list = list(filter(filter_func, file_name_list))

        benchmark_cnt = len(file_name_list)
        if not loaded:
            with open(metadata_name, 'w') as f:
                f.write(json.dumps(file_name_list))
                print("Metadata write to", metadata_name)   
        print(f"Found total {benchmark_cnt} benchmarks in {path}")

        class FilePathIter:
            def __init__(self, path_list, path, filter_suffix='.bc'):
                self.path = path
                self.path_list = path_list
                self.current_index = 0
                self.filter_suffix = filter_suffix
                
            def __len__(self):
                return len(self.path_list)
            
            def __getitem__(self, index):
                return self.path_list[index]

            def __iter__(self):
                return self

            def __next__(self):
                benchmark = ''
                while not benchmark.endswith(self.filter_suffix):
                    if self.current_index >= len(self.path_list):
                        raise StopIteration()
                    benchmark = "file://" + os.path.join(self.path, self.path_list[self.current_index])
                    self.current_index += 1
                    if not benchmark.endswith(self.filter_suffix):
                        print(f"[Warning] An invalid item exists in metadata file. Ignored. ({benchmark})")
                return benchmark
        iter = FilePathIter(file_name_list, path, filter_suffix=name_suffix)
        start, total = fix_range(start, total, benchmark_cnt)
        iter = islice(iter, start + offset, start + total, step)
        if random:
            iter = random_with_replacement(list(iter), self.iterate_seed)
        return iter, (total - 1 - offset) // step + 1

    def benchmarkIterFromDataset(
        self,
        dataset: DatasetNames = DatasetNames.csmith,
        start: int = 0,
        total: int = -1,
        offset: int = 0,
        step:  int = 1,
        random: bool=False
    ):
        assert step > 0
        assert not( random and (dataset == DatasetNames.all or dataset == DatasetNames.suball or dataset == DatasetNames.csmith_github_tensorflow or dataset == DatasetNames.suball_extend)), "Can't build a random iterator of multiple generator-typed datasets."
        datasets = []
        env = compiler_gym.make("llvm-v0", disable_env_checker=True)
        if dataset == DatasetNames.csmith \
                or dataset == DatasetNames.csmith_github_tensorflow:
            datasets.append(env.datasets["generator://csmith-v0"])

        if dataset == DatasetNames.github \
                or dataset == DatasetNames.csmith_github_tensorflow:
            datasets.append(env.datasets["benchmark://github-v0"])

        if dataset == DatasetNames.tensorflow \
                or dataset == DatasetNames.csmith_github_tensorflow:
            datasets.append(env.datasets["benchmark://tensorflow-v0"])
        if dataset == DatasetNames.linux:
            datasets.append(env.datasets["benchmark://linux-v0"])
        if dataset == DatasetNames.poj:
            datasets.append(env.datasets["benchmark://poj104-v1"])
        if dataset == DatasetNames.cbench:
            datasets.append(env.datasets["benchmark://cbench-v1"])
        if dataset == DatasetNames.anghabench:
            datasets.append(env.datasets["benchmark://anghabench-v1"])
        if dataset == DatasetNames.blas:
            datasets.append(env.datasets["benchmark://blas-v0"])    
        if dataset == DatasetNames.chstone:
            datasets.append(env.datasets["benchmark://chstone-v0"]) 
        if dataset == DatasetNames.clgen:
            datasets.append(env.datasets["benchmark://clgen-v0"])    
        if dataset == DatasetNames.mibench:
            datasets.append(env.datasets["benchmark://mibench-v1"])    
        if dataset == DatasetNames.npb:
            datasets.append(env.datasets["benchmark://npb-v0"]) 
        if dataset == DatasetNames.opencv:
            datasets.append(env.datasets["benchmark://opencv-v0"]) 
        if dataset == DatasetNames.llvm_stress:
            datasets.append(env.datasets["generator://llvm-stress-v0"]) 

        if dataset == DatasetNames.all:
            datasets = [env.datasets["benchmark://anghabench-v1"],
                        env.datasets["benchmark://blas-v0"],
                        env.datasets["benchmark://cbench-v1"],
                        env.datasets["benchmark://chstone-v0"],
                        env.datasets["benchmark://clgen-v0"],
                        env.datasets["generator://csmith-v0"],
                        env.datasets["benchmark://github-v0"],
                        env.datasets["benchmark://linux-v0"],
                        env.datasets["generator://llvm-stress-v0"],
                        env.datasets["benchmark://mibench-v1"],
                        env.datasets["benchmark://npb-v0"],
                        env.datasets["benchmark://opencv-v0"],
                        env.datasets["benchmark://poj104-v1"],
                        env.datasets["benchmark://tensorflow-v0"]]
        if dataset == DatasetNames.suball:
            datasets = [env.datasets["benchmark://blas-v0"],
                        env.datasets["benchmark://cbench-v1"],
                        env.datasets["benchmark://chstone-v0"],
                        env.datasets["benchmark://linux-v0"],
                        env.datasets["benchmark://mibench-v1"],
                        env.datasets["benchmark://npb-v0"],
                        env.datasets["benchmark://opencv-v0"],
                        env.datasets["benchmark://tensorflow-v0"]]
        

        if len(datasets) > 0:
            ret_iter = None
            total_in_total = 0
            _offset = offset
            for dataset in datasets:
                dataset.install()
                _start, _total = fix_range(start, total, len(dataset))
                if _offset >= _total:
                    _offset -= _total
                    continue
                total_in_total += (_total - 1 - _offset) // step + 1
                if "generator" in str(dataset) and random:
                    return random_id_iter(str(dataset), _start + _offset, _start + _total, step, self.iterate_seed), total_in_total
                benchmark_iter = dataset.benchmark_uris()
                if "poj" in next(dataset.benchmark_uris()):
                    benchmark_iter = POJUrisReordered(benchmark_iter)
                dataset_iter = islice(
                    benchmark_iter, _start + _offset, _start + _total, step)
                ret_iter = dataset_iter if ret_iter is None else chain(
                    ret_iter, dataset_iter)
                _offset = (step - (_total-_offset) % step) % step
            env.close()
            del env
            if random:
                ret_iter = random_with_replacement(list(ret_iter), self.iterate_seed)
            return ret_iter, total_in_total

        if len(datasets) == 0:
            if dataset == DatasetNames.cbench22:
                benchmarks = [
                    'benchmark://cbench-v1/adpcm', 
                    'benchmark://cbench-v1/bitcount', 
                    'benchmark://cbench-v1/blowfish', 
                    'benchmark://cbench-v1/bzip2', 
                    'benchmark://cbench-v1/crc32', 
                    'benchmark://cbench-v1/dijkstra', 
                    'benchmark://cbench-v1/gsm', 
                    'benchmark://cbench-v1/ispell', 
                    'benchmark://cbench-v1/jpeg-c', 
                    'benchmark://cbench-v1/jpeg-d', 
                    'benchmark://cbench-v1/lame', 
                    'benchmark://cbench-v1/patricia', 
                    'benchmark://cbench-v1/qsort', 
                    'benchmark://cbench-v1/rijndael', 
                    'benchmark://cbench-v1/sha', 
                    'benchmark://cbench-v1/stringsearch', 
                    'benchmark://cbench-v1/stringsearch2', 
                    'benchmark://cbench-v1/susan', 
                    'benchmark://cbench-v1/tiff2bw', 
                    'benchmark://cbench-v1/tiff2rgba', 
                    'benchmark://cbench-v1/tiffdither', 
                    'benchmark://cbench-v1/tiffmedian'
                    ]
            elif dataset == DatasetNames.coreset_nvp_test:
                from .coreset_nvp_dataset import coreset_nvp_test
                benchmarks = coreset_nvp_test
            elif dataset == DatasetNames.coreset_nvp_zeroshot:
                from .coreset_nvp_dataset import coreset_nvp_zeroshot_test
                benchmarks = coreset_nvp_zeroshot_test
            start, total = fix_range(start, total, len(benchmarks))
            it = islice((env.datasets.benchmark(b)
                        for b in benchmarks), start + offset, start + total, step)
            if random:
                it = random_with_replacement(list(it), self.iterate_seed)
            
            return it, total

        env.close()
        del env
        print(
            f"[Error] benchmarkIterFromDataset: invalid dataset name {dataset} received. Loaded nothing.")
        return []

class NamedEnvWrapper(CompilerEnvWrapper):
    def __init__(self, env: CompilerEnv, name=0):
        super().__init__(env)
        self.name = name
        
class MoreInfoWrapper(CompilerEnvWrapper):
    def __init__(self, env: CompilerEnv):
        super().__init__(env)
    
    def multistep(self, 
                  actions: Iterable[ActionType], 
                  observation_spaces: Optional[Iterable[Union[str, ObservationSpaceSpec]]] = None, 
                  reward_spaces: Optional[Iterable[Union[str, Reward]]] = None, 
                  observations: Optional[Iterable[Union[str, ObservationSpaceSpec]]] = None, 
                  rewards: Optional[Iterable[Union[str, Reward]]] = None):
        observation, reward, done, info = super().multistep(actions, observation_spaces, reward_spaces, observations, rewards)
        info["uri"] = self.benchmark.uri
        info["IrInstructionCount"] = self.observation["IrInstructionCount"]
        info["IrInstructionCountOz"] = self.observation["IrInstructionCountOz"]
        info["IrInstructionCountO0"] = self.observation["IrInstructionCountO0"]
        return observation, reward, done, info


def BuildBasicalEnviornment(
        observation_space: str = "Autophase",
        reward_space: str = "IrInstructionCount",
        action_space: str = "Autophase",
        dataset_name: DatasetNames = DatasetNames.csmith,
        name:str = "basic_env",
        vectorized_observation=False,
        normalize_feature=True,
        action_histogram: bool = True,
        max_step=45,
        leakiness_factor=0.001,
        count_step: bool = False,
        ir_compare_reward: bool = False,
        reduction_reward: bool = False,
        null_action=False,
        oz_action=False,
        ignore_size_limit=False,
        append_llm_hidden_state=False,
        hidden_state_path=None,
        runnable=False,
        runtime_repeat=3,
        runtime_timeout=10,
        **kwargs
    ) -> compiler_gym.CompilerEnv:
    if "Programl" in observation_space:
        env = compiler_gym.make(
            "llvm-v0", observation_space="Programl", disable_env_checker=True
        )
    elif observation_space is not None:
        env = compiler_gym.make("llvm-v0",
                                observation_space=observation_space,
                                disable_env_checker=True)
    else:
        env = compiler_gym.make("llvm-v0", disable_env_checker=True)
    
    env = NamedEnvWrapper(env, name)
    
    if reward_space != "Runtime":
        env.reward_space = reward_space
    else:
        env.reward_space = "IrInstructionCount"
        env = RuntimeReward(env, runtime_repeat=runtime_repeat, runtime_timeout=runtime_timeout)
    if reward_space == "IrInstructionCount":
        env.reward_space = "IrInstructionCountOz"
    if reward_space == "ObjectTextSizeBytes":
        env.reward_space = "ObjectTextSizeOz"

    if action_space == "Autophase":
        env = AutophaseActionSpace(env)
    if action_space == "ClangTuning":
        env = ClangTuningActionSpace(env)
    if action_space == "NoLimit":
        env = NoLimitActionSpace(env)
    if action_space == "Subseq":
        env = SubSequenceSingleStepActionSpace(env)
        env = SubsequenceActionSpace(env, False)
    if action_space == "SubseqAutophase":
        env = SubSequenceSingleStepActionSpace(env)
        env = SubsequenceActionSpace(env, True)
    if action_space == "SubseqAutophaseTruncated":
        env = SubSequenceSingleStepActionSpace(env)
        env = SubsequenceActionSpaceTruncated(env, True)
    if action_space == "SubseqSingleStep":
        env = SubSequenceSingleStepActionSpace(env)
        
    if null_action:
        env = NullActionWrapper(env)
    if oz_action:
        env = OzOptActionWrapper(env)
    
    if not "Programl" in observation_space:
        kwargs['programl_max_node'] = 0
        kwargs['programl_max_edge'] = 0
    if "Programl" in observation_space:
        env = ProgramlWrapper(env, ignore_size_limit=ignore_size_limit, max_node= kwargs['programl_max_node'], max_edge=kwargs['programl_max_edge'])
        env = ObservationToDictionaryWrapper(env, "programl")
        if action_histogram:
            env = AppendActionsHistogram(env, norm_to_episode_len=max_step)
        if "Autophase" in observation_space:
            env = AppendAutophaseObservationWrapper(env, normalize_feature)
    else:
        if normalize_feature and (observation_space is None or "Autophase" in observation_space):
            env = AutophaseNormalizedFeatures(env)
        env = ObservationToDictionaryWrapper(env, 'autophase')
            
        if action_histogram:
            env = AppendActionsHistogram(env, max_step if (observation_space is None or "Autophase" in observation_space) else 0)
            
        if count_step:
            env = StepCountWrapper(env, max_step)
    if append_llm_hidden_state:
        env = AppendLLMHiddenstatesObservationWrapper(env, hidden_state_path=hidden_state_path)

    env = ClampedReward(
        env, leakiness_factor=leakiness_factor)

    env = JustKeepGoingEnv(env)
    
    env = MultiStepTimeLimit(
        env, max_step=max_step)

    if ir_compare_reward:
        print("use IrCompare reward")
        env = BinaryRewardWrapper(env)

    if reduction_reward:
        print("use Reduction reward")
        env = ReductionRewardWrapper(env)
        
    env = BenchmarksManageWrapper(env, **{**{"dataset":dataset_name, "runnable":runnable}, **kwargs})
        
    env = MoreInfoWrapper(env)

    if vectorized_observation:
        env = MergeVectorObservationWrapper(env)

    return env
