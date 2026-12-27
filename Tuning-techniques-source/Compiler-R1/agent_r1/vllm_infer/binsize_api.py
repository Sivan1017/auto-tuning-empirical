import os, re, subprocess, time, sys, signal
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from study_protocol import CLANG_FLAGS_PATH, GCC_FLAGS_PATH, canonical_flags

_spec_configs = {}


def write_log(log_file, round_cnt, cur_perf, cur_seq, best_perf, best_seq):
    now_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = f"{now_time} round {round_cnt} : < cur_best_perf {round(float(cur_perf), 6)}, cur_best_seq {cur_seq} > | < cur_perf {round(float(best_perf), 6)}, cur_seq {best_seq} >"
    with open(log_file, 'a') as f:
        f.write(content)
        f.write('\n')


def _preexec_setpgrp():
    os.setpgrp()


def _measure_perf_stat(run_cmd, n_runs=1, timeout=120):
    timeout = int(os.environ.get("CFSAT_RUN_TIMEOUT", timeout))
    times = []
    for _ in range(n_runs):
        t_start = time.time()
        try:
            result = subprocess.run(
                run_cmd,
                shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return -1
        t_elapsed = time.time() - t_start
        if result.returncode != 0:
            return -1
        times.append(t_elapsed)
    return sum(times) / len(times) if times else -1


in_autodl = False

class AbsolutePathRecorder:
    def __init__(self):
        self.projectsFolder = '/data/ningran/auto-tuning-dataset/'
        if in_autodl:
            self.projectsFolder = '/root/autodl-tmp/dataset/'
        root = os.environ.get("CFSAT_DATASET_ROOT") or os.environ.get("TUNING_DATASET_ROOT")
        if root:
            self.projectsFolder = os.path.join(os.path.abspath(root), "")

        self.cpu2017_base   = f'{self.projectsFolder}cpu2017/'
        self.cbench_base    = f'{self.projectsFolder}cBench/'
        self.polybench_base = f'{self.projectsFolder}polyBench/'
        self.others_base    = f'{self.projectsFolder}others/'

        self.polybench_name_to_path = {
            'correlation':    'datamining/correlation',
            'covariance':     'datamining/covariance',
            'gemm':           'linear-algebra/blas/gemm',
            'gemver':         'linear-algebra/blas/gemver',
            'gesummv':        'linear-algebra/blas/gesummv',
            'symm':           'linear-algebra/blas/symm',
            'syr2k':          'linear-algebra/blas/syr2k',
            'syrk':           'linear-algebra/blas/syrk',
            'trmm':           'linear-algebra/blas/trmm',
            '2mm':            'linear-algebra/kernels/2mm',
            '3mm':            'linear-algebra/kernels/3mm',
            'atax':           'linear-algebra/kernels/atax',
            'bicg':           'linear-algebra/kernels/bicg',
            'doitgen':        'linear-algebra/kernels/doitgen',
            'mvt':            'linear-algebra/kernels/mvt',
            'cholesky':       'linear-algebra/solvers/cholesky',
            'durbin':         'linear-algebra/solvers/durbin',
            'gramschmidt':    'linear-algebra/solvers/gramschmidt',
            'lu':             'linear-algebra/solvers/lu',
            'ludcmp':         'linear-algebra/solvers/ludcmp',
            'trisolv':        'linear-algebra/solvers/trisolv',
            'deriche':        'medley/deriche',
            'floyd-warshall': 'medley/floyd-warshall',
            'nussinov':       'medley/nussinov',
            'adi':            'stencils/adi',
            'fdtd-2d':        'stencils/fdtd-2d',
            'heat-3d':        'stencils/heat-3d',
            'jacobi-1d':      'stencils/jacobi-1d',
            'jacobi-2d':      'stencils/jacobi-2d',
            'seidel-2d':      'stencils/seidel-2d',
        }

        self.project_name_to_srcpath = {
            'cpu2017_602.gcc_s':        'benchspec/CPU/602.gcc_s/build/build_peak_mytest-m64.0000',
            'cpu2017_600.perlbench_s':  'benchspec/CPU/600.perlbench_s/build/build_peak_mytest-m64.0000',
            'cpu2017_638.imagick_s':    'benchspec/CPU/638.imagick_s/build/build_peak_mytest-m64.0000',
            'cpu2017_623.xalancbmk_s':  'benchspec/CPU/623.xalancbmk_s/build/build_peak_mytest-m64.0000',

            'cpu2017_605.mcf_s':        'benchspec/CPU/605.mcf_s/build/build_peak_mytest-m64.0000',
            'cpu2017_620.omnetpp_s':    'benchspec/CPU/620.omnetpp_s/build/build_peak_mytest-m64.0000',
            'cpu2017_625.x264_s':       'benchspec/CPU/625.x264_s/build/build_peak_mytest-m64.0000',
            'cpu2017_631.deepsjeng_s':  'benchspec/CPU/631.deepsjeng_s/build/build_peak_mytest-m64.0000',

            'cpu2017_641.leela_s':      'benchspec/CPU/641.leela_s/build/build_peak_mytest-m64.0000',
            'cpu2017_657.xz_s':         'benchspec/CPU/657.xz_s/build/build_peak_mytest-m64.0000',
            'cpu2017_619.lbm_s':        'benchspec/CPU/619.lbm_s/build/build_peak_mytest-m64.0000',
            'cpu2017_644.nab_s':        'benchspec/CPU/644.nab_s/build/build_peak_mytest-m64.0000',


            'cbench_automotive_bitcount':  'automotive_bitcount/src',
            'cbench_automotive_qsort1':    'automotive_qsort1/src',
            'cbench_automotive_susan_c':   'automotive_susan_c/src',
            'cbench_automotive_susan_e':   'automotive_susan_e/src',
            'cbench_automotive_susan_s':   'automotive_susan_s/src',
            'cbench_bzip2d':               'bzip2d/src',
            'cbench_bzip2e':               'bzip2e/src',
            'cbench_consumer_jpeg_c':      'consumer_jpeg_c/src',
            'cbench_consumer_jpeg_d':      'consumer_jpeg_d/src',
            'cbench_consumer_lame':        'consumer_lame/src',
            'cbench_consumer_mad':         'consumer_mad/src',
            'cbench_consumer_tiff2bw':     'consumer_tiff2bw/src',
            'cbench_consumer_tiff2rgba':   'consumer_tiff2rgba/src',
            'cbench_consumer_tiffdither':  'consumer_tiffdither/src',
            'cbench_consumer_tiffmedian':  'consumer_tiffmedian/src',
            'cbench_network_dijkstra':     'network_dijkstra/src',
            'cbench_network_patricia':     'network_patricia/src',
            'cbench_office_ghostscript':   'office_ghostscript/src',
            'cbench_office_ispell':        'office_ispell/src',
            'cbench_office_rsynth':        'office_rsynth/src',
            'cbench_office_stringsearch1': 'office_stringsearch1/src',
            'cbench_security_blowfish_d':  'security_blowfish_d/src',
            'cbench_security_blowfish_e':  'security_blowfish_e/src',
            'cbench_security_pgp_d':       'security_pgp_d/src',
            'cbench_security_pgp_e':       'security_pgp_e/src',
            'cbench_security_rijndael_d':  'security_rijndael_d/src',
            'cbench_security_rijndael_e':  'security_rijndael_e/src',
            'cbench_security_sha':         'security_sha/src',
            'cbench_telecom_adpcm_c':      'telecom_adpcm_c/src',
            'cbench_telecom_adpcm_d':      'telecom_adpcm_d/src',
            'cbench_telecom_CRC32':        'telecom_CRC32/src',
            'cbench_telecom_gsm':          'telecom_gsm/src',

            'others_coremark': 'coremark',
            'others_lulesh':   'LULESH',
            'others_minife':   'miniFE-2.1.0/ref/src',

            'polybench_correlation':    'datamining/correlation',
            'polybench_covariance':     'datamining/covariance',
            'polybench_gemm':           'linear-algebra/blas/gemm',
            'polybench_gemver':         'linear-algebra/blas/gemver',
            'polybench_gesummv':        'linear-algebra/blas/gesummv',
            'polybench_symm':           'linear-algebra/blas/symm',
            'polybench_syr2k':          'linear-algebra/blas/syr2k',
            'polybench_syrk':           'linear-algebra/blas/syrk',
            'polybench_trmm':           'linear-algebra/blas/trmm',
            'polybench_2mm':            'linear-algebra/kernels/2mm',
            'polybench_3mm':            'linear-algebra/kernels/3mm',
            'polybench_atax':           'linear-algebra/kernels/atax',
            'polybench_bicg':           'linear-algebra/kernels/bicg',
            'polybench_doitgen':        'linear-algebra/kernels/doitgen',
            'polybench_mvt':            'linear-algebra/kernels/mvt',
            'polybench_cholesky':       'linear-algebra/solvers/cholesky',
            'polybench_durbin':         'linear-algebra/solvers/durbin',
            'polybench_gramschmidt':    'linear-algebra/solvers/gramschmidt',
            'polybench_lu':             'linear-algebra/solvers/lu',
            'polybench_ludcmp':         'linear-algebra/solvers/ludcmp',
            'polybench_trisolv':        'linear-algebra/solvers/trisolv',
            'polybench_deriche':        'medley/deriche',
            'polybench_floyd-warshall': 'medley/floyd-warshall',
            'polybench_nussinov':       'medley/nussinov',
            'polybench_adi':            'stencils/adi',
            'polybench_fdtd-2d':        'stencils/fdtd-2d',
            'polybench_heat-3d':        'stencils/heat-3d',
            'polybench_jacobi-1d':      'stencils/jacobi-1d',
            'polybench_jacobi-2d':      'stencils/jacobi-2d',
            'polybench_seidel-2d':      'stencils/seidel-2d',
        }

        self.project_name_to_exepath = {
            'cpu2017_602.gcc_s':        'benchspec/CPU/602.gcc_s/build/build_peak_mytest-m64.0000/sgcc',
            'cpu2017_600.perlbench_s':  'benchspec/CPU/600.perlbench_s/build/build_peak_mytest-m64.0000/perlbench_s',
            'cpu2017_638.imagick_s':    'benchspec/CPU/638.imagick_s/build/build_peak_mytest-m64.0000/imagick_s',
            'cpu2017_623.xalancbmk_s':  'benchspec/CPU/623.xalancbmk_s/build/build_peak_mytest-m64.0000/xalancbmk_s',

            'cpu2017_605.mcf_s':        'benchspec/CPU/605.mcf_s/build/build_peak_mytest-m64.0000/mcf_s',
            'cpu2017_620.omnetpp_s':    'benchspec/CPU/620.omnetpp_s/build/build_peak_mytest-m64.0000/omnetpp_s',
            'cpu2017_625.x264_s':       'benchspec/CPU/625.x264_s/build/build_peak_mytest-m64.0000/x264_s',
            'cpu2017_631.deepsjeng_s':  'benchspec/CPU/631.deepsjeng_s/build/build_peak_mytest-m64.0000/deepsjeng_s',

            'cpu2017_641.leela_s':      'benchspec/CPU/641.leela_s/build/build_peak_mytest-m64.0000/leela_s',
            'cpu2017_657.xz_s':         'benchspec/CPU/657.xz_s/build/build_peak_mytest-m64.0000/xz_s',
            'cpu2017_619.lbm_s':        'benchspec/CPU/619.lbm_s/build/build_peak_mytest-m64.0000/lbm_s',
            'cpu2017_644.nab_s':        'benchspec/CPU/644.nab_s/build/build_peak_mytest-m64.0000/nab_s',


            'others_coremark': 'coremark/coremark.exe',
            'others_lulesh':   'LULESH/lulesh2.0',
            'others_minife':   'miniFE-2.1.0/ref/src/miniFE.x',

            'cbench_automotive_bitcount':  'automotive_bitcount/src/a.out',
            'cbench_automotive_qsort1':    'automotive_qsort1/src/a.out',
            'cbench_automotive_susan_c':   'automotive_susan_c/src/a.out',
            'cbench_automotive_susan_e':   'automotive_susan_e/src/a.out',
            'cbench_automotive_susan_s':   'automotive_susan_s/src/a.out',
            'cbench_bzip2d':               'bzip2d/src/a.out',
            'cbench_bzip2e':               'bzip2e/src/a.out',
            'cbench_consumer_jpeg_c':      'consumer_jpeg_c/src/a.out',
            'cbench_consumer_jpeg_d':      'consumer_jpeg_d/src/a.out',
            'cbench_consumer_lame':        'consumer_lame/src/a.out',
            'cbench_consumer_mad':         'consumer_mad/src/a.out',
            'cbench_consumer_tiff2bw':     'consumer_tiff2bw/src/a.out',
            'cbench_consumer_tiff2rgba':   'consumer_tiff2rgba/src/a.out',
            'cbench_consumer_tiffdither':  'consumer_tiffdither/src/a.out',
            'cbench_consumer_tiffmedian':  'consumer_tiffmedian/src/a.out',
            'cbench_network_dijkstra':     'network_dijkstra/src/a.out',
            'cbench_network_patricia':     'network_patricia/src/a.out',
            'cbench_office_ghostscript':   'office_ghostscript/src/a.out',
            'cbench_office_ispell':        'office_ispell/src/a.out',
            'cbench_office_rsynth':        'office_rsynth/src/a.out',
            'cbench_office_stringsearch1': 'office_stringsearch1/src/a.out',
            'cbench_security_blowfish_d':  'security_blowfish_d/src/a.out',
            'cbench_security_blowfish_e':  'security_blowfish_e/src/a.out',
            'cbench_security_pgp_d':       'security_pgp_d/src/a.out',
            'cbench_security_pgp_e':       'security_pgp_e/src/a.out',
            'cbench_security_rijndael_d':  'security_rijndael_d/src/a.out',
            'cbench_security_rijndael_e':  'security_rijndael_e/src/a.out',
            'cbench_security_sha':         'security_sha/src/a.out',
            'cbench_telecom_adpcm_c':      'telecom_adpcm_c/src/a.out',
            'cbench_telecom_adpcm_d':      'telecom_adpcm_d/src/a.out',
            'cbench_telecom_CRC32':        'telecom_CRC32/src/a.out',
            'cbench_telecom_gsm':          'telecom_gsm/src/a.out',

            'polybench_correlation':    'a.out',
            'polybench_covariance':     'a.out',
            'polybench_gemm':           'a.out',
            'polybench_gemver':         'a.out',
            'polybench_gesummv':        'a.out',
            'polybench_symm':           'a.out',
            'polybench_syr2k':          'a.out',
            'polybench_syrk':           'a.out',
            'polybench_trmm':           'a.out',
            'polybench_2mm':            'a.out',
            'polybench_3mm':            'a.out',
            'polybench_atax':           'a.out',
            'polybench_bicg':           'a.out',
            'polybench_doitgen':        'a.out',
            'polybench_mvt':            'a.out',
            'polybench_cholesky':       'a.out',
            'polybench_durbin':         'a.out',
            'polybench_gramschmidt':    'a.out',
            'polybench_lu':             'a.out',
            'polybench_ludcmp':         'a.out',
            'polybench_trisolv':        'a.out',
            'polybench_deriche':        'a.out',
            'polybench_floyd-warshall': 'a.out',
            'polybench_nussinov':       'a.out',
            'polybench_adi':            'a.out',
            'polybench_fdtd-2d':        'a.out',
            'polybench_heat-3d':        'a.out',
            'polybench_jacobi-1d':      'a.out',
            'polybench_jacobi-2d':      'a.out',
            'polybench_seidel-2d':      'a.out',
        }
        
        for k in self.project_name_to_srcpath:
            if k.startswith('cpu2017_'):
                self.project_name_to_srcpath[k] = self.cpu2017_base + self.project_name_to_srcpath[k]
            elif k.startswith('cbench_'):
                self.project_name_to_srcpath[k] = self.cbench_base + self.project_name_to_srcpath[k]
            elif k.startswith('polybench_'):
                self.project_name_to_srcpath[k] = self.polybench_base + self.project_name_to_srcpath[k]
            elif k.startswith('others_'):
                self.project_name_to_srcpath[k] = self.others_base + self.project_name_to_srcpath[k]
            else:
                self.project_name_to_srcpath[k] = self.projectsFolder + self.project_name_to_srcpath[k]

        for k in self.project_name_to_exepath:
            if k.startswith('cpu2017_'):
                self.project_name_to_exepath[k] = self.cpu2017_base + self.project_name_to_exepath[k]
            elif k.startswith('cbench_'):
                self.project_name_to_exepath[k] = self.cbench_base + self.project_name_to_exepath[k]
            elif k.startswith('polybench_'):
                self.project_name_to_exepath[k] = self.polybench_base + self.project_name_to_exepath[k]
            elif k.startswith('others_'):
                self.project_name_to_exepath[k] = self.others_base + self.project_name_to_exepath[k]
            else:
                self.project_name_to_exepath[k] = self.projectsFolder + self.project_name_to_exepath[k]

        self.project_name_to_runpath = self.project_name_to_srcpath.copy()
        for k in self.project_name_to_runpath:
            if k.startswith('cpu2017_'):
                self.project_name_to_runpath[k] = self.cpu2017_base
            elif k.startswith('polybench_'):
                self.project_name_to_runpath[k] = self.polybench_base

        self.gcc_tuning_flags_path = str(GCC_FLAGS_PATH)
        self.clang_tuning_flags_path = str(CLANG_FLAGS_PATH)

        self.llvm_tuning_flags_path = f''

        self.bash_path = '/bin/bash'

        self.to_tune_clang_path = '/data/ningran/llvm-project/build-10/bin/clang'
        if in_autodl:
            self.to_tune_clang_path = '/root/autodl-tmp/build-10/bin/clang'
        self.to_tune_clang_path = os.environ.get("CLANG_PATH", self.to_tune_clang_path)
        self.to_tune_gcc_path = os.environ.get("GCC_PATH", "gcc")

        self.llvm_size_path = os.environ.get("LLVM_SIZE", "llvm-size")
        self.gcc_spec_config_template = 'myconfig.cfg'
        self.clang_spec_config_template = 'clang_myconfig.cfg'


def _is_clang(compiler_path):
    return 'clang' in os.path.basename(compiler_path)


def _derive_cxx(compiler_path):
    base = os.path.basename(compiler_path)
    cxx_base = base.replace('clang', 'clang++', 1) if 'clang' in base else base.replace('gcc', 'g++', 1)
    dirpart = os.path.dirname(compiler_path)
    return os.path.join(dirpart, cxx_base) if dirpart else cxx_base


def _derive_llvm_tool(compiler_path, tool_name):
    dirpart = os.path.dirname(os.path.abspath(compiler_path)) if os.path.dirname(compiler_path) else ''
    return os.path.join(dirpart, tool_name) if dirpart else tool_name


def _split_clang_optflags(optflags):
    tokens = [t for t in optflags.split() if t != "-O2"]
    if len(tokens) == 1 and tokens[0] in ("-O3", "--O3", "-Oz", "--Oz"):
        return [], [tokens[0].lstrip("-")]
    if tokens == ["-O0"]:
        return [], []
    return [], [flag[2:] for flag in canonical_flags(tokens)]


def _compile_cbench_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
    clang_path = compiler_path
    llvm_link_path = _derive_llvm_tool(compiler_path, 'llvm-link')
    opt_path = _derive_llvm_tool(compiler_path, 'opt')
    compile_flags, opt_passes = _split_clang_optflags(optflags)
    project = Path(project_runpath).parent.name
    link_flags = []
    if project in ("office_ispell", "security_pgp_d", "security_pgp_e"):
        compile_flags.append("-D_POSIX_C_SOURCE=199506L")
    if project == "office_ispell":
        compile_flags.extend(["-m32", "-I/usr/include/x86_64-linux-gnu"])
        link_flags.append("-m32")
    if project in ("consumer_mad", "office_ghostscript"):
        link_flags.append("-lz")

    build_dir = '.clang-pass-build'
    bc_dir = os.path.join(project_runpath, build_dir)
    os.makedirs(bc_dir, exist_ok=True)

    c_sources = sorted([name for name in os.listdir(project_runpath) if name.endswith('.c')])
    if not c_sources:
        return False

    for filename in c_sources:
        src_path = os.path.join(project_runpath, filename)
        bc_path = os.path.join(bc_dir, f'{os.path.splitext(filename)[0]}.bc')
        cmd = [
            clang_path,
            '-w',
            *compile_flags,
            '-O0',
            '-Xclang', '-disable-O0-optnone',
            '-emit-llvm',
            '-c',
            src_path,
            '-o',
            bc_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False

    linked_bc = os.path.join(bc_dir, 'linked.bc')
    res = subprocess.run([llvm_link_path, *[os.path.join(bc_dir, f'{os.path.splitext(name)[0]}.bc') for name in c_sources], '-o', linked_bc], capture_output=True, text=True)
    if res.returncode != 0:
        return False

    optimized_bc = linked_bc
    if opt_passes:
        optimized_bc = os.path.join(bc_dir, 'optimized.bc')
        opt_args = [opt_path, *[f'-{pass_name}' for pass_name in opt_passes], linked_bc, '-o', optimized_bc]
        res = subprocess.run(opt_args, capture_output=True, text=True)
        if res.returncode != 0:
            return False

    aout_path = os.path.join(project_runpath, 'a.out')
    link_cmd = [clang_path, optimized_bc, '-Wl,--no-as-needed', '-lm', *link_flags, '-o', aout_path]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False

    return True


def _compile_polybench_with_clang_opt_pipeline(project_runpath, compiler_path, optflags, poly_path, prog_name):
    clang_path = compiler_path
    llvm_link_path = _derive_llvm_tool(compiler_path, 'llvm-link')
    opt_path = _derive_llvm_tool(compiler_path, 'opt')
    compile_flags, opt_passes = _split_clang_optflags(optflags)

    build_dir = '.clang-pass-build'
    bc_dir = os.path.join(project_runpath, build_dir)
    os.makedirs(bc_dir, exist_ok=True)

    sources = [
        ('polybench', os.path.join(project_runpath, 'utilities/polybench.c')),
        (prog_name, os.path.join(project_runpath, poly_path, f'{prog_name}.c')),
    ]

    bc_paths = []
    for name, src_path in sources:
        bc_path = os.path.join(bc_dir, f'{name}.bc')
        cmd = [
            clang_path,
            '-w',
            *compile_flags,
            '-O0',
            '-Xclang', '-disable-O0-optnone',
            '-emit-llvm',
            '-c',
            '-I', os.path.join(project_runpath, 'utilities'),
            '-I', os.path.join(project_runpath, poly_path),
            '-DPOLYBENCH_DUMP_ARRAYS',
            src_path,
            '-o',
            bc_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False
        bc_paths.append(bc_path)

    linked_bc = os.path.join(bc_dir, 'linked.bc')
    res = subprocess.run([llvm_link_path, *bc_paths, '-o', linked_bc], capture_output=True, text=True)
    if res.returncode != 0:
        return False

    optimized_bc = linked_bc
    if opt_passes:
        optimized_bc = os.path.join(bc_dir, 'optimized.bc')
        opt_args = [opt_path, *[f'-{pass_name}' for pass_name in opt_passes], linked_bc, '-o', optimized_bc]
        res = subprocess.run(opt_args, capture_output=True, text=True)
        if res.returncode != 0:
            return False

    aout_path = os.path.join(project_runpath, 'a.out')
    link_cmd = [clang_path, optimized_bc, '-lm', '-o', aout_path]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False

    return True


def _compile_llvm_sources_with_opt_pipeline(project_runpath, compiler_path, optflags, sources, output_name, include_dirs=None, defines=None, link_flags=None, use_cxx=False):
    compiler = _derive_cxx(compiler_path) if use_cxx else compiler_path
    llvm_link_path = _derive_llvm_tool(compiler_path, 'llvm-link')
    opt_path = _derive_llvm_tool(compiler_path, 'opt')
    compile_flags, opt_passes = _split_clang_optflags(optflags)
    include_dirs = include_dirs or []
    defines = defines or []
    link_flags = link_flags or []

    build_dir = '.clang-pass-build'
    bc_dir = os.path.join(project_runpath, build_dir)
    os.makedirs(bc_dir, exist_ok=True)

    bc_paths = []
    for idx, src in enumerate(sources):
        src_path = src if os.path.isabs(src) else os.path.join(project_runpath, src)
        stem = os.path.splitext(os.path.basename(src))[0]
        bc_path = os.path.join(bc_dir, f'{idx}_{stem}.bc')
        cmd = [
            compiler,
            '-w',
            *compile_flags,
            '-O0',
            '-Xclang', '-disable-O0-optnone',
            '-emit-llvm',
            '-c',
            *[flag for include_dir in include_dirs for flag in ('-I', include_dir)],
            *defines,
            src_path,
            '-o',
            bc_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False
        bc_paths.append(bc_path)

    linked_bc = os.path.join(bc_dir, 'linked.bc')
    res = subprocess.run([llvm_link_path, *bc_paths, '-o', linked_bc], capture_output=True, text=True)
    if res.returncode != 0:
        return False

    optimized_bc = linked_bc
    if opt_passes:
        optimized_bc = os.path.join(bc_dir, 'optimized.bc')
        opt_args = [opt_path, *[f'-{pass_name}' for pass_name in opt_passes], linked_bc, '-o', optimized_bc]
        res = subprocess.run(opt_args, capture_output=True, text=True)
        if res.returncode != 0:
            return False

    output_path = os.path.join(project_runpath, output_name)
    link_cmd = [compiler, optimized_bc, *link_flags, '-o', output_path]
    res = subprocess.run(link_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False

    return True


def _compile_coremark_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
    sources = [
        'core_list_join.c',
        'core_main.c',
        'core_matrix.c',
        'core_state.c',
        'core_util.c',
        'posix/core_portme.c',
    ]
    flags_str = optflags.replace('\\', '\\\\').replace('"', '\\"')
    defines = ['-DITERATIONS=0', '-DPERFORMANCE_RUN=1', f'-DFLAGS_STR="{flags_str}"']
    return _compile_llvm_sources_with_opt_pipeline(
        project_runpath,
        compiler_path,
        optflags,
        sources,
        'coremark.exe',
        include_dirs=[project_runpath, os.path.join(project_runpath, 'posix')],
        defines=defines,
        link_flags=['-lm'],
        use_cxx=False,
    )


def _compile_lulesh_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
    sources = [
        'lulesh.cc',
        'lulesh-comm.cc',
        'lulesh-viz.cc',
        'lulesh-util.cc',
        'lulesh-init.cc',
    ]
    return _compile_llvm_sources_with_opt_pipeline(
        project_runpath,
        compiler_path,
        optflags,
        sources,
        'lulesh2.0',
        include_dirs=[project_runpath],
        defines=['-DUSE_MPI=0'],
        link_flags=['-lm'],
        use_cxx=True,
    )


def _compile_minife_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
    subprocess.run(['./get_common_files'], cwd=project_runpath, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(['./generate_info_header', _derive_cxx(compiler_path), optflags, 'miniFE', 'MINIFE'], cwd=project_runpath, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sources = [
        'main.cpp',
        '../utils/BoxPartition.cpp',
        'YAML_Doc.cpp',
        'YAML_Element.cpp',
        '../utils/param_utils.cpp',
        '../utils/utils.cpp',
        '../utils/mytimer.cpp',
    ]
    defines = [
        '-DMINIFE_SCALAR=double',
        '-DMINIFE_LOCAL_ORDINAL=int',
        '-DMINIFE_GLOBAL_ORDINAL=int',
        '-DMINIFE_CSR_MATRIX',
        '-DMINIFE_REPORT_RUSAGE',
        '-DMINIFE_INFO=1',
        '-DMINIFE_KERNELS=0',
    ]
    return _compile_llvm_sources_with_opt_pipeline(
        project_runpath,
        compiler_path,
        optflags,
        sources,
        'miniFE.x',
        include_dirs=[
            project_runpath,
            os.path.join(project_runpath, '../utils'),
            os.path.join(project_runpath, '../fem'),
        ],
        defines=defines,
        link_flags=['-lm'],
        use_cxx=True,
    )


def compileProject(project_name, optflags, compiler_path):
    cwd = os.getcwd()
    try:
        return _compile_project(project_name, optflags, compiler_path)
    finally:
        os.chdir(cwd)


def _compile_project(project_name, optflags, compiler_path):
    pr = AbsolutePathRecorder()
    project_runpath = pr.project_name_to_runpath[project_name]
    project_srcpath = pr.project_name_to_srcpath[project_name]
    use_clang = _is_clang(compiler_path)
    if use_clang and project_name != "ffmpeg":
        _, passes = _split_clang_optflags(optflags)
        optflags = " ".join("--" + name for name in passes)
        if project_name.startswith("cpu2017_") and passes in (["O3"], ["Oz"]):
            optflags = "-" + passes[0]
    os.chdir(project_runpath)
    ret = 0

    if project_name == 'ffmpeg':
        os.system(f'make distclean')
        if use_clang:
            clang_bin_dir = os.path.dirname(os.path.abspath(compiler_path)) if os.path.dirname(compiler_path) else ''
            clangxx_path = os.path.join(clang_bin_dir, 'clang++') if clang_bin_dir else 'clang++'
            ret += os.system(
                f'CC={compiler_path} CXX={clangxx_path} '
                f'./configure --enable-gpl --enable-libx264 --enable-libmp3lame '
                f'--disable-debug --disable-doc --optflags="{optflags}" > /dev/null'
            )
        else:
            ret += os.system(f'./configure --enable-gpl --enable-libx264 --enable-libmp3lame --disable-debug --disable-doc --optflags="{optflags}" > /dev/null')
        ret += os.system(f"make -j$(nproc) > /dev/null 2>&1")

    elif project_name.find('cpu2017') != -1:
        specName = project_name[8:]
        os.system(f'rm -rf ./benchspec/CPU/{specName}/build/build_peak_mytest-m64.000*')
        os.system(f'rm -f ./benchspec/CPU/{specName}/build/list')

        if use_clang:
            src_cfg_template = pr.clang_spec_config_template
            cfg_path = f'./config/{project_name}_clang_myconfig.cfg'
        else:
            src_cfg_template = pr.gcc_spec_config_template
            cfg_path = f'./config/{project_name}_myconfig.cfg'

        srcCfgPath = f'./config/{src_cfg_template}'
        os.system(f'cp {srcCfgPath} {cfg_path}')

        lines = []
        with open(cfg_path, 'r') as f:
            beginDefaultPeak = False
            lines = f.readlines()
            for i in range(len(lines)):
                if use_clang and lines[i].strip().startswith('%define clang_path'):
                    if os.path.dirname(compiler_path):
                        clang_bin_dir = os.path.dirname(os.path.abspath(compiler_path))
                    else:
                        clang_bin_dir = ''
                    lines[i] = f'%define clang_path  {clang_bin_dir}\n'

                if lines[i].find('default=peak') != -1:
                    beginDefaultPeak = True
                if beginDefaultPeak:
                    if lines[i].strip()[0: 8] == 'OPTIMIZE':
                        lines[i] = f'   OPTIMIZE         = {optflags}\n'
                        beginDefaultPeak = False
                if lines[i].find('__HASH__') != -1:
                    lines = lines[0: (i + 1)]
                    break

        os.system(f'rm -f {cfg_path}')
        os.system(f'touch {cfg_path}')
        with open(cfg_path, 'w') as f:
            f.writelines(lines)

        cfg_name = os.path.basename(cfg_path)
        _spec_configs[project_name] = cfg_name
        build_cpus = int(os.environ.get("CFSAT_SPEC_BUILD_CPUS", os.cpu_count() or 1))
        res = subprocess.run(
            f'source shrc && runcpu --define build_ncpus={build_cpus} --config={cfg_name} --tune=peak --action=build {specName}',
            shell=True, executable=pr.bash_path, capture_output=True, text=True
        )
        if res.returncode or not any('Build errors' in l and 'None' in l for l in res.stdout.splitlines()):
            ret += 1
            print(f'build error ! project -> {project_name}, optflags -> {optflags}')
            print(res.stdout)

    elif project_name.startswith('cbench_'):
        if use_clang:
            os.system('make clean > /dev/null 2>&1')
            os.system('rm -rf .clang-pass-build a.out > /dev/null 2>&1')
            if not _compile_cbench_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
                ret += 1
        else:
            ret += os.system(
                f'make clean > /dev/null 2>&1 && '
                f'make CCC_OPTS="-w {optflags}" LD_OPTS="-o a.out -Wl,--no-as-needed -lm" '
                f'ZCC="{compiler_path}" LDCC="{compiler_path}" > /dev/null 2>&1'
            )

    elif project_name.startswith('polybench_'):
        prog_name = project_name[len('polybench_'):]
        poly_path = pr.polybench_name_to_path[prog_name]
        if use_clang:
            os.system('rm -rf .clang-pass-build a.out output.txt > /dev/null 2>&1')
            if not _compile_polybench_with_clang_opt_pipeline(project_runpath, compiler_path, optflags, poly_path, prog_name):
                ret += 1
        else:
            ret += os.system(
                f'rm -f a.out output.txt > /dev/null 2>&1 && '
                f'{compiler_path} {optflags} -I utilities -I ./{poly_path} '
                f'utilities/polybench.c ./{poly_path}/{prog_name}.c '
                f'-lm -DPOLYBENCH_DUMP_ARRAYS -o a.out > /dev/null 2>&1'
            )

    elif project_name.startswith('others_'):
        cxx = _derive_cxx(compiler_path)
        if project_name == 'others_coremark':
            if use_clang:
                os.system('make clean > /dev/null 2>&1')
                os.system('rm -rf .clang-pass-build coremark.exe > /dev/null 2>&1')
                if not _compile_coremark_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
                    ret += 1
            else:
                ret += os.system(
                    f'make clean CC="{compiler_path}" PORT_CFLAGS="{optflags}" ITERATIONS=0 > /dev/null 2>&1 && '
                    f'make compile CC="{compiler_path}" PORT_CFLAGS="{optflags}" ITERATIONS=0 > /dev/null 2>&1'
                )
        elif project_name == 'others_lulesh':
            if use_clang:
                os.system('make clean > /dev/null 2>&1')
                os.system('rm -rf .clang-pass-build lulesh2.0 > /dev/null 2>&1')
                if not _compile_lulesh_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
                    ret += 1
            else:
                ret += os.system(
                    f'make clean > /dev/null 2>&1 && '
                    f'make CXX_BASE="{cxx}" USE_MPI=0 USE_OPENMP=0 CXXFLAGS="-I. {optflags}" > /dev/null 2>&1'
                )
        elif project_name == 'others_minife':
            if use_clang:
                os.system('make clean > /dev/null 2>&1')
                os.system('rm -rf .clang-pass-build miniFE.x > /dev/null 2>&1')
                if not _compile_minife_with_clang_opt_pipeline(project_runpath, compiler_path, optflags):
                    ret += 1
            else:
                ret += os.system(
                    f'make clean > /dev/null 2>&1 && '
                    f'make CXX_BASE="{cxx}" CC_BASE="{compiler_path}" USE_MPI=0 CFLAGS="{optflags}" > /dev/null 2>&1'
                )

    if ret != 0:
        return False
    return os.path.isfile(pr.project_name_to_exepath[project_name])


def call_llvm_size(llvm_size_path, exe_file_path):
    res = subprocess.run([llvm_size_path, exe_file_path], capture_output=True, text=True)
    if res.returncode != 0:
        return False
    rows = res.stdout.splitlines()
    if len(rows) < 2 or not rows[1].split() or not rows[1].split()[0].isdigit():
        return False
    return int(rows[1].split()[0]) or False


def getCodeSize(project_name):
    pr = AbsolutePathRecorder()
    return call_llvm_size(pr.llvm_size_path, pr.project_name_to_exepath[project_name])


def getExeTime(project_name):
    cwd = os.getcwd()
    try:
        return _run_project(project_name)
    finally:
        os.chdir(cwd)


def _run_project(project_name):
    pr = AbsolutePathRecorder()
    project_runpath = pr.project_name_to_runpath[project_name]
    os.chdir(project_runpath)
    t1 = time.perf_counter()
    ret = 0
    if project_name == 'ffmpeg':
        ret += os.system(f'./RML_bench/RML_bench_ffmpeg.sh')
    elif project_name.find('cpu2017') != -1:
        specName = project_name[8:]
        run_cfg = _spec_configs[project_name]
        res = subprocess.run(
            f'source shrc && runcpu --config={run_cfg} --threads=1 --tune=peak --size=train --action=run {specName}',
            shell=True, executable=pr.bash_path, capture_output=True, text=True
        )
        if res.returncode or 'Error' in str(res.stdout) or 'error' in str(res.stdout):
            ret += 1
    elif project_name.startswith('cbench_'):
        return _measure_perf_stat('./__run 1')
    elif project_name.startswith('polybench_'):
        return _measure_perf_stat('bash -c "./a.out 2>output.txt"')
    elif project_name == 'others_coremark':
        return _measure_perf_stat('./coremark.exe 0x0 0x0 0x66 50000 7 1 2000')
    elif project_name == 'others_lulesh':
        return _measure_perf_stat('./lulesh2.0 -s 30')
    elif project_name == 'others_minife':
        return _measure_perf_stat('./miniFE.x nx=50 ny=50 nz=50')
    else:
        raise ValueError(f"Unsupported benchmark: {project_name}")
    if ret != 0:
        return -1
    return time.perf_counter() - t1


def get_perf(project_name, tune_type, repeat_time=1):
    if tune_type == 'size':
        return getCodeSize(project_name)
    elif tune_type == 'time':
        times = []
        for _ in range(repeat_time):
            t = getExeTime(project_name)
            if not t or t <= 0:
                return False
            times.append(t)
        if not times:
            return False
        times.sort()
        mid = len(times) // 2
        return times[mid] if len(times) % 2 else (times[mid - 1] + times[mid]) / 2


_BINSIZE_BASELINE = '--Oz'


def _normalize_flags_for_opt(flags):
    norm = []
    for f in flags:
        if f.startswith('-O') and not f.startswith('--'):
            norm.append('-' + f)
        else:
            norm.append(f)
    return norm


def _filename_to_project(filename):
    base = os.path.basename(filename)
    if base.endswith('.ll'):
        base = base[:-3]
    if '__' not in base:
        return None
    src, prog = base.split('__', 1)
    if src == 'cpu2017':
        prog = re.sub(r'\.part\d+$', '', prog)
    project = f'{src}_{prog}'
    pr = AbsolutePathRecorder()
    if project in pr.project_name_to_runpath and project in pr.project_name_to_exepath:
        return project
    return None


def evaluate_binsize_over_oz(filename, flags):
    project = _filename_to_project(filename)
    if project is None:
        print(f"[binsize] cannot map filename to project: {filename}")
        return None

    clang = AbsolutePathRecorder().to_tune_clang_path

    if compileProject(project, _BINSIZE_BASELINE, clang) is False:
        print(f"[binsize] baseline(-Oz) compile failed: {project}")
        return None
    oz_size = getCodeSize(project)
    if oz_size is False or not oz_size:
        print(f"[binsize] baseline(-Oz) llvm-size failed: {project}")
        return None

    cand_flags = ' '.join(_normalize_flags_for_opt(flags))
    if compileProject(project, cand_flags, clang) is False:
        print(f"[binsize] candidate compile failed: {project} flags={cand_flags}")
        return None
    cand_size = getCodeSize(project)
    if cand_size is False or not cand_size:
        print(f"[binsize] candidate llvm-size failed: {project}")
        return None

    if oz_size == 0:
        return None
    improvement = (oz_size - cand_size) / oz_size
    ratio = oz_size / cand_size
    print(f"[binsize] {project}: oz_text={oz_size} cand_text={cand_size} "
          f"ratio={ratio:.6f} improvement={improvement*100:+.3f}%")
    return {
        "project": project,
        "baseline_flags": ["-Oz"],
        "candidate_flags": list(flags),
        "baseline_text_size": int(oz_size),
        "candidate_text_size": int(cand_size),
        "size_ratio_oz_over_candidate": ratio,
        "improvement_fraction": improvement,
        "improvement_pct": improvement * 100.0,
    }


def compute_binsize_improvement_over_oz(filename, flags):
    result = evaluate_binsize_over_oz(filename, flags)
    return None if result is None else result["improvement_fraction"]
