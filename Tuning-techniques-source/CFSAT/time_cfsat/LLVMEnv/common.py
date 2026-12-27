import os,tempfile
import io
import subprocess
from .obsUtility.InstCount import get_inst_count_obs

def get_codesize(ll_code, *opt_flags, llvm_tools_path=None):
    if llvm_tools_path is None:
        raise ValueError("llvm_tools_path must be provided")

    try:
        with tempfile.NamedTemporaryFile(suffix=".ll", delete=False) as ll_file, \
             tempfile.NamedTemporaryFile(suffix=".ll", delete=False) as opt_file, \
             tempfile.NamedTemporaryFile(suffix=".o", delete=False) as obj_file:
            
            ll_file.write(ll_code.encode())
            ll_file.flush()
            
            opt_path = os.path.join(llvm_tools_path, "opt")
            flat_opt_options = [str(item) for sublist in opt_flags for item in (sublist if isinstance(sublist, list) else [sublist])]
            cmd_opt = [opt_path] + flat_opt_options + ["-S", ll_file.name, "-o", opt_file.name]

            subprocess.run(cmd_opt, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            
            with open(opt_file.name, "r") as f:
                optimized_ll_code = f.read()

            with open(opt_file.name, "w") as f:
                f.write(optimized_ll_code)
                f.flush()
            
            clang_path = os.path.join(llvm_tools_path, "clang++")
            obj_file_path = obj_file.name
            cmd_clang = [clang_path, "-o", obj_file_path, "-c", "-Wno-override-module", opt_file.name]

            subprocess.run(cmd_clang, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

            llvm_size_path = os.path.join(llvm_tools_path, "llvm-size")
            cmd_size = [llvm_size_path, obj_file_path]

            result = subprocess.run(cmd_size, stdout=subprocess.PIPE, check=True)
            output = result.stdout.decode()

        os.remove(ll_file.name)
        os.remove(opt_file.name)
        os.remove(obj_file_path)

        for line in output.splitlines():
            if line.strip().endswith(os.path.basename(obj_file_path)):
                text_size = int(line.split()[0])
                return text_size

        raise RuntimeError("Failed to extract text size from llvm-size output")
    
    except subprocess.CalledProcessError:
        return float('inf')
    except Exception:
        try:
            if os.path.exists(ll_file.name):
                os.remove(ll_file.name)
            if os.path.exists(opt_file.name):
                os.remove(opt_file.name)
            if os.path.exists(obj_file_path):
                os.remove(obj_file_path)
        except:
            pass
        return float('inf')

def GenerateOptimizedLLCode(input_code, optimization_options, llvm_tools_path=None):
    try:
        opt_path = os.path.join(llvm_tools_path, "opt") if llvm_tools_path else "opt"
        
        flat_opt_options = [str(item) for sublist in optimization_options for item in (sublist if isinstance(sublist, list) else [sublist])]

        input_code_io = io.StringIO()
        input_code_io.write(input_code)
        input_code_io.seek(0)

        cmd_opt = [opt_path] + flat_opt_options + ["-S"]

        result = subprocess.run(cmd_opt, input=input_code_io.getvalue(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        return result.stdout
    except subprocess.CalledProcessError as e:
        return input_code
    
def get_instrcount(ll_code, *opt_flags, llvm_tools_path=None):

    if llvm_tools_path is None:
        raise ValueError("llvm_tools_path must be provided")
    
    after_ll_code = GenerateOptimizedLLCode(ll_code, opt_flags, llvm_tools_path)

    return get_inst_count_obs(after_ll_code, "llvm-10.0.0")


def get_time_perf(ll_code, *opt_flags, llvm_tools_path=None, filename, timeout=5):
    import time
    os.makedirs(filename, exist_ok=True)
    temp_path_1 = f'./{filename}/cfsat_temp_1.ll'
    temp_path_2 = f'./{filename}/cfsat_temp_2.ll'
    temp_out_file = f'./{filename}/a.out'
    try:
        with open(temp_path_1, 'w') as f:
            f.write(ll_code)

        flat_opt_options = [str(item) for sublist in opt_flags for item in (sublist if isinstance(sublist, list) else [sublist])]
        cmd_opt = [f"{llvm_tools_path}opt"] + flat_opt_options + ['-S', temp_path_1, '-o', temp_path_2]
        cmd_clang = [f'{llvm_tools_path}clang', temp_path_2, '-lstdc++', '-o', temp_out_file]

        try:
            subprocess.run(cmd_opt, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(cmd_clang, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t1 = time.time()
            subprocess.run([temp_out_file], timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t2 = time.time()
            return t2 - t1
        except subprocess.TimeoutExpired:
            return float('inf')
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            return float('inf')
    finally:
        subprocess.run(['rm', '-fr', filename], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
