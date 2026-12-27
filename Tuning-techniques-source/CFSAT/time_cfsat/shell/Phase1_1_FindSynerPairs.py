import sys
import os
import pandas as pd

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))
sys.path.append(project_root)

from LLVMEnv.utility.PassSyner import PassSyner

llvm_tools_path = "/data/ningran/llvm-project/build-10/bin/"
if llvm_tools_path is None:
    raise EnvironmentError("LLVM_TOOLS_PATH environment variable is not set.")

train_dataset_dir = os.path.join(project_root, 'dataset', 'train_selected')


output_path = os.path.join(project_root, 'output', 'Phase1_SynerPairLists.csv')

syner = PassSyner(train_dataset_dir, llvm_tools_path)
syner.FindSynerPasses(output_path)
