import csv
import os
import sys
import ast
import fnmatch
import pandas as pd
csv.field_size_limit(sys.maxsize)

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))
sys.path.append(project_root)

from LLVMEnv.common import get_instrcount, get_time_perf

llvm_tools_path = "/data/ningran/llvm-project/build-10/bin/"
if llvm_tools_path is None:
    raise EnvironmentError("LLVM_TOOLS_PATH environment variable is not set.")

Train_dir = os.path.join(project_root, 'dataset', 'train_selected')
Enumerated_pairs_pth = os.path.join(project_root, 'output', 'Phase2_Enumerated_pairs.csv')
Filtered_SynerPairLists_pth = os.path.join(project_root, 'output', 'Phase1_Filtered_SynerPairLists.csv')
output = os.path.join(project_root, 'output', 'Phase2_Synerpair_Vec.csv')

def find_program_file(program_name, train_dir=Train_dir):
    for root, dirs, files in os.walk(train_dir):
        for filename in fnmatch.filter(files, program_name):
            return os.path.join(root, filename)
    return None

synerpair_to_index = {}
with open(Enumerated_pairs_pth, mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file)
    for row in reader:
        synerpair_to_index[row['synerpair']] = int(row['index'])

df = pd.read_csv(Enumerated_pairs_pth)
row_count = len(df)

with open(Filtered_SynerPairLists_pth, mode='r', encoding='utf-8') as infile, open(output, mode='w', encoding='utf-8', newline='') as outfile:
    reader = csv.DictReader(infile)
    writer = csv.writer(outfile)
    
    writer.writerow(['Filename', 'pairVec'])

    for row in reader:
        program_name = row['Filename']
        synerpair_str = row['Synerpairlist']
        synerpair_list = ast.literal_eval(synerpair_str)

        program_file_path = find_program_file(program_name)
        if program_file_path:
            print(f"Found {program_name} at {program_file_path}")
            with open(program_file_path, 'r') as program_file:
                ll_code = program_file.read()
        else:
            print(f"{program_name} not found!")
            continue

        original_runtime = get_time_perf(ll_code, [], llvm_tools_path=llvm_tools_path, filename=program_name)
        vector = [0] * row_count
        
        try:
            for pair in synerpair_list:
                if str(pair) in synerpair_to_index:
                    compile_runtime = get_time_perf(ll_code, list(pair), llvm_tools_path=llvm_tools_path, filename=program_name)
                    overori = (original_runtime - compile_runtime) / original_runtime
                    if overori <= 0:
                        overori = 0
                    
                    vector[synerpair_to_index[str(pair)]] = overori
        except ValueError:
            continue


        writer.writerow([program_name, vector])

print("Phase2_Synerpair_Vec.csv has been successfully generated.")
