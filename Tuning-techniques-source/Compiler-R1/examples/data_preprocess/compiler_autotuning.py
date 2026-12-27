#!/usr/bin/env python


import os
import pandas as pd
import datasets
import argparse
import json
import random
import ast
from tqdm import tqdm
import numpy as np
from verl.utils.hdfs_io import copy, makedirs
from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_autophase import get_autophase_obs


def read_llvm_ir_file(file_path):
    try:
        with open(file_path, 'r') as file:
            return file.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def get_autophase_features(ll_code):
    try:
        features = get_autophase_obs(ll_code)
        return features
    except Exception as e:
        print(f"Error getting autophase features: {e}")
        return None

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', default='compiler_autotuning_data.csv',
                        help='训练集 CSV 文件路径，列必须包含 Filename / PassSequence / OverOz')
    parser.add_argument('--val_files', nargs='+', default=['cbench-val.csv'],
                        help='验证集 CSV 文件路径列表（可以传多个，每个生成一个独立 parquet）')
    parser.add_argument('--llvm_ir_dir', default=None,
                        help='LLVM IR 文件（.ll）所在目录；None 表示不读取 IR，跳过 autophase 计算')
    parser.add_argument('--local_dir', default='~/data/compiler_autotuning',
                        help='输出 parquet 文件的本地目录')
    parser.add_argument('--hdfs_dir', default=None,
                        help='（可选）把输出文件同时上传到 HDFS 的路径')
    parser.add_argument('--test_ratio', type=float, default=0.0000001,
                        help='从主数据集里切出多少比例作为 test（默认极小，几乎不切）')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最多处理多少条主数据（调试时可以设小一点，如 10）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，用于 train/test 分割和样本随机采样')
    parser.add_argument('--metric_type', type=str, default='size',
                        choices=['size', 'time'],
                        help='"size": 优化指令数（基线 -Oz）; "time": 优化执行时间（基线 -O3）')

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    print(f"Loading compiler autotuning data from {args.data_file}...")

    if os.path.isabs(args.data_file):
        csv_path = args.data_file
    else:
        if os.path.exists(args.data_file):
            csv_path = args.data_file
        elif os.path.exists(os.path.join(os.path.dirname(__file__), args.data_file)):
            csv_path = os.path.join(os.path.dirname(__file__), args.data_file)
        else:
            raise FileNotFoundError(f"Could not find {args.data_file}")

    main_df = pd.read_csv(csv_path)

    if args.max_samples is not None and args.max_samples < len(main_df):
        main_df = main_df.sample(n=args.max_samples, random_state=args.seed)
        print(f"Limited main dataset to {len(main_df)} samples")

    def process_dataframe(df, llvm_ir_dir=None):
        data_records = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing data"):
            filename      = row['Filename']
            overoz        = row['OverOz']
            pass_sequence = row['PassSequence']

            ll_code = None
            if llvm_ir_dir is not None:
                ll_file_path = os.path.join(llvm_ir_dir, filename)
                ll_code = read_llvm_ir_file(ll_file_path)

            if ll_code:
                initial_features = get_autophase_features(ll_code)

                if initial_features:
                    record = {
                        'filename'          : filename,
                        'll_code'           : ll_code,
                        'autophase_features': json.dumps(initial_features),
                        'overoz'            : overoz,
                        'pass_sequence'     : pass_sequence
                    }
                    data_records.append(record)
                else:
                    print(f"Warning: Failed to get autophase features for {filename}, skipping")
            else:
                print(f"Warning: Failed to read {filename}, skipping")

        return data_records

    main_records = process_dataframe(main_df, args.llvm_ir_dir)
    main_dataset = datasets.Dataset.from_pandas(pd.DataFrame(main_records))

    if args.test_ratio == 0:
        train_dataset = main_dataset
        test_dataset  = main_dataset.select([])
    else:
        splits = main_dataset.train_test_split(test_size=args.test_ratio, seed=args.seed)
        train_dataset = splits['train']
        test_dataset  = splits['test']

    validation_datasets = {}

    for val_file in args.val_files:
        val_base_name = os.path.splitext(os.path.basename(val_file))[0]
        print(f"Loading validation data from {val_file}...")

        if os.path.isabs(val_file):
            val_csv_path = val_file
        else:
            if os.path.exists(val_file):
                val_csv_path = val_file
            elif os.path.exists(os.path.join(os.path.dirname(__file__), val_file)):
                val_csv_path = os.path.join(os.path.dirname(__file__), val_file)
            else:
                print(f"Warning: Could not find validation file {val_file}, skipping")
                continue

        try:
            val_df = pd.read_csv(val_csv_path)
            print(f"Loaded {len(val_df)} validation samples from {val_file}")

            val_records = process_dataframe(val_df, args.llvm_ir_dir)
            val_dataset = datasets.Dataset.from_pandas(pd.DataFrame(val_records))
            validation_datasets[val_base_name] = val_dataset
        except Exception as e:
            print(f"Error processing validation file {val_file}: {e}")
            continue

    print(f"Dataset split: {len(train_dataset)} train, {len(test_dataset)} test")
    for val_name, val_dataset in validation_datasets.items():
        print(f"Validation dataset '{val_name}': {len(val_dataset)} samples")

    metric_type = args.metric_type
    if metric_type == "size":
        instruction_following = (
            "Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, "
            "aiming to reduce the total instruction count compared to the -Oz baseline."
        )
        baseline_desc    = "the default -Oz optimization"
        improvement_field = "improvement_over_baseline"
        fallback_sequence = "['-Oz']"
    else:
        instruction_following = (
            "Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, "
            "aiming to reduce the execution time compared to the -O3 baseline."
        )
        baseline_desc    = "the default -O3 optimization"
        improvement_field = "improvement_over_baseline"
        fallback_sequence = "['-O3']"

    def make_map_fn(split, val_source=None):
        def process_fn(example, idx):
            filename           = example.get('filename', '')
            ll_code            = example.get('ll_code', '')
            autophase_features = example.get('autophase_features', '{}')
            pass_sequence      = example.get('pass_sequence', [])
            overoz             = example.get('overoz', [])

            try:
                features_dict = json.loads(autophase_features)
            except:
                features_dict = {}

            formatted_features = json.dumps(features_dict, indent=2)
            if metric_type == "size":
                initial_inst_count = features_dict.get('TotalInsts', 'N/A')
                features_text = (
                    f"The LLVM IR code is represented by autophase features, "
                    f"the initial autophase features are:\n```json\n{formatted_features}\n```\n\n"
                    f"Initial instruction count: {initial_inst_count}\n"
                )
            else:
                features_text = (
                    f"The LLVM IR code is represented by autophase features:\n"
                    f"```json\n{formatted_features}\n```\n"
                )

            prompt  = instruction_following + " \n"
            prompt += features_text
            prompt += f"\nNote: When calling the 'instrcount' and 'find_best_pass_sequence' tools, use the exact filename: {filename}"
            prompt += f'''\n
Your task is to:

Evaluate the provided Initial Candidate Pass Sequence using the instrcount tool to determine its improvement compared to {baseline_desc}.
If the initial sequence provides a positive improvement ({improvement_field} > 0), recommend it as the final answer.
If the initial sequence does not provide a positive improvement ({improvement_field} <= 0), use the find_best_pass_sequence tool to search for a better sequence.
If the search finds a sequence with positive improvement (improvement_percentage > 0), recommend that sequence.
If the search tool fails to find a sequence with positive improvement, recommend the default {fallback_sequence} sequence as the safest option.
Present your reasoning step-by-step using <think> tags and tool interactions using <tool_call> and <tool_response> structure, concluding with the final recommended sequence in an <answer> tag.
'''

            extra_info = {
                'split'       : split,
                'index'       : str(idx),
                'pass_sequence': pass_sequence,
                'overoz'      : overoz
            }
            if val_source:
                extra_info['validation_source'] = val_source

            data = {
                "data_source": val_source,
                "prompt": [{
                    "role"   : "user",
                    "content": prompt,
                }],
                "ability"     : "compiler_autotuning",
                "reward_model": {
                    "style"       : "rule",
                    "ground_truth": filename
                },
                "extra_info": extra_info
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset  = test_dataset.map(function=make_map_fn('test'),  with_indices=True)

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    for val_name, val_dataset in validation_datasets.items():
        processed_val_dataset = val_dataset.map(
            function=make_map_fn('validation', val_source=val_name),
            with_indices=True
        )
        validation_filename = f'validation_{val_name}.parquet'
        processed_val_dataset.to_parquet(os.path.join(local_dir, validation_filename))
        print(f"Saved validation dataset '{val_name}' to {os.path.join(local_dir, validation_filename)}")

    print(f"Saved processed datasets to {local_dir}")

    if args.hdfs_dir is not None:
        print(f"Copying datasets to HDFS: {args.hdfs_dir}")
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
        print("Copy completed")
