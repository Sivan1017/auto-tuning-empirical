import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import my_api


def read_flags_from_file(file_path):

    with open(file_path) as f:
        flags = [line.strip() for line in f if line.strip()]
    return flags


def seq_to_opt_str(seq, all_flags, compiler_path=''): 
    use_clang = my_api._is_clang(compiler_path)
    opt = ''
    for i in range(len(seq)):
        if seq[i]:
            opt = opt + all_flags[i] + ' '
        else:
            if use_clang:
                pass
            else:
                negated_flag_name = all_flags[i].replace("-f", "-fno-", 1)
                opt = opt + negated_flag_name + ' '
    return my_api.format_flags(opt, compiler_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RIO")
    parser.add_argument("--project_name", type=str, required=True)
    parser.add_argument("--tune_type", type=str, required=True)
    parser.add_argument("--to_tune_compiler_path", type=str, required=True)
    parser.add_argument("--time_budget", type=float, default=5000)
    parser.add_argument("--flags_path", type=str, required=True)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--constrained_time_size", action="store_true")
    args = parser.parse_args()

    log_path = f"./logs/{args.log_file}"
    all_flags = read_flags_from_file(args.flags_path)
    evaluator = my_api.ProjectEvaluator(args, "RIO", log_path)
    while not evaluator.run.expired():
        rand_seq = [random.randint(0, 1) for i in range(len(all_flags))]
        opt_str = seq_to_opt_str(rand_seq, all_flags, args.to_tune_compiler_path)
        evaluator.evaluate(opt_str)
    evaluator.finish()
