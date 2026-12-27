import argparse
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import my_api
from study_protocol import CLANG_FLAGS, GCC_FLAGS
from Engine.grouptuner import GroupTuner
from Space.search_space import Group_Space

parser = argparse.ArgumentParser()
parser.add_argument("--round", type=str, default=500)
parser.add_argument("--project_name", type=str, required=True)
parser.add_argument("--tune_type", type=str, required=True)
parser.add_argument("--to_tune_compiler_path", type=str, required=True)
parser.add_argument("--time_budget", type=float, default=5000)
parser.add_argument("--log_file", type=str, required=True)
parser.add_argument("--constrained_time_size", action="store_true")


if __name__ == '__main__':
    args = parser.parse_args()
    log_path = f'./logs/{args.log_file}'
    clang = my_api._is_clang(args.to_tune_compiler_path)
    if clang:
        space = Group_Space('clang_opts_group.txt', 'option_O3_state_clang.json')
    else:
        space = Group_Space('real_opts_group.txt')
    expected = CLANG_FLAGS if clang else GCC_FLAGS
    if len(space.opts) != len(expected) or set(space.opts) != set(expected):
        raise ValueError("Each tuning flag must belong to exactly one group")
    evaluator = my_api.ProjectEvaluator(args, "GroupTuner", log_path)
    tuner = GroupTuner(search_space=space, evaluator=evaluator, name='GroupTuner', log_file=log_path)
    tuner.tune(int(args.round), args.time_budget)
    evaluator.finish()
