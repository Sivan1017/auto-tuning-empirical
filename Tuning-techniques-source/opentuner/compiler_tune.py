#!/usr/bin/env python

import opentuner
from opentuner import ConfigurationManipulator
from opentuner import EnumParameter
from opentuner import IntegerParameter
from opentuner import MeasurementInterface
from opentuner import Result
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import my_api

GCC_FLAGS = []
to_tune_compiler_path = ''
evaluator = None

def read_flags(flags_path: str, use_clang: bool = False) -> list:
    with open(flags_path, 'r') as f:
        lines = [x.strip() for x in f.readlines() if x.strip() != '']
    if use_clang:
        return lines
    else:
        return [x[2:] for x in lines]


class GccFlagsTuner(MeasurementInterface):
    def extra_convergence_criteria(self, result):
        return evaluator.run.expired()

    def manipulator(self):
        manipulator = ConfigurationManipulator()
        for flag in GCC_FLAGS:
            manipulator.add_parameter(
                EnumParameter(flag,
                              ['on', 'off']))
        return manipulator


    def compile_and_run(self, desired_result, input, limit):
        cfg = desired_result.configuration.data
        opt_str = ''
        use_clang = my_api._is_clang(to_tune_compiler_path)
        for flag in GCC_FLAGS:
            if cfg[flag] == 'on':
                if use_clang:
                    opt_str += f' {flag}'
                else:
                    opt_str += f' -f{flag}'
            elif cfg[flag] == 'off':
                if not use_clang:
                    opt_str += f' -fno-{flag}'
        perf = evaluator.evaluate(opt_str)
        if perf is False:
            return Result(time=float("inf"), state="ERROR")
        return Result(time=perf)

    def save_final_config(self, configuration):
        if evaluator.run.best is not None:
            print("FINAL_BEST_SEQ", " ".join(evaluator.run.best["flags"]))

if __name__ == '__main__':
    argparser = opentuner.default_argparser()
    
    argparser.add_argument("--project_name", type=str, required=True)
    argparser.add_argument("--flags_path", type=str, required=True)
    argparser.add_argument("--tune_type", type=str, required=True)
    argparser.add_argument("--to_tune_compiler_path", type=str, required=True)
    argparser.add_argument("--constrained_time_size", action="store_true")
    argparser.add_argument("--time_budget", type=float)
    argparser.add_argument("--constraint_log_path", type=str)
    
    args = argparser.parse_args()
    if args.parallel_compile:
        argparser.error("Project evaluations share one executable; parallel compilation is unsupported")
    if args.time_budget is not None and args.stop_after is not None and args.time_budget != args.stop_after:
        argparser.error("--time_budget and --stop-after must match")
    args.time_budget = args.stop_after if args.time_budget is None else args.time_budget
    args.stop_after = args.time_budget = 5000 if args.time_budget is None else args.time_budget
    if args.time_budget <= 0:
        argparser.error("A positive wall-clock budget is required")
    if os.environ.get("TUNING_RESULTS") and not args.database:
        args.database = os.path.join(os.path.dirname(os.environ["TUNING_RESULTS"]), "opentuner.db")
    to_tune_compiler_path = args.to_tune_compiler_path
    use_clang = my_api._is_clang(to_tune_compiler_path)
    GCC_FLAGS = read_flags(args.flags_path, use_clang=use_clang)
    evaluator = my_api.ProjectEvaluator(args, "OpenTuner", args.constraint_log_path)
    GccFlagsTuner.main(args)
    evaluator.finish()
