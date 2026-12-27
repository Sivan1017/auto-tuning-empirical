import time, sys, os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
import my_api

FLOAT_MAX = float('inf')

class FlagInfo:
    def __init__(self, name, configs):
        self.name = name
        self.configs = configs

class Evaluator:
    def __init__(self, path, num_repeats):
        self.path = path
        self.num_repeats = num_repeats
    
    def build(self):
        assert 0, "Undefined"

    def run(self):
        assert 0, "Undefined"

    def evaluate(self):
        assert 0, "Undefined"

    def clean(self):
        assert 0, "Undefined"


def convert_to_str(opt_setting, search_space, compiler_path=''):
    use_clang = my_api._is_clang(compiler_path)
    str_opt_setting = ""
    if "stdOptLv" in opt_setting:
        str_opt_setting = " -O" + str(opt_setting["stdOptLv"])
        return str_opt_setting
    for flag_name, config in opt_setting.items():
        assert flag_name in search_space
        assert(isinstance(config, bool))
        if config:
            str_opt_setting += f" {flag_name}"
        else:
            if use_clang:
                pass
            else:
                negated_flag_name = flag_name.replace("-f", "-fno-", 1)
                str_opt_setting += f" {negated_flag_name}"
    return my_api.format_flags(str_opt_setting, compiler_path)


class Tuner:
    def __init__(self, search_space, evaluator, name = "Base Tuner", default_setting = None):
        self.search_space = search_space
        self.evaluator = evaluator
        self.name = name
        self.default_setting = default_setting
        if getattr(evaluator, 'constrained_time_size', False):
            self.default_perf = FLOAT_MAX
        else:
            self.default_perf = evaluator.evaluate(default_setting, num_repeats=5)
        self.visited = set()

        print(f"default_perf : {self.default_perf:.3f}")

    
    def generate_candidates(self, batch_size=1):
        assert 0, "Undefined"
    
    def evaluate_candidates(self, candidates):
        assert 0, "Undefined"

    def reflect_feedback(perfs):
        assert 0, "Undefined"

    def tune(self, budget, time_budget, log_file, batch_size=1):
        best_opt_setting, best_perf = None, FLOAT_MAX
        i = 0
        started = getattr(getattr(self.evaluator, "run", None), "started", time.monotonic())
        while time.monotonic() - started < time_budget:
            candidates = self.generate_candidates(batch_size=batch_size)
            perfs = self.evaluate_candidates(candidates)
            if False in perfs:
                if hasattr(self, 'discard_feedback'):
                    self.discard_feedback()
                continue
            i += len(candidates)
            for opt_setting, perf in zip(candidates, perfs):
                if perf < best_perf:
                    best_perf = perf
                    best_opt_setting = opt_setting

            print(f"[{i}] current trial: {perf:.3f}s, best performance so far: {best_perf:.3f}s")
            self.reflect_feedback(perfs)
        return best_opt_setting, best_perf
