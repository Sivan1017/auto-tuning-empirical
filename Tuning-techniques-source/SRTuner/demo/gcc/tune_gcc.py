import os, subprocess, re, argparse, sys

from tuner import FlagInfo, Evaluator, FLOAT_MAX
from tuner import RandomTuner, SRTuner
from tuner.common import convert_to_str

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import my_api


class GCCFlagInfo(FlagInfo):
    def __init__(self, name, configs):
        super().__init__(name, configs)


def read_gcc_opts(path):
    search_space = {}
    with open(path, "r") as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            search_space[line] = GCCFlagInfo(name=line, configs=[False, True])
    return search_space

class cBenchEvaluator(Evaluator):
    def __init__(self, path, num_repeats, search_space, artifact="a.out"):
        super().__init__(path, num_repeats)
        self.artifact = artifact
        self.search_space = search_space

    def build(self, str_opt_setting):
        commands = f"""cd {self.path};
        make clean > /dev/null 2>/dev/null;
        make -j4 CCC_OPTS_ADD="{str_opt_setting}" LD_OPTS=" -o {self.artifact} -fopenmp" > /dev/null 2>/dev/null;
        """
        subprocess.Popen(commands, stdout=subprocess.PIPE, shell=True).wait()

        if not os.path.exists(self.path + "/" + self.artifact):
            return -1
        return 0

    def run(self, num_repeats, input_id=1):
        run_commands = f"""cd {self.path};
        ./_ccc_check_output.clean ;
        ./__run {input_id} 2>&1;
        """
        verify_commands = f"""cd {self.path};
        rm -f tmp-ccc-diff;
        ./_ccc_check_output.diff {input_id};
        """
        tot = 0

        for _ in range(num_repeats):
            p = subprocess.Popen(run_commands, stdout=subprocess.PIPE, shell=True)
            p.wait()
            stdouts = p.stdout.read().decode('ascii').split("\n")

            subprocess.Popen(verify_commands, stdout=subprocess.PIPE, shell=True).wait()
            diff_file = self.path+ "/tmp-ccc-diff"
            if os.path.isfile(diff_file) and os.path.getsize(diff_file) == 0:
                for out in stdouts:
                    if out.startswith("real"):
                        out = out.replace("real\t", "")
                        nums = re.findall(r"\d*\.?\d+", out)
                        assert len(nums) == 2, "Expect %dm %ds format"
                        secs = float(nums[0])*60+float(nums[1])
                        tot += secs
            else:
                return FLOAT_MAX

        return tot/num_repeats

    def evaluate(self, opt_setting, num_repeats=-1):
        flags = convert_to_str(opt_setting, self.search_space)
        error = self.build(flags)
        if error == -1:
            return FLOAT_MAX

        if num_repeats == -1:
            num_repeats = self.num_repeats

        perf = self.run(num_repeats, input_id=2)
        self.clean()

        return perf


    def clean(self):
        commands = f"""cd {self.path};
        make clean > /dev/null 2>/dev/null;
        ./_ccc_check_output.clean ;
        """
        subprocess.Popen(commands, stdout=subprocess.PIPE, shell=True).wait()


class ProjectEvaluator(my_api.ProjectEvaluator):
    def __init__(self, args, search_space, log_path):
        super().__init__(args, "SRTuner", log_path)
        self.search_space = search_space

    def evaluate(self, opt_setting, num_repeats=1):
        if "stdOptLv" in opt_setting:
            return self.base_perf
        opt_str = convert_to_str(opt_setting, self.search_space, self.to_tune_compiler_path)
        return super().evaluate(opt_str, num_repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SRTuner")
    parser.add_argument("--project_name", type=str, required=True)
    parser.add_argument("--tune_type", type=str, required=True)
    parser.add_argument("--to_tune_compiler_path", type=str, required=True)
    parser.add_argument("--time_budget", type=float, default=5000)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--flags_path", type=str, required=True)
    parser.add_argument("--constrained_time_size", action="store_true")
    args = parser.parse_args()

    search_space = read_gcc_opts(args.flags_path)
    log_path = f"./logs/{args.log_file}"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    evaluator = ProjectEvaluator(args, search_space, log_path)

    default_setting = {"stdOptLv":3}
    if args.tune_type == 'size':
        default_setting = {"stdOptLv":'z'}
    tuner = SRTuner(search_space, evaluator, default_setting)
    
    tuner.tune(0, log_file=log_path, time_budget=args.time_budget)
    evaluator.finish()
