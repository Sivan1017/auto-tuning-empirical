import os, sys
import random, argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
import my_api

_CLANG_O1_PASS_NAMES = {
    "--simplifycfg", "--sroa", "--forceattrs", "--inferattrs", "--ipsccp",
    "--called-value-propagation", "--attributor", "--globalopt", "--mem2reg",
    "--deadargelim", "--instcombine", "--prune-eh", "--functionattrs",
    "--early-cse-memssa", "--libcalls-shrinkwrap", "--pgo-memop-opt",
    "--reassociate", "--loop-simplify", "--lcssa", "--loop-rotate", "--licm",
    "--loop-unswitch", "--indvars", "--loop-idiom", "--loop-deletion",
    "--loop-unroll", "--memcpyopt", "--sccp", "--bdce", "--adce", "--barrier",
    "--rpo-functionattrs", "--globaldce", "--float2int",
    "--lower-constant-intrinsics", "--loop-distribute", "--loop-vectorize",
    "--loop-load-elim", "--alignment-from-assumptions", "--strip-dead-prototypes",
    "--loop-sink", "--instsimplify", "--div-rem-pairs", "--always-inline",
}


def seq_to_str(independent, all_flags, compiler_path=''):
    use_clang = my_api._is_clang(compiler_path)
    opt = ''
    for i in range(len(independent)):
        if independent[i]:
            opt = opt + all_flags[i] + ' '
        else:
            if use_clang: 
                pass
            else:
                negated_flag_name = all_flags[i].replace("-f", "-fno-", 1)
                opt = opt + negated_flag_name + ' '
    return my_api.format_flags(opt, compiler_path)


def extract_sequences_from_file(file_path, expected_length):
    extracted_sequences = []
    with open(file_path, 'r') as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                sequence = [int(x.strip()) for x in line.split(',')]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid PDCAT sequence value at {file_path}:{line_number}"
                ) from exc
            if any(value not in (0, 1) for value in sequence):
                raise ValueError(
                    f"PDCAT sequence must contain only 0/1 at {file_path}:{line_number}"
                )
            if len(sequence) != expected_length:
                raise ValueError(
                    f"PDCAT sequence length mismatch at {file_path}:{line_number}: "
                    f"got {len(sequence)}, expected {expected_length}"
                )
            extracted_sequences.append(sequence)
    return extracted_sequences


def read_flags_from_file(file_path):
    with open(file_path) as f:
        flags = [line.strip() for line in f if line.strip()]
    return flags


def parse_constraints(file_path):
    strong_dependency = []
    weak_dependency = []
    synergistic_relationship = []
    current_category = None
    with open(file_path, 'r') as file:
        lines = file.readlines()
    for line in lines:
        line = line.strip()
        if line.startswith("Strong dependency:"):
            current_category = "strong_dependency"
        elif line.startswith("Weak dependency:"):
            current_category = "weak_dependency"
        elif line.startswith("Synergistic relationship:"):
            current_category = "synergistic_relationship"
        elif line:
            if "->" in line:
                constraints = [item.strip() for item in line.replace("->", ",").split(",")]
            elif "and" in line:
                constraints = [item.strip() for item in line.replace("and", ",").split(",")]
            else:
                continue
            if current_category == "strong_dependency":
                strong_dependency.append(constraints)
            elif current_category == "weak_dependency":
                weak_dependency.append(constraints)
            elif current_category == "synergistic_relationship":
                synergistic_relationship.append(constraints)
    return {
        "strong_dependency": strong_dependency,
        "weak_dependency": weak_dependency,
        "synergistic_relationship": synergistic_relationship
    }


class PDCAT:
    def __init__(self, evaluator, flags, seqs, constraints, permax, permin):
        if permax <= permin:
            raise ValueError("permax must exceed permin")
        self.c = 0.5
        self.evaluator = evaluator
        self.GCC_PATH = evaluator.to_tune_compiler_path
        self.all_flags = flags
        self.initial_seqs = seqs
        self.use_clang = my_api._is_clang(self.GCC_PATH)
        self.initial_pro = self.Obtain_initial_pro()
        self.constraints = constraints
        self.permax = permax
        self.permin = permin

    def constraints_check(self, seq):
        flag_index = {flag: idx for idx, flag in enumerate(self.all_flags)}

        for a, b in self.constraints['strong_dependency']:
            if a in flag_index and b in flag_index:
                if seq[flag_index[a]] == 0 and seq[flag_index[b]] == 1:
                    return True

        for a, b in self.constraints['weak_dependency']:
            if a in flag_index and b in flag_index:
                if seq[flag_index[a]] == 1 and seq[flag_index[b]] == 0:
                    return True
        
        for a, b in self.constraints['synergistic_relationship']:
            if a in flag_index and b in flag_index:
                if seq[flag_index[a]] + seq[flag_index[b]] == 1:
                    return True

        return False

    def Obtain_initial_pro(self):
        if not self.initial_seqs:
            if self.use_clang:
                return [0.5] * len(self.all_flags)
            else:
                return [0.5] * max(0, len(self.all_flags) - 47)

        count = len(self.initial_seqs)
        posterior = [(1 + sum(bits)) / (2 + count) for bits in zip(*self.initial_seqs)]
        return posterior if self.use_clang else posterior[47:]

    def transProbtoflags(self, prob):
        enable_state = []
        for p in prob:
            if random.random() < p:
                enable_state.append(1)
            else:
                enable_state.append(0)
        return enable_state

    def run(self):
        total = 0.0
        count = 0
        if self.use_clang: 
            n = len(self.all_flags)
            missing_o1_passes = _CLANG_O1_PASS_NAMES - set(self.all_flags)
            if missing_o1_passes:
                missing = ", ".join(sorted(missing_o1_passes))
                raise ValueError(f"clang_tuning_flags.txt 缺少 Clang -O1 固定 pass: {missing}")
            o1_mask = [1 if flag in _CLANG_O1_PASS_NAMES else 0 for flag in self.all_flags]
        else:
            common_flags = [1] * 47
        current_pro = self.initial_pro.copy()
        min_thresh = 0.1
        while not self.evaluator.run.expired():
            explored_flags = self.transProbtoflags(current_pro)
            if self.use_clang:
                seq = [1 if o1_mask[i] else explored_flags[i] for i in range(n)]
            else:
                seq = common_flags + explored_flags
            if self.constraints_check(seq):
                continue
            value = self.evaluator.evaluate(seq_to_str(seq, self.all_flags, self.GCC_PATH))
            if value is False:
                continue
            temp = self.evaluator.base_perf / value
            E = (temp - self.permin) / (self.permax - self.permin)
            total += E
            count += 1
            avg = total / count
            diff = abs(E - avg)
            old_pro = current_pro.copy()
            if E > avg:
                for i in range(len(current_pro)):
                    if explored_flags[i] == 1:
                        current_pro[i] = old_pro[i] + self.c * (1 - old_pro[i]) * diff
                    else:
                        current_pro[i] = old_pro[i] - self.c * old_pro[i] * diff
                    if current_pro[i] < min_thresh:
                        current_pro[i] = self.initial_pro[i]
            else:
                for i in range(len(current_pro)):
                    if explored_flags[i] == 1:
                        current_pro[i] = old_pro[i] - self.c * old_pro[i] * diff
                    else:
                        current_pro[i] = old_pro[i] + self.c * (1 - old_pro[i]) * diff
                    if current_pro[i] < min_thresh:
                        current_pro[i] = self.initial_pro[i]

if __name__ == "__main__":
    LOG_DIR = 'log' + os.sep

    parser = argparse.ArgumentParser(description="Preference-Driven Compiler Auto-Tuning")

    parser.add_argument("--log_file", type=str, required=True,
                        help="File to save log")

    parser.add_argument("--source_path", type=str, required=True,
                        help="Path to the source program for tuning")

    parser.add_argument("--gcc_path", type=str, required=True,
                        help="Path of compiler (GCC or Clang)")

    parser.add_argument("--exec_param", type=str, default='',
                        help="Execution parameter for the output executable (can be empty)")

    parser.add_argument("--flag_path", type=str, required=True,
                        help="Tuning flags file")

    parser.add_argument("--sequences_path", type=str, required=True,
                        help="Initial tuning data (can be empty file for Clang pass mode)")

    parser.add_argument("--constraints_path", type=str, required=True,
                        help="Three type constraints")

    parser.add_argument("--permax", type=float, required=True,
                        help="Best performance of generated sequences")

    parser.add_argument("--permin", type=float, required=True,
                        help="Lowest performance of generated sequences")

    parser.add_argument("--project_name", type=str, required=True,
                        help="The project name to be optimized")

    parser.add_argument("--tune_type", type=str, required=True, choices=('size', 'time'),
                        help="tune type: size or time")

    parser.add_argument("--time_budget", type=float, default=5000,
                        help="time budget")
    parser.add_argument("--constrained_time_size", action="store_true")


    args = parser.parse_args()
    LOG_FILE = LOG_DIR + args.log_file
    all_flags = read_flags_from_file(args.flag_path)
    all_constraints = parse_constraints(args.constraints_path)
    good_sequence = extract_sequences_from_file(args.sequences_path, len(all_flags))
    evaluator = my_api.ProjectEvaluator(args, "PDCAT", LOG_FILE)
    pd = PDCAT(evaluator, all_flags, good_sequence, all_constraints, args.permax, args.permin)
    pd.run()
    evaluator.finish()
