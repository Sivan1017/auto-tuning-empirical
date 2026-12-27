import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from LLVMEnv.common import get_time_perf

def LeverageSyner_Greedy(SynerList, ll_code, llvm_tools_path):

        all_times = []
        current_passes = []
        total_get_time_perf_calls = 0

        def evaluate_pass_sequence(pass_sequence):
            nonlocal total_get_time_perf_calls
            try:
                time_val = get_time_perf(ll_code, pass_sequence, llvm_tools_path=llvm_tools_path, filename=f"_perf_{uuid.uuid4().hex[:12]}")
                total_get_time_perf_calls += 1
            except Exception as e:
                print(f"Error during time_val: {e}")
                return float('inf')
            return time_val

        with ThreadPoolExecutor() as executor:
            times = list(executor.map(lambda x: evaluate_pass_sequence([x[0], x[1]]), SynerList))

        all_times.extend(times)
        min_time = min(times)
        start_pass_index = times.index(min_time)
        start_pass = list(SynerList[start_pass_index])
        current_passes = start_pass

        while True:
            next_pass = None
            min_value = float('inf')

            with ThreadPoolExecutor() as executor:
                pass_sequences = [current_passes + [pass2] for (pass1, pass2) in SynerList if pass1 == current_passes[-1]]
                times = list(executor.map(evaluate_pass_sequence, pass_sequences))

            all_times.extend(times)
            if times:
                min_value = min(times)
                next_pass = pass_sequences[times.index(min_value)][-1]

            if next_pass and min_value < float('inf'):
                current_passes.append(next_pass)
            else:
                break

            if len(current_passes) == 20:
                break

        min_value = min(all_times)
        return min_value