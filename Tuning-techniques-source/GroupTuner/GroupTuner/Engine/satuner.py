from Engine.common import Tuner
import random
import math
import os, sys, time
FLOAT_MAX = float('inf')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import my_api

module_path = os.path.abspath(__file__)
MODULE_DIR = os.path.dirname(module_path)


def reverse_op(op):
    if op.startswith('-fno-'):
        return f'-f{op[5:]}'
    return f'-fno-{op[2:]}'


class SATuner(Tuner):

    def __init__(self, search_space, evaluator,name):
        super().__init__(search_space, evaluator,name)
        self.best_state = None
        self.O3_01_result = self.evaluator.evaluate(self.get_seq(self.search_space.O3_state))
        if self.O3_01_result is False:
            self.O3_01_result = FLOAT_MAX
            self.current_state = []
            self.worst_state, self.worst_perf = None, FLOAT_MAX
        else:
            self.current_state=[[self.search_space.O3_state, self.O3_01_result]]
            self.worst_state,self.worst_perf=self.current_state[0][0],self.current_state[0][1]
    
    def get_seq(self, state):
        use_clang = my_api._is_clang(
            getattr(self.evaluator, 'to_tune_compiler_path', '')
        )
        seq = ''
        for key in state:
            if state[key]:
                seq += f' {key} '
            else:
                if use_clang:
                    pass
                else:
                    seq += f' {reverse_op(key)} '
        return my_api.format_flags(seq, getattr(self.evaluator, 'to_tune_compiler_path', ''))
    
    def generate_candidate(self, state,md5_orig):
        from Dataset.process.database import Md5TestTime
        while True:
            new_state=dict(state)       
            for op in new_state:
                c=random.randint(0,1)
                if c==1:
                    new_state[op]=not new_state[op]

            seq2=self.get_seq(new_state)
            new_md5=self.evaluator.compile(seq2)

            if md5_orig!=new_md5 and not Md5TestTime.exist(self.evaluator.session,new_md5):
                return new_state

    def evaluate_candidate(self, candidate):
        return self.evaluator.evaluate(self.get_seq(candidate))
    

    def update_worst_state_perf(self, candidate, exec_time):
        self.current_state.remove([self.worst_state,self.worst_perf])
        self.current_state.append([candidate,exec_time])
        self.worst_state, self.worst_perf = self.current_state[0][0],self.current_state[0][1]
        for i in range(1,len(self.current_state)):
            if self.current_state[i][1] > self.worst_perf:
                self.worst_perf=self.current_state[i][1]
                self.worst_state=self.current_state[i][0]


    def init_state(self, time_begin=None, time_budget=None, max_retries=50):
        i = 1
        best_perf = self.O3_01_result if isinstance(self.O3_01_result, (int, float)) else FLOAT_MAX
        best_state = self.search_space.O3_state if self.current_state else None
        retry_count = 0
        while len(self.current_state) < 10:
            if time_begin is not None and time_budget is not None:
                elapsed = time.monotonic() - time_begin
                if elapsed >= float(time_budget):
                    print(f'[init_state] time budget exhausted during init '
                          f'(elapsed={elapsed:.1f}s, budget={time_budget}s, '
                          f'collected {len(self.current_state)}/10 states)')
                    break
            if (not getattr(self.evaluator, 'constrained_time_size', False)
                    and retry_count >= max_retries):
                print(f'[init_state] max retries ({max_retries}) reached, '
                      f'stopping with {len(self.current_state)} states')
                break
            origin = (getattr(self.evaluator, 'initial_state', None)
                      or self.search_space.O3_state)
            new_state = self.generate_candidate(origin)
            new_perf = self.evaluate_candidate(new_state)
            if new_perf == False:
                retry_count += 1
                print(f'[init_state] evaluation failed '
                      f'(retry {retry_count}/{max_retries}): {self.get_seq(new_state)}')
                continue
            if not self.current_state:
                self.worst_state = new_state
                self.worst_perf = new_perf
            elif new_perf > self.worst_perf:
                self.worst_state = new_state
                self.worst_perf = new_perf
            if new_perf < best_perf:
                best_perf = new_perf
                best_state = new_state
            self.current_state.append([new_state, new_perf])
            print(f'[{i}] initial state: {new_perf:.3f}s, best so far: {best_perf:.3f}s')
            i += 1
        self.best_state = best_state
        return best_perf
    
    def tune(self, budget):
        from Dataset.process.database import TunerRecord
        initial_temp=1000
        min_temp=1
        cooling_rate=(min_temp/initial_temp)**(1/(budget-10))
        current_temp=initial_temp
        alpha=5e-5

        best_perf=self.init_state()
        i=10
        
        while i<=budget:
            select_state=self.current_state[random.randint(0,9)]
            candidate = self.generate_candidate(select_state[0],select_state[2])
            exec_time,bin_md5 = self.evaluate_candidate(candidate)
            if exec_time==-1 or exec_time==None:
                continue
            
            if exec_time<self.worst_perf:
                self.update_worst_state_perf(candidate,exec_time,bin_md5)    
            else:
                derta=(exec_time-self.worst_perf)/self.worst_perf
                prob=random.random() -math.exp(-(derta/ (current_temp*alpha)))
                
                if prob<0:
                    self.update_worst_state_perf(candidate,exec_time,bin_md5)

            if exec_time<best_perf:
                best_perf = exec_time
                best_opt_setting = self.get_seq(candidate)
           
            seq=f"[{i}] current trial: {exec_time:.3f}s, best performance so far: {best_perf:.3f}s"
            
            TunerRecord.add(self.session,i,exec_time,best_perf)
            i+=1
            print(seq)
            current_temp*=cooling_rate

        return best_perf
