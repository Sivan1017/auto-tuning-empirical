import random
from Engine.satuner import SATuner
import math


class GroupTuner(SATuner):
    def __init__(self,search_space,evaluator,name, log_file):
        super().__init__(search_space, evaluator,name)
        self.log_file = log_file
        self.best_opt_setting = None


    def generate_candidate(self, state):
        new_state=dict(state)
        while True:
            group=random.randint(0,self.search_space.group_num-1)
            select_group=self.search_space.space_reverse[group]
            mod = False
            for op in select_group:
                c=random.randint(0,1)
                if c==1:
                    new_state[op]=not new_state[op]
                    mod = True
            if mod:
                break
            

        return new_state

    def evaluate_candidate(self, candidate):
        return self.evaluator.evaluate(self.get_seq(candidate))


    def tune(self, budget, time_budget):
        time_begin = self.evaluator.run.started
        initial_temp=1000
        min_temp=1
        cooling_rate=(min_temp/initial_temp)**(1/(budget-10))
        current_temp=initial_temp
        alpha=5e-5

        best_perf = self.init_state(time_begin=time_begin, time_budget=time_budget)
        n_init = len(self.current_state)
        if n_init == 0:
            print('[tune] init_state returned no valid states, aborting')
            return best_perf
        i = n_init
        best_opt_setting = (self.get_seq(self.best_state)
                            if self.best_state is not None else None)
        self.best_opt_setting = best_opt_setting
        while not self.evaluator.run.expired():
            select_state=self.current_state[random.randint(0, len(self.current_state)-1)]
            candidate = self.generate_candidate(select_state[0])
            cur_perf = self.evaluate_candidate(candidate)
            if cur_perf == False:
                continue
            
            if cur_perf < self.worst_perf:
                self.update_worst_state_perf(candidate, cur_perf)
            else:
                derta=(cur_perf-self.worst_perf)/self.worst_perf
                prob=random.random() -math.exp(-(derta/ (current_temp*alpha)))
                
                if prob<0:
                    self.update_worst_state_perf(candidate, cur_perf)
            
            if cur_perf < best_perf:
                best_perf = cur_perf
                best_opt_setting = self.get_seq(candidate)
                self.best_state = candidate
                self.best_opt_setting = best_opt_setting
            
            seq=f"[{i}] current trial: {cur_perf:.3f}s, best performance so far: {best_perf:.3f}s"
            
            i+=1
            print(seq)
            current_temp*=cooling_rate

        return best_perf
