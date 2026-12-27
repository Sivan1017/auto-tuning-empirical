import os, sys, random, copy, itertools, argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import my_api
if __package__:
    from .getrelated import get_related_flags, obtain_c_code
else:
    from getrelated import get_related_flags, obtain_c_code


def seq_to_flags(independent, all_flags, compiler_path=''):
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


class CFSCA:
    def __init__(self, evaluator, seed, related_flags, flags):
        self.dim = len(flags)
        self.evaluator = evaluator
        self.seed = seed
        self.related = related_flags
        self.all_flags = flags
        self.budget_exhausted = evaluator.run.expired

    def score(self, seq):
        options = seq_to_flags(seq, self.all_flags, self.evaluator.to_tune_compiler_path)
        value = self.evaluator.evaluate(options)
        return False if value is False else self.evaluator.base_perf / value

    def generate_random_conf(self, x):
        comb = bin(x).replace('0b', '')
        comb = '0' * (self.dim - len(comb)) + comb
        conf = []
        for k, s in enumerate(comb):
            if s == '1':
                conf.append(1)
            else:
                conf.append(0)
        return conf

    def get_ei(self, preds, eta):
        preds = np.array(preds).transpose(1, 0)
        m = np.mean(preds, axis=1)
        s = np.std(preds, axis=1)

        def calculate_f(eta, m, s):
            z = (eta - m) / s
            return (eta - m) * norm.cdf(z) + s * norm.pdf(z)

        if np.any(s == 0.0):
            s_copy = np.copy(s)
            s[s_copy == 0.0] = 1.0
            f = calculate_f(eta, m, s)
            f[s_copy == 0.0] = 0.0
        else:
            f = calculate_f(eta, m, s)
        return f

    def get_ei_predict(self, model, now_best, wait_for_train):
        preds = []
        estimators = model.estimators_
        for e in estimators:
            preds.append(e.predict(np.array(wait_for_train)))
        acq_val_incumbent = self.get_ei(preds, now_best)
        return [[i, a] for a, i in zip(acq_val_incumbent, wait_for_train)]

    def runtime_predict(self, model, wait_for_train):
        estimators = model.estimators_
        sum_of_predictions = np.zeros(len(wait_for_train))
        for tree in estimators:
            predictions = tree.predict(wait_for_train)
            sum_of_predictions += predictions
        a = []
        average_prediction = sum_of_predictions / len(estimators)
        for i in range(len(wait_for_train)):
            x = [wait_for_train[i], average_prediction[i]]
            a.append(x)
        return a

    def getPrecision(self, model, seq):
        true_running = self.score(seq)
        if true_running == False:
            return False, False
        estimators = model.estimators_
        res = []
        for e in estimators:
            tmp = e.predict(np.array(seq).reshape(1, -1))
            res.append(tmp)
        acc_predict = np.mean(res)
        return abs(true_running - acc_predict) / true_running, true_running

    def selectByDistribution(self, merged_predicted_objectives):
        diffs = [abs(perf - merged_predicted_objectives[0][1]) for seq, perf in merged_predicted_objectives]
        diffs_sum = sum(diffs)
        if not diffs_sum:
            return random.randrange(len(diffs))
        probabilities = [diff / diffs_sum for diff in diffs]
        index = list(range(len(diffs)))
        idx = np.random.choice(index, p=probabilities)
        return idx

    def build_RF_by_CompTuner(self):
        inital_indep = []
        inital_dep = []
        while len(inital_indep) < 2 and not self.budget_exhausted():
            candidate = self.generate_random_conf(random.getrandbits(self.dim))
            if candidate in inital_indep:
                continue
            label = self.score(candidate)
            if label is not False:
                inital_indep.append(candidate)
                inital_dep.append(label)
        if len(inital_indep) < 2:
            return None, inital_indep, inital_dep

        all_acc = []
        model = RandomForestRegressor(random_state=self.seed)
        model.fit(np.array(inital_indep), np.array(inital_dep))
        rec_size = 2
        debug_i = 0
        while rec_size < 11:
            if self.budget_exhausted():
                break
            debug_i += 1
            model = RandomForestRegressor(random_state=self.seed)
            model.fit(np.array(inital_indep), np.array(inital_dep))
            global_best = max(inital_dep)
            estimators = model.estimators_
            if all_acc:
                all_acc = sorted(all_acc)
            neighbors = []
            for i in range(30000):
                if self.budget_exhausted():
                    return model, inital_indep, inital_dep
                x = random.randint(0, 2 ** self.dim - 1)
                x = self.generate_random_conf(x)
                if x not in neighbors:
                    neighbors.append(x)
            pred = []
            for e in estimators:
                pred.append(e.predict(np.array(neighbors)))
            acq_val_incumbent = self.get_ei(pred, global_best)
            ei_for_current = [[i, a] for a, i in zip(acq_val_incumbent, neighbors)]
            merged_predicted_objectives = sorted(ei_for_current, key=lambda x: x[1], reverse=True)
            acc = 0
            flag = False
            for x in merged_predicted_objectives:
                if flag or self.budget_exhausted():
                    break
                if x[0] not in inital_indep:
                    acc, lable = self.getPrecision(model, x[0])
                    if acc is False:
                        continue
                    inital_indep.append(x[0])
                    inital_dep.append(lable)
                    all_acc.append(acc)
                    flag = True
            rec_size += 1

            if acc > 0.05 and not self.budget_exhausted():
                indx = self.selectByDistribution(merged_predicted_objectives)
                while merged_predicted_objectives[int(indx)][0] in inital_indep:
                    if self.budget_exhausted():
                        return model, inital_indep, inital_dep
                    indx = self.selectByDistribution(merged_predicted_objectives)
                acc, label = self.getPrecision(model, merged_predicted_objectives[int(indx)][0])
                if acc is not False:
                    inital_indep.append(merged_predicted_objectives[int(indx)][0])
                    inital_dep.append(label)
                    all_acc.append(acc)
                    rec_size += 1
        return model, inital_indep, inital_dep

    def get_critical_flags(self, model, inital_indep, inital_dep):
        if self.budget_exhausted():
            return [], model
        candidate_seq = []
        candidate_per = []
        inital_indep_temp = copy.deepcopy(inital_indep)
        inital_dep_temp = copy.deepcopy(inital_dep)

        print('debug: begin to generate 30000 seqs')
        while len(candidate_seq) < 30000:
            if self.budget_exhausted():
                return [], model
            x = random.randint(0, 2 ** self.dim - 1)
            initial_training_instance = self.generate_random_conf(x)
            if initial_training_instance not in candidate_seq:
                candidate_seq.append(initial_training_instance)
        print('debug: end to generate 30000 seqs')
        all_per = self.runtime_predict(model, candidate_seq)
        candidate_per = [all[1] for all in all_per]
        pos_seq = [0] * len(self.related)
        ranked = sorted(zip(candidate_seq, candidate_per),
                        key=lambda item: item[1], reverse=True)
        now_best_seq = None
        now_best = False
        for predicted_seq, _ in ranked:
            if self.budget_exhausted():
                break
            measured = self.score(predicted_seq)
            if measured is False:
                continue
            now_best_seq = predicted_seq
            now_best = measured
            break
        if now_best_seq is None:
            return [], model

        inital_indep_temp.append(now_best_seq)
        inital_dep_temp.append(now_best)
        model_new = RandomForestRegressor(random_state=self.seed)
        model_new.fit(np.array(inital_indep_temp), np.array(inital_dep_temp))

        for idx in range(len(self.related)):
            if self.budget_exhausted():
                break
            new_candidate = []
            for j in range(len(candidate_seq)):
                seq = copy.deepcopy(candidate_seq[j])
                seq[self.related[idx]] = 1 - seq[self.related[idx]]
                new_candidate.append(seq)
            new_per = [all[1] for all in self.runtime_predict(model_new, new_candidate)]
            new_seq = [all[0] for all in self.runtime_predict(model_new, new_candidate)]
            new_best_seq = new_seq[new_per.index(max(new_per))]
            new_best = self.score(new_best_seq)
            if new_best == False:
                continue

            for l in range(len(new_candidate)):
                if (candidate_per[l] > new_per[l] and new_candidate[l][self.related[idx]] == 1) or (candidate_per[l] < new_per[l] and new_candidate[l][self.related[idx]] == 0):
                    pos_seq[idx] -= 1
                else:
                    pos_seq[idx] += 1
            inital_indep_temp.append(new_best_seq)
            inital_dep_temp.append(new_best)
            model_new = RandomForestRegressor(random_state=self.seed)
            model_new.fit(np.array(inital_indep_temp), np.array(inital_dep_temp))

        sort_pos = sorted(enumerate(pos_seq), key=lambda x: x[1], reverse=True)
        critical_flag_idx = []
        for i in range(min(10, len(sort_pos))):
            critical_flag_idx.append(self.related[sort_pos[i][0]])
        return critical_flag_idx, model_new

    def searchBycritical(self, critical_flag):
        permutations = list(itertools.product([0, 1], repeat=10))
        seqs = []
        while len(seqs) < 1024 * 40:
            if self.budget_exhausted():
                return []
            x = random.randint(0, 2 ** self.dim - 1)
            initial_training_instance = self.generate_random_conf(x)
            if initial_training_instance not in seqs:
                seqs.append(initial_training_instance)
        for i in range(len(permutations)):
            for idx in range(len(critical_flag)):
                for offset in range(0, 1024 * 40, 1024):
                    seqs[i + offset][critical_flag[idx]] = permutations[i][idx]
        return seqs

    def run(self):
        model, inital_indep, inital_dep = self.build_RF_by_CompTuner()
        if model is None or self.budget_exhausted():
            return
        critical_flag, model_new = self.get_critical_flags(model, inital_indep, inital_dep)
        while not self.budget_exhausted():
            seq = self.searchBycritical(critical_flag)
            if not seq or self.budget_exhausted():
                break
            result = self.runtime_predict(model_new, seq)
            sorted_result = sorted(result, key=lambda x: x[1], reverse=True)
            selected_seq = None
            for predicted_seq, _ in sorted_result:
                if self.budget_exhausted():
                    break
                measured = self.score(predicted_seq)
                if measured is False:
                    continue
                selected_seq = predicted_seq
                break
            if selected_seq is None:
                break


def read_flags_from_file(file_path):
    with open(file_path, 'r') as file:
        flags = file.read().strip()
    return [flag.strip() for flag in flags.split('\n') if flag.strip()]


if __name__ == '__main__':

    LOG_DIR = 'log' + os.sep

    parser = argparse.ArgumentParser(description="CFSCA")

    parser.add_argument("--log_file", type=str, required=True,
                        help="File to save log")

    parser.add_argument("--source_path", type=str, required=True,
                        help="Path to the source program for tuning")

    parser.add_argument("--gcc_path", type=str, required=True,
                        help="Path of compiler (GCC or Clang)")

    parser.add_argument("--exec_param", type=str, default=None,
                        help="Execution parameter for the output executable (can be empty)")

    parser.add_argument("--related_flags", type=str, default=None,
                        help="Related flags for tuning (can be a comma-separated string).")

    parser.add_argument("--flags_path", type=str, required=True,
                        help="Tuning flags file")

    parser.add_argument("--project_name", type=str, required=True,
                        help="project name")

    parser.add_argument("--tune_type", type=str, required=True,
                        help="tune type (can be size or time).")

    parser.add_argument("--to_tune_compiler_path", type=str, required=True,
                        help="to tune compiler path")

    parser.add_argument("--time_budget", type=float, default=5000,
                        help="time required to tune")
    parser.add_argument("--constrained_time_size", action="store_true")

    args = parser.parse_args()
    LOG_FILE = LOG_DIR + args.log_file
    all_flags = read_flags_from_file(args.flags_path)
    seed = int(os.environ.get("TUNING_SEED", 456))
    np.random.seed(seed)
    evaluator = my_api.ProjectEvaluator(args, "CFSCA", LOG_FILE)
    pr = my_api.AbsolutePathRecorder()
    code = obtain_c_code(pr.project_name_to_srcpath[args.project_name])
    cfsca = CFSCA(evaluator, seed, get_related_flags(code, all_flags), all_flags)
    cfsca.run()
    evaluator.finish()
