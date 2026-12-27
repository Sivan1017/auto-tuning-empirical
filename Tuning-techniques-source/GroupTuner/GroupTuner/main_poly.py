from Dataset.process.heads import PolyBench
from Engine.baseline_tuners import RandomTuner
from Engine.satuner import SATuner
from Engine.grouptuner import GroupTuner
from Engine.bocatuner import BOCATuner
from Engine.srtuner import SRTuner
from Engine.cfsca import CFSCATuner
from Space.search_space import Default_Space,Group_Space
import argparse
import os
import csv


module_path = os.path.abspath(__file__)
MODULE_DIR = os.path.dirname(module_path)
parser = argparse.ArgumentParser()
parser.add_argument("--gcc-path", type=str, default='gcc')
parser.add_argument("--round", type=str, default=500)
args = parser.parse_args()
bin_path=args.gcc_path
round=int(args.round)

if __name__ == '__main__':

    prog=[]
    with open(f'{MODULE_DIR}/Dataset/dataset/poly_prog_info.csv','r') as f:
        f_csv=csv.reader(f)
        for row in f_csv:
            prog.append(row[1])
    test_cases=['linear-algebra/solvers/cholesky','medley/floyd-warshall',
    'linear-algebra/blas/gemm']

    for p in test_cases:
        print(p)
        print(f'{p} GroupTuner:')
        space=Group_Space('opts_group.txt')
        evaluator1=PolyBench(p,f'test','GroupTuner',bin_path)
        tuner1=GroupTuner(search_space=space,evaluator=evaluator1,name='GroupTuner')
        tuner1.tune(round)
        
        print(f'{p} SA:')
        space=Default_Space()
        evaluator1=PolyBench(p,f'test','SA',bin_path)
        tuner1=SATuner(search_space=space,evaluator=evaluator1,name='SA')
        tuner1.tune(round)

        print(f'{p} SRTuner:')
        space=Default_Space()
        evaluator1=PolyBench(p,'test','SRTuner',bin_path)
        tuner1=SRTuner(search_space=space,evaluator=evaluator1,name='SRTuner')
        tuner1.tune(round)

        print(f'{p} BOCA:')
        space=Default_Space()
        evaluator1=PolyBench(p,'test','BOCA',bin_path)
        tuner1=BOCATuner(search_space=space,evaluator=evaluator1,name='BOCA')
        tuner1.tune(round)
    
        print(f'{p} RIO:')
        space=Default_Space()
        evaluator1=PolyBench(p,'test','RIO',bin_path)
        tuner1=RandomTuner(search_space=space,evaluator=evaluator1,name='RIO')
        tuner1.tune(round)

        print(f'{p} CFSCA:')
        space=Default_Space()
        evaluator1=PolyBench(p,'test','CFSCA',bin_path)
        tuner1=CFSCATuner(search_space=space,evaluator=evaluator1,name='CFSCA')
        tuner1.tune(round)
