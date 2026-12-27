import os
import sys

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))
sys.path.append(project_root)

from LLVMEnv.obsUtility.ProGraML.dataset import IndexCustomDataset

test_dataset_root = os.path.join(project_root, 'dataset', 'test')

vocab_path = os.path.join(project_root, 'output', 'vocab.csv')
test_pt_path = os.path.join(project_root, 'output', 'Phase3_test_pyg_dataset.pt')

test_dataset = IndexCustomDataset(root_dir=test_dataset_root, vocab_path=vocab_path)
test_dataset.save(test_pt_path)
