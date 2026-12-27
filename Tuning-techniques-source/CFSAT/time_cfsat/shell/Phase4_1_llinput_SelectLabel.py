import os
import re
import sys
import csv
from collections import Counter
from pathlib import Path

import torch
from torch_geometric.data import Batch

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from LLVMEnv.obsUtility.ProGraML.dataset import IndexCustomDataset
from LLVMEnv.net.gean_pyg import GNNEncoder

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Please ensure a GPU is available and CUDA is properly installed.")
device = torch.device('cuda')

METRIC = os.environ.get('CFSAT_METRIC', 'time').strip().lower()
if METRIC not in {'time', 'size'}:
    raise SystemExit(f"CFSAT_METRIC 必须是 time 或 size,实际为 {METRIC!r}")
SIZE_ROOT = os.environ.get('CFSAT_SIZE_TRAIN_ROOT', project_root.parent / 'cfsat' / 'output')
if METRIC == 'time':
    pt_path = os.path.join(project_root, 'output', 'Phase4_llinput_pyg_dataset.pt')
    model_file = os.path.join(project_root, 'output', 'Phase3_graph_trained_model.pth')
    output_csv = os.path.join(project_root, 'output', 'Phase4_llinput_Sel_Label.csv')
    node_vocab_size = 410
else:
    pt_path = os.path.join(project_root, 'output', 'Phase4_llinput_size_pyg_dataset.pt')
    model_file = os.path.join(SIZE_ROOT, 'Phase3_graph_trained_model.pth')
    output_csv = os.path.join(project_root, 'output', 'Phase4_llinput_size_Sel_Label.csv')
    node_vocab_size = 95

GCC_S_PART_RE = re.compile(r'^cpu2017__602\.gcc_s\.part\d+\.ll$')
GCC_S_PROJECT = 'cpu2017__602.gcc_s.ll'


def predict_label(model, pyg):
    if pyg.x.numel():
        min_index = int(pyg.x.min())
        max_index = int(pyg.x.max())
        if min_index < 0 or max_index >= model.node_vocab_size:
            raise ValueError(
                f'图节点词表索引越界: [{min_index}, {max_index}], '
                f'模型容量={model.node_vocab_size}'
            )
    data_batch = Batch.from_data_list([pyg]).to(device)
    with torch.no_grad():
        output = model(data_batch)
        prediction = torch.exp(output)
        return int(torch.argmax(prediction))


def main():
    dataset = IndexCustomDataset.load(pt_path)
    print(f"[load] {pt_path}: {len(dataset)} 个图", flush=True)
    print(f"[input] metric={METRIC} model={model_file} vocab_size={node_vocab_size}",
          flush=True)

    model = GNNEncoder(node_vocab_size=node_vocab_size).to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()

    rows = []
    gcc_part_labels = []

    for name, pyg in dataset.items():
        if pyg is None:
            print(f"[skip] {name}: 图为空(None)", flush=True)
            continue
        label = predict_label(model, pyg)
        if GCC_S_PART_RE.match(name):
            gcc_part_labels.append(label)
            print(f"[gcc part] {name} -> {label}", flush=True)
            continue
        dataset_name = name.split('__')[0]
        rows.append((f"{dataset_name}/{name}", label))
        print(f"[ok] {dataset_name}/{name} -> {label}", flush=True)

    if gcc_part_labels:
        voted = Counter(gcc_part_labels).most_common(1)[0][0]
        rows.append((f"cpu2017/{GCC_S_PROJECT}", voted))
        print(f"[gcc vote] parts={gcc_part_labels} -> {voted}", flush=True)

    rows.sort()
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Filename', 'Cluster Label'])
        writer.writerows(rows)

    print(f"\n[done] metric={METRIC} {len(rows)} 个项目预测完成 -> {output_csv}", flush=True)


if __name__ == '__main__':
    main()
