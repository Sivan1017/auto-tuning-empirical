import os
import sys
import time
import torch
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from LLVMEnv.SearchMethods.ProjectEval import LOCAL_DATASET_ROOT
from LLVMEnv.obsUtility.ProGraML.dataset import IndexCustomDataset

METRIC = os.environ.get('CFSAT_METRIC', 'time').strip().lower()
if METRIC not in {'time', 'size'}:
    raise SystemExit(f"CFSAT_METRIC 必须是 time 或 size,实际为 {METRIC!r}")
SIZE_ROOT = os.environ.get('CFSAT_SIZE_TRAIN_ROOT', project_root.parent / 'cfsat' / 'output')
LL_INPUT_ROOT = os.path.join(LOCAL_DATASET_ROOT, 'll_input')
vocab_path = (os.path.join(project_root, 'output', 'vocab.csv') if METRIC == 'time'
              else os.path.join(SIZE_ROOT, 'vocab.csv'))
out_name = ('Phase4_llinput_pyg_dataset.pt' if METRIC == 'time'
            else 'Phase4_llinput_size_pyg_dataset.pt')
out_pt_path = os.path.join(project_root, 'output', out_name)
os.makedirs(os.path.dirname(out_pt_path), exist_ok=True)

EXCLUDE_NAMES = {'cpu2017__602.gcc_s.ll'}

sub = sys.argv[1] if len(sys.argv) > 1 else ''
scan_root = os.path.join(LL_INPUT_ROOT, sub) if sub else LL_INPUT_ROOT
if not os.path.isdir(scan_root):
    raise SystemExit(f"输入目录不存在: {scan_root}")

PROGRAML_TIMEOUT = 3600

encoded = {}
if os.path.exists(out_pt_path):
    encoded = torch.load(out_pt_path)
    print(f"[resume] 已有 {len(encoded)} 个编码结果,跳过这些", flush=True)

dataset = IndexCustomDataset(
    root_dir=scan_root,
    vocab_path=vocab_path,
    timeout=PROGRAML_TIMEOUT,
    exclude_names=EXCLUDE_NAMES,
)
include_names = {
    name.strip()
    for name in os.environ.get('CFSAT_INCLUDE_LL', '').split(',')
    if name.strip()
}
if include_names:
    dataset.files = [path for path in dataset.files
                     if os.path.basename(path) in include_names]
    found = {os.path.basename(path) for path in dataset.files}
    missing_names = include_names - found
    if missing_names:
        raise SystemExit(f"CFSAT_INCLUDE_LL 未找到: {sorted(missing_names)}")

total = len(dataset)
print(f"[scan] metric={METRIC} {scan_root} 下待处理 .ll: {total} 个"
      f"(已排除 {sorted(EXCLUDE_NAMES)})", flush=True)
print(f"[input] vocab={vocab_path}", flush=True)

done, skipped, failed = 0, 0, []
for i in range(total):
    name = os.path.basename(dataset.files[i])
    if name in encoded:
        skipped += 1
        continue
    t0 = time.time()
    try:
        encoded[name] = dataset[i]
        torch.save(encoded, out_pt_path)
        done += 1
        print(f"[ok {done}] {name}  ({time.time()-t0:.1f}s)  total={len(encoded)}", flush=True)
    except Exception as e:
        failed.append(name)
        print(f"[FAIL] {name}  ({time.time()-t0:.1f}s)  {type(e).__name__}: {e}", flush=True)

print(f"\n[done] 新编码 {done},跳过(已存在){skipped},失败 {len(failed)}")
if failed:
    print("[failed list] " + ", ".join(failed))
print(f"[out] {out_pt_path}  共 {len(encoded)} 个图")
