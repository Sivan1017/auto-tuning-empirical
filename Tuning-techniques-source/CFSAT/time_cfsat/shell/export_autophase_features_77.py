#!/usr/bin/env python3
import csv
import ctypes
import os
from collections import defaultdict

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LL_ROOT = "/data/ningran/auto-tuning-dataset/ll_input"
PROJECT_LIST = os.path.join(ROOT, "output/PerformanceRatio_time_size_77_20260903.csv")
OUT = os.path.join(ROOT, "output/AutoPhaseFeatures_77_20260906.xlsx")
LIB = os.path.join(ROOT, "DLL/libAutophase_10_0_0.so")

FEATURES = [
    "BBNumArgsHi", "BBNumArgsLo", "onePred", "onePredOneSuc", "onePredTwoSuc",
    "oneSuccessor", "twoPred", "twoPredOneSuc", "twoEach", "twoSuccessor",
    "morePreds", "BB03Phi", "BBHiPhi", "BBNoPhi", "BeginPhi", "BranchCount",
    "returnInt", "CriticalCount", "NumEdges", "const32Bit", "const64Bit",
    "numConstZeroes", "numConstOnes", "UncondBranches", "binaryConstArg",
    "NumAShrInst", "NumAddInst", "NumAllocaInst", "NumAndInst", "BlockMid",
    "BlockLow", "NumBitCastInst", "NumBrInst", "NumCallInst",
    "NumGetElementPtrInst", "NumICmpInst", "NumLShrInst", "NumLoadInst",
    "NumMulInst", "NumOrInst", "NumPHIInst", "NumRetInst", "NumSExtInst",
    "NumSelectInst", "NumShlInst", "NumStoreInst", "NumSubInst", "NumTruncInst",
    "NumXorInst", "NumZExtInst", "TotalBlocks", "TotalInsts", "TotalMemInst",
    "TotalFuncs", "ArgsPhi", "testUnary",
]

MEANINGS = {
    "BBNumArgsHi": "Phi 节点参数总数大于 5 的基本块数",
    "BBNumArgsLo": "Phi 节点参数总数在 [1,5] 的基本块数",
    "onePred": "恰有 1 个前驱的基本块数",
    "onePredOneSuc": "恰有 1 个前驱和 1 个后继的基本块数",
    "onePredTwoSuc": "恰有 1 个前驱和 2 个后继的基本块数",
    "oneSuccessor": "恰有 1 个后继的基本块数",
    "twoPred": "恰有 2 个前驱的基本块数",
    "twoPredOneSuc": "恰有 2 个前驱和 1 个后继的基本块数",
    "twoEach": "恰有 2 个前驱和 2 个后继的基本块数",
    "twoSuccessor": "恰有 2 个后继的基本块数",
    "morePreds": "前驱数大于 2 的基本块数",
    "BB03Phi": "Phi 节点数在 (0,3] 的基本块数",
    "BBHiPhi": "Phi 节点数大于 3 的基本块数",
    "BBNoPhi": "不含 Phi 节点的基本块数",
    "BeginPhi": "位于基本块开头的 Phi 节点数",
    "BranchCount": "分支数",
    "returnInt": "返回整数的调用指令数",
    "CriticalCount": "控制流图中的关键边数",
    "NumEdges": "控制流图边数",
    "const32Bit": "32 位整数常量出现次数",
    "const64Bit": "64 位整数常量出现次数",
    "numConstZeroes": "常量 0 出现次数",
    "numConstOnes": "常量 1 出现次数",
    "UncondBranches": "无条件分支数",
    "binaryConstArg": "至少含一个常量操作数的二元运算数",
    "BlockMid": "指令数在 [15,500] 的基本块数",
    "BlockLow": "指令数小于 15 的基本块数",
    "TotalBlocks": "基本块总数",
    "TotalInsts": "全部 LLVM 指令总数",
    "TotalMemInst": "内存访问指令总数",
    "TotalFuncs": "非外部函数总数",
    "ArgsPhi": "Phi 节点参数总数",
    "testUnary": "一元运算指令数",
}
for opcode in ("AShr", "Add", "Alloca", "And", "BitCast", "Br", "Call",
               "GetElementPtr", "ICmp", "LShr", "Load", "Mul", "Or", "PHI",
               "Ret", "SExt", "Select", "Shl", "Store", "Sub", "Trunc", "Xor", "ZExt"):
    MEANINGS[f"Num{opcode}Inst"] = f"LLVM {opcode} 指令数"


class Datum(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 64), ("value", ctypes.c_int)]


def project_name(filename):
    stem = filename[:-3]
    if stem.startswith("cpu2017__602.gcc_s.part"):
        return "cpu2017_602.gcc_s"
    return stem.replace("__", "_", 1)


def extract(lib, path):
    with open(path, "rb") as f:
        ir = f.read()
    out = (Datum * 56)()
    lib.GetAutophase(ir, out)
    result = {x.name.decode(): int(x.value) for x in out if x.name}
    if len(result) != 56 or set(result) != set(FEATURES):
        raise RuntimeError(f"AutoPhase extraction failed for {path}: got {len(result)} fields")
    if any(v < 0 for v in result.values()) or result["TotalInsts"] <= 0:
        raise RuntimeError(f"invalid AutoPhase values for {path}")
    return result


def main():
    with open(PROJECT_LIST, newline="") as f:
        rows = list(csv.DictReader(f))
    projects = [r["Project"] for r in rows]
    if len(projects) != 77 or len(set(projects)) != 77:
        raise RuntimeError("project list must contain 77 unique projects")

    paths = defaultdict(list)
    for base, _, files in os.walk(LL_ROOT):
        for filename in files:
            if filename.endswith(".ll") and filename != "cpu2017__602.gcc_s.ll":
                paths[project_name(filename)].append(os.path.join(base, filename))
    if set(paths) != set(projects):
        raise RuntimeError(f"IR/project mismatch: missing={set(projects)-set(paths)}, extra={set(paths)-set(projects)}")

    lib = ctypes.CDLL(LIB)
    lib.GetAutophase.argtypes = [ctypes.c_char_p, ctypes.POINTER(Datum)]
    lib.GetAutophase.restype = None
    values = {}
    for i, project in enumerate(projects, 1):
        total = {name: 0 for name in FEATURES}
        for path in sorted(paths[project]):
            one = extract(lib, path)
            for name in FEATURES:
                total[name] += one[name]
        values[project] = total
        print(f"[{i:02d}/77] {project}: insts={total['TotalInsts']} files={len(paths[project])}", flush=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "feature_values"
    ws.append(["Dataset", "Project"] + FEATURES)
    for project in projects:
        ws.append([project.split("_", 1)[0], project] + [values[project][x] for x in FEATURES])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 34

    wd = wb.create_sheet("feature_dictionary")
    wd.append(["Index", "Feature", "Meaning", "Unit"])
    for i, name in enumerate(FEATURES):
        wd.append([i, name, MEANINGS[name], "count"])
    wd.freeze_panes = "A2"
    wd.auto_filter.ref = wd.dimensions
    wd.column_dimensions["B"].width = 25
    wd.column_dimensions["C"].width = 62

    wm = wb.create_sheet("metadata")
    for row in [
        ("Item", "Value"), ("样本数", 77), ("特征维数", 56),
        ("特征定义", "AutoPhase (Huang et al., FCCM 2019) 的 canonical 56-dimensional static feature vector"),
        ("提取器", LIB), ("输入", "各测试程序的未优化 LLVM IR"),
        ("602.gcc_s", "完整 IR 过大；对 6 个互不重叠的 IR 分片分别提取后逐特征求和"),
        ("数据泄漏", "文件不含 time/size 调优结果或最佳序列"),
    ]:
        wm.append(row)
    wm.column_dimensions["A"].width = 20
    wm.column_dimensions["B"].width = 120

    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="4F81BD")
    wb.save(OUT)

    check = load_workbook(OUT, read_only=True, data_only=True)
    assert check["feature_values"].max_row == 78
    assert check["feature_values"].max_column == 58
    assert check["feature_dictionary"].max_row == 57
    print(f"[done] {OUT}: 77 programs x 56 AutoPhase features")


if __name__ == "__main__":
    main()
