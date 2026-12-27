#!/usr/bin/env python3
import glob
import json
import os
import re
import shlex
import statistics
import subprocess
from collections import Counter

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

DATA_ROOT = "/data/ningran/auto-tuning-dataset"
BUILD_SCRIPTS = os.path.join(DATA_ROOT, "ll_input/_scripts")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output/DatasetCharacteristics_77_20260907.xlsx")


def cloc(files):
    result = subprocess.run(
        ["cloc", "--json", "--quiet", *files], capture_output=True, text=True, check=True
    )
    data = json.loads(result.stdout)
    languages = Counter()
    for language, values in data.items():
        if language not in ("header", "SUM") and isinstance(values, dict):
            languages[language] += values.get("code", 0)
    return data["SUM"]["code"], languages


def manifests():
    result = {}

    pairs = []
    with open(os.path.join(BUILD_SCRIPTS, "build_polybench.sh")) as f:
        for line in f:
            line = line.strip()
            if line.startswith('"') and ":" in line and line.endswith('"'):
                pairs.append(line.strip('"').split(":", 1))
    for name, relative in pairs:
        result["polybench_" + name] = [
            os.path.join(DATA_ROOT, "polyBench/utilities/polybench.c"),
            os.path.join(DATA_ROOT, "polyBench", relative, name + ".c"),
        ]

    names, active = [], False
    with open(os.path.join(BUILD_SCRIPTS, "build_cbench.sh")) as f:
        for line in f:
            if line.startswith("NAMES=("):
                active = True
                continue
            if active and line.strip() == ")":
                break
            if active:
                names.extend(line.split())
    skips = {
        "consumer_mad": "audio_esd.c",
        "security_pgp_d": "gettime.c",
        "security_pgp_e": "gettime.c",
    }
    for name in names:
        files = sorted(glob.glob(os.path.join(DATA_ROOT, "cBench", name, "src/*.c")))
        result["cbench_" + name] = [
            path for path in files if os.path.basename(path) != skips.get(name)
        ]

    result["others_coremark"] = [
        os.path.join(DATA_ROOT, "others/coremark", name)
        for name in ("core_list_join.c", "core_main.c", "core_matrix.c", "core_state.c",
                     "core_util.c", "posix/core_portme.c")
    ]
    result["others_lulesh"] = [
        os.path.join(DATA_ROOT, "others/LULESH", name)
        for name in ("lulesh.cc", "lulesh-comm.cc", "lulesh-init.cc", "lulesh-util.cc",
                     "lulesh-viz.cc")
    ]
    base = os.path.join(DATA_ROOT, "others/miniFE-2.1.0/ref/src")
    result["others_minife"] = [
        os.path.normpath(os.path.join(base, name))
        for name in ("main.cpp", "YAML_Doc.cpp", "YAML_Element.cpp",
                     "../utils/BoxPartition.cpp", "../utils/param_utils.cpp",
                     "../utils/utils.cpp", "../utils/mytimer.cpp")
    ]

    specs = ("600.perlbench_s", "602.gcc_s", "605.mcf_s", "619.lbm_s",
             "620.omnetpp_s", "623.xalancbmk_s", "625.x264_s", "631.deepsjeng_s",
             "638.imagick_s", "641.leela_s", "644.nab_s", "657.xz_s")
    source_suffix = re.compile(r"\.(?:c|cc|cpp|cxx|C|c\+\+)$")
    for name in specs:
        build = os.path.join(
            DATA_ROOT, "cpu2017/benchspec/CPU", name, "build/build_peak_mytest-m64.0000"
        )
        target = name.split(".", 1)[1]
        log = next(
            path for path in (os.path.join(build, "make.out"),
                              os.path.join(build, f"make.{target}.out"))
            if os.path.isfile(path)
        )
        files = []
        with open(log, errors="replace") as f:
            for line in f:
                if " -c " not in line:
                    continue
                try:
                    candidates = [token for token in shlex.split(line) if source_suffix.search(token)]
                except ValueError:
                    continue
                if candidates:
                    path = candidates[-1]
                    path = os.path.normpath(path if os.path.isabs(path) else os.path.join(build, path))
                    if os.path.isfile(path) and path not in files:
                        files.append(path)
        if not files:
            raise RuntimeError(f"no compiled source files discovered for {name}")
        result["cpu2017_" + name] = files
    return result


def fmt_range(values):
    return f"{min(values):,}–{max(values):,}"


def main():
    files_by_project = manifests()
    if len(files_by_project) != 77:
        raise RuntimeError(f"expected 77 data points, got {len(files_by_project)}")
    details = {}
    for i, (project, files) in enumerate(files_by_project.items(), 1):
        if not files or not all(os.path.isfile(path) for path in files):
            raise RuntimeError(f"invalid source manifest for {project}")
        code, languages = cloc(files)
        details[project] = {"files": len(files), "code": code,
                            "languages": "/".join(languages.keys())}
        print(f"[{i:02d}/77] {project}: {code} SLOC, {len(files)} files", flush=True)

    groups = [
        ("CBench", "嵌入式与通用应用程序", "cbench_"),
        ("PolyBench", "数值计算与循环内核", "polybench_"),
        ("SPEC CPU2017", "SPECspeed 2017 整数程序（本文选取的12项）", "cpu2017_"),
        ("CoreMark", "嵌入式处理器核心基准", "others_coremark"),
        ("LULESH", "冲击流体动力学代理应用", "others_lulesh"),
        ("miniFE", "有限元代理应用", "others_minife"),
    ]
    summaries = []
    for suite, domain, selector in groups:
        keys = ([selector] if selector.startswith("others_") else
                [key for key in details if key.startswith(selector)])
        loc = [details[key]["code"] for key in keys]
        count = [details[key]["files"] for key in keys]
        languages = []
        for key in keys:
            for language in details[key]["languages"].split("/"):
                if language not in languages:
                    languages.append(language)
        summaries.append([
            suite, domain, len(keys), "/".join(languages), sum(loc),
            sum(loc) / len(loc), statistics.median(loc), fmt_range(loc),
            sum(count) / len(count), statistics.median(count), fmt_range(count),
        ])

    wb = Workbook()
    ws = wb.active
    ws.title = "paper_summary"
    ws.append(["数据集/程序", "领域", "数据点数", "语言", "有效代码总行数",
               "平均有效代码行数", "有效代码行数中位数", "有效代码行数范围",
               "平均源文件数", "源文件数中位数", "源文件数范围"])
    for row in summaries:
        ws.append(row)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    widths = [19, 38, 12, 13, 18, 20, 22, 22, 17, 19, 18]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + i)].width = width
    for row in ws.iter_rows(min_row=2):
        for index in (5, 6, 8, 9):
            row[index].number_format = "#,##0.00"

    wd = wb.create_sheet("program_details")
    wd.append(["数据集", "数据点", "主要语言", "有效代码行数", "实际编译源文件数"])
    order = {"polybench": 0, "cbench": 1, "cpu2017": 2, "others": 3}
    for project in sorted(details, key=lambda x: (order[x.split("_", 1)[0]], x)):
        family = project.split("_", 1)[0]
        item = details[project]
        wd.append([family, project, item["languages"], item["code"], item["files"]])
    wd.freeze_panes = "A2"
    wd.auto_filter.ref = wd.dimensions
    for col, width in zip("ABCDE", (15, 36, 16, 20, 22)):
        wd.column_dimensions[col].width = width

    wm = wb.create_sheet("methodology")
    notes = [
        ("统计日期", "2026-09-07"),
        ("统计对象", "本实验77个调优数据点构建LLVM IR时实际编译的翻译单元"),
        ("有效代码行数", "cloc的code字段；排除空行和纯注释行"),
        ("源文件数", "实际参与编译的.c/.cc/.cpp等翻译单元数量；不含头文件、输入数据、IR和构建产物"),
        ("平均值", "先按数据点统计，再对数据集内的数据点取算术平均；三个额外程序分别成组"),
        ("PolyBench", "每个数据点包括一个内核源文件及公共utilities/polybench.c"),
        ("CBench例外", "与真实实验一致：consumer_mad排除audio_esd.c；两个PGP项目排除gettime.c"),
        ("SPEC来源", "从各基准canonical make日志的编译命令提取并去重实际翻译单元"),
        ("可复现脚本", os.path.abspath(__file__)),
    ]
    wm.append(["项目", "说明"])
    for row in notes:
        wm.append(row)
    wm.column_dimensions["A"].width = 22
    wm.column_dimensions["B"].width = 110

    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="4F81BD")
            cell.alignment = Alignment(horizontal="center")
    wb.save(OUT)
    check = load_workbook(OUT, read_only=True, data_only=True)
    assert check["paper_summary"].max_row == 7
    assert check["program_details"].max_row == 78
    print(f"[done] {OUT}")


if __name__ == "__main__":
    main()
