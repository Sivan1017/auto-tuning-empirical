#!/usr/bin/env python3
import csv
import gc
import os
from collections import Counter, defaultdict

import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, 'output')
LL_ROOT = '/data/ningran/auto-tuning-dataset/ll_input'
TIME_PT = os.path.join(OUTPUT, 'Phase4_llinput_pyg_dataset.pt')
SIZE_PT = os.path.join(OUTPUT, 'Phase4_llinput_size_pyg_dataset.pt')
TIME_VOCAB = os.path.join(OUTPUT, 'vocab.csv')
SIZE_VOCAB = '/data/ningran/autotuning-size-techniques/cgo25/home/cfsat/pre_output/vocab.csv'
PROJECT_LIST = os.path.join(OUTPUT, 'PerformanceRatio_time_size_77_20260903.csv')
OUT_XLSX = os.path.join(OUTPUT, 'ProgramFeatures_77_20260905.xlsx')


def project_of_graph(name):
    stem = name[:-3] if name.endswith('.ll') else name
    if stem.startswith('cpu2017__602.gcc_s.part'):
        return 'cpu2017_602.gcc_s'
    return stem.replace('__', '_', 1)


def load_vocab(path):
    with open(path, newline='') as f:
        return [row[0] for row in csv.reader(f) if row]


def tensor_counts(tensor):
    return Counter(int(x) for x in tensor.view(-1).tolist())


def extract_graphs(path, prefix, include_structure):
    data = torch.load(path, map_location='cpu')
    aggregate = defaultdict(Counter)
    for name, graph in data.items():
        project = project_of_graph(name)
        c = aggregate[project]
        c['graph_component_count'] += 1
        x_count = tensor_counts(graph.x)
        for index, count in x_count.items():
            c[f'{prefix}_token_{index:03d}_count'] += count
        if not include_structure:
            continue
        nodes = int(graph.num_nodes)
        edges = int(graph.edge_index.shape[1])
        c['graph_node_count'] += nodes
        c['graph_edge_count'] += edges
        types = tensor_counts(graph.type)
        c['instruction_node_count'] += types.get(0, 0)
        c['variable_node_count'] += types.get(1, 0)
        c['constant_node_count'] += types.get(2, 0)
        c['other_node_type_count'] += sum(v for k, v in types.items() if k not in (0, 1, 2))
        flows = tensor_counts(graph.flow)
        c['control_edge_count'] += flows.get(0, 0)
        c['data_edge_count'] += flows.get(1, 0)
        c['call_edge_count'] += flows.get(2, 0)
        c['other_edge_flow_count'] += sum(v for k, v in flows.items() if k not in (0, 1, 2))
        c['function_count'] += len(set(int(x) for x in graph.function.view(-1).tolist()))
        c['basic_block_count'] += len(set(int(x) for x in graph.block.view(-1).tolist()))
        c['self_loop_edge_count'] += int((graph.edge_index[0] == graph.edge_index[1]).sum())
        if graph.position.numel():
            positions = graph.position.view(-1).to(torch.float64)
            c['edge_position_sum'] += float(positions.sum())
            c['edge_position_max'] = max(c.get('edge_position_max', 0), int(positions.max()))
    del data
    gc.collect()
    return aggregate


def ir_stats():
    result = defaultdict(Counter)
    for base, _, files in os.walk(LL_ROOT):
        for name in files:
            if not name.endswith('.ll') or name == 'cpu2017__602.gcc_s.ll':
                continue
            project = project_of_graph(name)
            path = os.path.join(base, name)
            result[project]['ir_file_count'] += 1
            result[project]['ir_byte_count'] += os.path.getsize(path)
            with open(path, 'rb') as f:
                result[project]['ir_line_count'] += sum(1 for _ in f)
    return result


def main():
    with open(PROJECT_LIST, newline='') as f:
        project_rows = list(csv.DictReader(f))
    projects = [row['Project'] for row in project_rows]
    datasets = {row['Project']: row['Project'].split('_', 1)[0] for row in project_rows}
    if len(projects) != 77 or len(set(projects)) != 77:
        raise RuntimeError('expected 77 unique projects')

    time_vocab, size_vocab = load_vocab(TIME_VOCAB), load_vocab(SIZE_VOCAB)
    time = extract_graphs(TIME_PT, 'time', True)
    size = extract_graphs(SIZE_PT, 'size', False)
    ir = ir_stats()
    if set(time) != set(projects) or set(size) != set(projects) or set(ir) != set(projects):
        raise RuntimeError(
            f'project mismatch: expected={len(projects)} time={len(time)} '
            f'size={len(size)} ir={len(ir)}'
        )

    definitions = []
    def define(name, group, meaning, unit='count'):
        definitions.append((name, group, meaning, unit))

    define('ir_file_count', 'IR规模', '合并该数据点时使用的LLVM IR文件数；通常为1，gcc_s为6个分片')
    define('ir_byte_count', 'IR规模', '输入LLVM IR文本的总字节数', 'bytes')
    define('ir_line_count', 'IR规模', '输入LLVM IR文本的总行数', 'lines')
    define('graph_component_count', '图规模', '聚合的ProGraML图分量数；通常为1，gcc_s为6')
    define('graph_node_count', '图规模', 'ProGraML节点总数')
    define('graph_edge_count', '图规模', 'ProGraML有向边总数')
    define('instruction_node_count', '节点类型', 'type=0的指令节点数')
    define('variable_node_count', '节点类型', 'type=1的变量节点数')
    define('constant_node_count', '节点类型', 'type=2的常量节点数')
    define('other_node_type_count', '节点类型', '除type 0/1/2以外的节点数')
    define('function_count', '程序结构', '图中函数编号的去重数量；gcc_s为各分片数量之和')
    define('basic_block_count', '程序结构', '图中基本块编号的去重数量；gcc_s为各分片数量之和')
    define('control_edge_count', '边类型', 'flow=0的控制流边数')
    define('data_edge_count', '边类型', 'flow=1的数据流边数')
    define('call_edge_count', '边类型', 'flow=2的调用边数')
    define('other_edge_flow_count', '边类型', '除flow 0/1/2以外的边数')
    define('self_loop_edge_count', '图结构', '源节点与目标节点相同的自环边数')
    define('edge_node_ratio', '派生比例', '图边数除以图节点数', 'ratio')
    define('instruction_node_fraction', '派生比例', '指令节点数除以总节点数', 'fraction')
    define('variable_node_fraction', '派生比例', '变量节点数除以总节点数', 'fraction')
    define('constant_node_fraction', '派生比例', '常量节点数除以总节点数', 'fraction')
    define('control_edge_fraction', '派生比例', '控制流边数除以总边数', 'fraction')
    define('data_edge_fraction', '派生比例', '数据流边数除以总边数', 'fraction')
    define('call_edge_fraction', '派生比例', '调用边数除以总边数', 'fraction')
    define('mean_edge_position', '边位置', '所有边position属性的算术平均值', 'index')
    define('max_edge_position', '边位置', '边position属性的最大值', 'index')

    for index, token in enumerate(time_vocab):
        define(f'time_token_{index:03d}_count', 'Time模型token',
               f'Time模型词表索引{index}对应token {token!r} 的节点数')
    define(f'time_token_{len(time_vocab):03d}_count', 'Time模型token',
           f'Time模型未知词槽（索引{len(time_vocab)}）的节点数')
    for index, token in enumerate(size_vocab):
        define(f'size_token_{index:03d}_count', 'Size模型token',
               f'Size模型词表索引{index}对应token {token!r} 的节点数')
    define(f'size_token_{len(size_vocab):03d}_count', 'Size模型token',
           f'Size模型未知词槽（索引{len(size_vocab)}）的节点数')

    feature_names = [row[0] for row in definitions]
    values = []
    for project in projects:
        row = Counter()
        row.update(ir[project])
        row.update(time[project])
        for key, value in size[project].items():
            if key != 'graph_component_count':
                row[key] = value
        nodes, edges = row['graph_node_count'], row['graph_edge_count']
        row['edge_node_ratio'] = edges / nodes if nodes else 0
        row['instruction_node_fraction'] = row['instruction_node_count'] / nodes if nodes else 0
        row['variable_node_fraction'] = row['variable_node_count'] / nodes if nodes else 0
        row['constant_node_fraction'] = row['constant_node_count'] / nodes if nodes else 0
        row['control_edge_fraction'] = row['control_edge_count'] / edges if edges else 0
        row['data_edge_fraction'] = row['data_edge_count'] / edges if edges else 0
        row['call_edge_fraction'] = row['call_edge_count'] / edges if edges else 0
        row['mean_edge_position'] = row['edge_position_sum'] / edges if edges else 0
        row['max_edge_position'] = row['edge_position_max']
        values.append([datasets[project], project] + [row.get(name, 0) for name in feature_names])

    wb = Workbook()
    ws = wb.active
    ws.title = 'feature_values'
    ws.append(['Dataset', 'Project'] + feature_names)
    for row in values:
        ws.append(row)
    ws.freeze_panes = 'C2'
    ws.auto_filter.ref = ws.dimensions
    ws.column_dimensions['A'].width = 13
    ws.column_dimensions['B'].width = 34

    wd = wb.create_sheet('feature_dictionary')
    wd.append(['Feature', 'Group', 'Meaning', 'Unit'])
    for row in definitions:
        wd.append(row)
    wd.freeze_panes = 'A2'
    wd.auto_filter.ref = wd.dimensions
    for col, width in {'A': 34, 'B': 18, 'C': 100, 'D': 14}.items():
        wd.column_dimensions[col].width = width

    wm = wb.create_sheet('metadata')
    metadata = [
        ('样本数', 77),
        ('生成日期', '2026-09-05'),
        ('特征性质', '仅程序静态特征；不含GA效果、最佳序列或性能比，避免目标泄漏'),
        ('图来源', TIME_PT),
        ('Time词表', TIME_VOCAB),
        ('Size图来源', SIZE_PT),
        ('Size词表', SIZE_VOCAB),
        ('节点字段', 'x=token索引；type=节点类型；function=函数编号；block=基本块编号'),
        ('边字段', 'flow: 0控制流/1数据流/2调用；position=操作数或边位置'),
        ('gcc_s聚合', '602.gcc_s完整IR过大，使用6个part图；所有计数求和，函数/块数为分片内去重后求和'),
        ('token计数说明', 'time_token和size_token来自各自模型词表编码；最后一个索引是未知词槽'),
    ]
    wm.append(['Item', 'Value'])
    for row in metadata:
        wm.append(row)
    wm.column_dimensions['A'].width = 22
    wm.column_dimensions['B'].width = 120

    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='4F81BD')
    wb.save(OUT_XLSX)

    check = load_workbook(OUT_XLSX, read_only=True, data_only=True)
    if check['feature_values'].max_row != 78:
        raise RuntimeError('feature_values must contain header + 77 rows')
    if check['feature_dictionary'].max_row != len(definitions) + 1:
        raise RuntimeError('feature dictionary row count mismatch')
    print(f'[done] {OUT_XLSX}')
    print(f'[shape] projects=77 features={len(feature_names)}')


if __name__ == '__main__':
    main()
