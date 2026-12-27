#!/usr/bin/env python3
import csv
import math
import os
import shutil
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'output')
STAMP = 'before_ratio_20260903'

TIME_RESULTS = [
    os.path.join(OUT, 'Phase4_llinput_geannvp_GAResult_117_formal_20260827.csv'),
    os.path.join(OUT, 'Phase4_llinput_time_cpu2017_GAResult_117_formal_20260901.csv'),
]
SIZE_RESULTS = [
    os.path.join(OUT, 'Phase4_llinput_size_geannvp_GAResult_117_formal_20260829.csv'),
    os.path.join(OUT, 'Phase4_llinput_size_cpu2017_GAResult_117_formal_20260831.csv'),
]
TIME_TRACES = [
    os.path.join(OUT, 'Phase4_llinput_geannvp_GATrace_117_formal_20260827.csv'),
    os.path.join(OUT, 'Phase4_llinput_time_cpu2017_GATrace_117_formal_20260901.csv'),
]
SIZE_TRACES = [
    os.path.join(OUT, 'Phase4_llinput_size_geannvp_GATrace_117_formal_20260829.csv'),
    os.path.join(OUT, 'Phase4_llinput_size_cpu2017_GATrace_117_formal_20260831.csv'),
]


def ratio(base, value):
    try:
        base, value = float(base), float(value)
        if not math.isfinite(base) or not math.isfinite(value) or value <= 0:
            return ''
        return f'{base / value:.6f}'
    except (TypeError, ValueError):
        return ''


def rewrite(path, transform):
    backup = path + '.' + STAMP
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    with open(path, newline='') as src:
        reader = csv.DictReader(src)
        rows = list(reader)
        fields, rows = transform(list(reader.fieldnames or []), rows)
    fd, temp = tempfile.mkstemp(prefix='.ratio_', suffix='.csv', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', newline='') as dst:
            writer = csv.DictWriter(dst, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def result_transform(metric):
    def apply(fields, rows):
        column = 'O3ToBestRatio' if metric == 'time' else 'OzToBestRatio'
        base = 't_O3' if metric == 'time' else 'size_Oz'
        best = 't_best' if metric == 'time' else 'size_best'
        if column not in fields:
            fields.append(column)
        for row in rows:
            row[column] = ratio(row[base], row[best])
        return fields, rows
    return apply


def trace_transform(metric, baselines):
    def apply(fields, rows):
        if metric == 'time':
            candidate, best = 'CandidateTime', 'BestTime'
            ccol, bcol = 'CandidateO3ToCandidateRatio', 'O3ToBestRatio'
        else:
            candidate, best = 'CandidateSize', 'BestSize'
            ccol, bcol = 'CandidateOzToCandidateRatio', 'OzToBestRatio'
        for col in (ccol, bcol):
            if col not in fields:
                fields.append(col)
        for row in rows:
            base = baselines[row['Project']]
            row[ccol] = ratio(base, row[candidate])
            row[bcol] = ratio(base, row[best])
        return fields, rows
    return apply


def load_rows(paths, metric):
    rows, baselines = [], {}
    base = 't_O3' if metric == 'time' else 'size_Oz'
    for path in paths:
        rewrite(path, result_transform(metric))
        with open(path, newline='') as f:
            current = list(csv.DictReader(f))
        rows.extend(current)
        baselines.update({row['Project']: row[base] for row in current})
    return rows, baselines


def main():
    time_rows, time_baselines = load_rows(TIME_RESULTS, 'time')
    size_rows, size_baselines = load_rows(SIZE_RESULTS, 'size')
    for path in TIME_TRACES:
        rewrite(path, trace_transform('time', time_baselines))
    for path in SIZE_TRACES:
        rewrite(path, trace_transform('size', size_baselines))

    time_ratio = {row['Project']: row['O3ToBestRatio'] for row in time_rows}
    size_ratio = {row['Project']: row['OzToBestRatio'] for row in size_rows}
    projects = [row['Project'] for row in time_rows]
    if len(projects) != 77 or set(projects) != set(size_ratio):
        raise RuntimeError('time/size project sets are not the same 77 projects')
    summary = os.path.join(OUT, 'PerformanceRatio_time_size_77_20260903.csv')
    with open(summary, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Project', 'Time_O3_to_Best', 'Size_Oz_to_Best'])
        for project in projects:
            writer.writerow([project, time_ratio[project], size_ratio[project]])
    print(summary)


if __name__ == '__main__':
    main()
