#!/usr/bin/env python3

import argparse
import csv
import os
import tempfile
from collections import Counter


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_CSV = os.path.join(ROOT, 'output', 'Phase4_llinput_size_Sel_Label.csv')
ORDER = {'polybench': 0, 'others': 1, 'cbench': 2, 'cpu2017': 3}
REQUIRED_FIELDS = {
    'Dataset', 'Project', 'ClusterLabel', 'Status', 'SizeOz', 'TimeO3',
    'SearchLoadedTimeO3', 'BestSize', 'BestTime', 'SizeOzToBestRatio',
    'TimeO3ToBestRatio', 'BestSeqLength', 'Evaluations',
    'FeasibleEvaluations', 'RejectedEvaluations', 'GenerationsCompleted',
    'SearchSeconds', 'StopReason', 'O3TimeRuns', 'SearchLoadedO3Medians',
    'BestTimeRuns', 'BestSeq',
}


def filename_to_project(filename):
    base = os.path.basename(filename)
    if base.endswith('.ll'):
        base = base[:-3]
    return base.replace('__', '_', 1)


def expected_projects(label_csv):
    result = []
    with open(label_csv, encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        for row in reader:
            filename = row[0]
            dataset = filename.split('/', 1)[0]
            result.append((ORDER.get(dataset, 9), dataset,
                           filename_to_project(filename)))
    result.sort()
    return [project for _, _, project in result]


def load_rows(paths):
    header = None
    rows = {}
    origins = {}
    for path in paths:
        if not os.path.isfile(path) or not os.path.getsize(path):
            raise RuntimeError(f'missing or empty result file: {path}')
        with open(path, newline='') as stream:
            reader = csv.DictReader(stream)
            current_header = reader.fieldnames
            if current_header is None or not REQUIRED_FIELDS.issubset(current_header):
                raise RuntimeError(f'incompatible result header: {path}')
            if header is None:
                header = current_header
            elif current_header != header:
                raise RuntimeError(f'header differs from first input: {path}')
            for row in reader:
                project = row.get('Project', '').strip()
                if not project:
                    raise RuntimeError(f'row without Project in {path}')
                if project in rows:
                    if rows[project] != row:
                        raise RuntimeError(
                            f'conflicting duplicate project {project}: '
                            f'{origins[project]} and {path}')
                    continue
                rows[project] = row
                origins[project] = path
    return header, rows


def write_atomic(path, header, rows):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode='w', newline='', dir=directory, prefix='.merge-', suffix='.csv',
        delete=False)
    temporary = handle.name
    try:
        with handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def merge(inputs, output, label_csv=LABEL_CSV, allow_partial=False):
    expected = expected_projects(label_csv)
    header, by_project = load_rows(inputs)
    expected_set = set(expected)
    unexpected = sorted(set(by_project) - expected_set)
    missing = [project for project in expected if project not in by_project]
    if unexpected:
        raise RuntimeError(f'unexpected projects: {unexpected}')
    if missing and not allow_partial:
        raise RuntimeError(f'missing {len(missing)} projects: {missing}')
    ordered_rows = [by_project[project] for project in expected
                    if project in by_project]
    write_atomic(output, header, ordered_rows)
    statuses = Counter(row['Status'] for row in ordered_rows)
    print(f'[merge] wrote {len(ordered_rows)}/{len(expected)} projects to {output}')
    print(f'[merge] statuses={dict(sorted(statuses.items()))}')
    if missing:
        print(f'[merge] missing={missing}')
    return missing


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--label-csv', default=LABEL_CSV)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('inputs', nargs='+')
    return parser.parse_args()


def main():
    args = parse_args()
    merge(args.inputs, args.output, args.label_csv, args.allow_partial)


if __name__ == '__main__':
    main()
