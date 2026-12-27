import csv
import importlib
import os
import subprocess
import tempfile
import unittest
from unittest import mock


class SizeWorkflowTest(unittest.TestCase):
    def test_driver_uses_oz_size_worker_and_writes_result_and_trace(self):
        module_name = 'shell.Phase4_2_geannvp_GAtest_llinput'
        with mock.patch.dict(os.environ, {'CFSAT_METRIC': 'size'}):
            driver = importlib.import_module(module_name)
            driver = importlib.reload(driver)

        with tempfile.TemporaryDirectory() as tmp:
            labels = os.path.join(tmp, 'labels.csv')
            passseq = os.path.join(tmp, 'passseq.csv')
            edges = os.path.join(tmp, 'edges.csv')
            result = os.path.join(tmp, 'result.csv')
            trace = os.path.join(tmp, 'trace.csv')
            with open(labels, 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Filename', 'Cluster Label'],
                    ['polybench/polybench__gemm.ll', 7],
                ])
            with open(passseq, 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Cluster Label', 'Pass Sequences'],
                    [7, "['--sroa']"],
                    [7, "['--dce']"],
                ])
            with open(edges, 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Cluster Label', 'Synerpairs'],
                    [7, "[('--sroa', '--dce'), ('--dce', '--sroa')]"],
                ])

            driver.LABEL_CSV = labels
            driver.PASSSEQ_CSV = passseq
            driver.EDGES_CSV = edges
            driver.OUT_CSV = result
            driver.TRACE_CSV = trace
            driver.GENERATIONS = 1
            driver.TIME_BUDGET = 60
            driver.MAXPOP = 0
            driver.EVAL_WORKERS = 2
            driver.INCLUDE_PROJECTS = set()
            driver.EXCLUDE_DATASETS = set()

            values = iter([2000.0, 1000.0, 900.0, 800.0])
            worker_calls = []

            def fake_run(command, **kwargs):
                worker_calls.append(command)
                return subprocess.CompletedProcess(
                    command, 0, stdout=f'{next(values)}\n', stderr='',
                )

            with mock.patch.object(driver, 'ensure_parallel_workspaces',
                                   return_value=[tmp + '/', tmp + '/']), \
                 mock.patch.object(driver.subprocess, 'run', side_effect=fake_run), \
                 mock.patch.object(driver.sys, 'argv', ['driver']):
                driver.main()

            self.assertEqual(worker_calls[0][-2:], ['[]', 'size'])
            self.assertEqual(worker_calls[1][-2:], ["['-Oz']", 'size'])
            self.assertTrue(all(call[-1] == 'size' for call in worker_calls))

            with open(result, newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['size_O0'], '2000.000000')
            self.assertEqual(rows[0]['size_Oz'], '1000.000000')
            self.assertEqual(rows[0]['size_best'], '800.000000')
            self.assertEqual(rows[0]['ReductionOverOz'], '0.2000')
            self.assertEqual(rows[0]['OzToBestRatio'], '1.250000')
            self.assertEqual(rows[0]['Evaluations'], '2')

            with open(trace, newline='') as f:
                trace_rows = list(csv.DictReader(f))
            self.assertEqual(len(trace_rows), 2)
            self.assertEqual(trace_rows[-1]['BestSize'], '800.000000')
            self.assertEqual(trace_rows[-1]['BestReductionOverOz'], '0.200000')

    def test_time_remains_default_and_uses_o3_with_legacy_columns(self):
        module_name = 'shell.Phase4_2_geannvp_GAtest_llinput'
        with mock.patch.dict(os.environ, {'CFSAT_METRIC': 'time'}):
            driver = importlib.reload(importlib.import_module(module_name))
        with tempfile.TemporaryDirectory() as tmp:
            paths = {name: os.path.join(tmp, name + '.csv')
                     for name in ('labels', 'passseq', 'edges', 'result', 'trace')}
            with open(paths['labels'], 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Filename', 'Cluster Label'],
                    ['polybench/polybench__gemm.ll', 1],
                ])
            with open(paths['passseq'], 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Cluster Label', 'Pass Sequences'], [1, "['--sroa']"],
                ])
            with open(paths['edges'], 'w', newline='') as f:
                csv.writer(f).writerows([
                    ['Cluster Label', 'Synerpairs'], [1, '[]'],
                ])
            driver.LABEL_CSV, driver.PASSSEQ_CSV, driver.EDGES_CSV = (
                paths['labels'], paths['passseq'], paths['edges'])
            driver.OUT_CSV, driver.TRACE_CSV = paths['result'], paths['trace']
            driver.GENERATIONS, driver.TIME_BUDGET = 1, 60
            driver.MAXPOP, driver.EVAL_WORKERS = 0, 1
            driver.INCLUDE_PROJECTS, driver.EXCLUDE_DATASETS = set(), set()
            values = iter([10.0, 5.0, 4.0])
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(
                    command, 0, stdout=f'{next(values)}\n', stderr='')

            with mock.patch.object(driver, 'ensure_parallel_workspaces',
                                   return_value=[tmp + '/']), \
                 mock.patch.object(driver.subprocess, 'run', side_effect=fake_run), \
                 mock.patch.object(driver.sys, 'argv', ['driver']):
                driver.main()
            self.assertEqual(calls[1][-2:], ["['-O3']", 'time'])
            with open(paths['result'], newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertIn('t_O3', rows[0])
            self.assertNotIn('size_Oz', rows[0])
            self.assertEqual(rows[0]['t_best'], '4.000000')


if __name__ == '__main__':
    unittest.main()
