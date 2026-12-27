import csv
import importlib.util
import os
import tempfile
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ShardSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = load_module(
            'size_primary_driver', 'shell/Phase4_2_size_primary_time_constraint.py')

    def test_shards_are_stable_disjoint_and_complete(self):
        items = [(0, 'd', f'project_{number}', 3) for number in range(17)]
        shards = [self.driver.select_shard(items, '', 3, index)
                  for index in range(3)]
        flattened = [item for shard in shards for item in shard]
        self.assertEqual(len(flattened), len(items))
        self.assertEqual(set(flattened), set(items))
        self.assertEqual(sum(map(len, shards)), len(set(flattened)))
        self.assertEqual(
            shards[1], self.driver.select_shard(items, '', 3, 1))

    def test_filter_does_not_change_shard_ownership(self):
        items = [(0, 'cbench', f'project_{number}', 3) for number in range(8)]
        selected = self.driver.select_shard(items, 'project_4', 3, 1)
        self.assertEqual(selected, [items[4]])


class ResultMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.merger = load_module(
            'size_primary_merger', 'shell/merge_size_primary_time_constraint_results.py')

    def make_csv(self, path, projects):
        fields = sorted(self.merger.REQUIRED_FIELDS)
        with open(path, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for dataset, project in projects:
                row = {field: '' for field in fields}
                row.update({
                    'Dataset': dataset, 'Project': project, 'Status': 'OK',
                    'BestSeq': "['--mem2reg']", 'BestSize': '10',
                    'BestTime': '1', 'SizeOzToBestRatio': '1.1',
                    'TimeO3ToBestRatio': '1.2',
                })
                writer.writerow(row)

    def test_merge_orders_and_preserves_performance_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            labels = os.path.join(directory, 'labels.csv')
            first = os.path.join(directory, 'first.csv')
            second = os.path.join(directory, 'second.csv')
            output = os.path.join(directory, 'merged.csv')
            with open(labels, 'w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['Filename', 'Label'])
                writer.writerow(['cbench/cbench__b.ll', 3])
                writer.writerow(['polybench/polybench__a.ll', 19])
            self.make_csv(first, [('cbench', 'cbench_b')])
            self.make_csv(second, [('polybench', 'polybench_a')])
            missing = self.merger.merge([first, second], output, labels)
            self.assertEqual(missing, [])
            with open(output, newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['Project'] for row in rows],
                             ['polybench_a', 'cbench_b'])
            self.assertEqual(rows[0]['BestSeq'], "['--mem2reg']")
            self.assertEqual(rows[0]['SizeOzToBestRatio'], '1.1')
            self.assertEqual(rows[0]['TimeO3ToBestRatio'], '1.2')

    def test_conflicting_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            first = os.path.join(directory, 'first.csv')
            second = os.path.join(directory, 'second.csv')
            self.make_csv(first, [('cbench', 'cbench_b')])
            self.make_csv(second, [('cbench', 'cbench_b')])
            with open(second, newline='') as stream:
                rows = list(csv.DictReader(stream))
                fields = rows[0].keys()
            rows[0]['BestSize'] = '11'
            with open(second, 'w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(RuntimeError, 'conflicting duplicate'):
                self.merger.load_rows([first, second])


if __name__ == '__main__':
    unittest.main()
