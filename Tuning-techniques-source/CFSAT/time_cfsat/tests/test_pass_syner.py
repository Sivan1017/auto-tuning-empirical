import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from LLVMEnv.utility.PassSyner import PassSyner


class PassSynerTest(unittest.TestCase):
    def test_time_training_writes_one_row_per_ir_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'nested').mkdir()
            for name in ('a.ll', 'b.ll', 'nested/c.ll', 'ignored.txt'):
                (root / name).touch()

            output = root / 'pairs.csv'
            syner = PassSyner(tmp, llvm_tools_path='', num_works=2)
            syner.Passes = ['-mem2reg']
            with mock.patch('LLVMEnv.utility.PassSyner.get_time_perf', return_value=1.0):
                syner.FindSynerPasses(output)

            with output.open(newline='') as stream:
                names = [row['Filename'] for row in csv.DictReader(stream)]
            self.assertCountEqual(names, ['a.ll', 'b.ll', 'c.ll'])
