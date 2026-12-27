import unittest
from unittest import mock

from LLVMEnv.SearchMethods.GA import LeverageSyner_GA_generic
from LLVMEnv.SearchMethods import ProjectEval


class GenericGATest(unittest.TestCase):
    def test_projects_candidates_to_fixed_flag_order(self):
        evaluated = []

        def time_of(path):
            evaluated.append(list(path))
            return float(len(evaluated))

        flags = ['--a', '--b', '--c']
        population = [
            ['--c', '--removed', '--a', '--a'],
            ['--b', '--a'],
        ]
        best, best_time, _, history = LeverageSyner_GA_generic(
            [], population, time_of, generations=1, ori=10.0,
            max_path_length=3, ordered_flags=flags,
        )

        self.assertEqual(evaluated, [['--a', '--c'], ['--a', '--b']])
        self.assertEqual(best, ['--a', '--c'])
        self.assertEqual(best_time, 1.0)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]['candidate_path'], ['--a', '--c'])

    def test_returns_best_candidate_from_entire_history(self):
        calls = 0

        def time_of(path):
            nonlocal calls
            calls += 1
            return 1.0 if calls == 1 else 9.0

        population = [['--a'], ['--b']]
        best, best_time, _, history = LeverageSyner_GA_generic(
            [('--a', '--b'), ('--b', '--a')], population, time_of,
            generations=2, mutation_rate=1.0, selection_rate=1.0,
            ori=10.0, max_path_length=2, ordered_flags=['--a', '--b'],
        )

        self.assertEqual(best, ['--a'])
        self.assertEqual(best_time, 1.0)
        self.assertGreater(len(history), 2)
        self.assertTrue(all(row['best_time'] == 1.0 for row in history))

    def test_zero_time_budget_performs_no_candidate_evaluation(self):
        best, best_time, _, history = LeverageSyner_GA_generic(
            [], [['--a'], ['--b']], lambda _: 1.0,
            generations=0, ori=10.0, max_path_length=2,
            ordered_flags=['--a', '--b'], time_budget=0,
        )

        self.assertEqual(best, [])
        self.assertEqual(best_time, float('inf'))
        self.assertEqual(history, [])


class ProjectSizeEvalTest(unittest.TestCase):
    def test_size_compiles_then_returns_positive_text_bytes(self):
        with mock.patch.object(ProjectEval.my_api, 'compileProject', return_value=None) as compile_, \
             mock.patch.object(ProjectEval.my_api, 'get_perf', return_value=1234) as get_perf:
            value = ProjectEval.get_project_size_perf('polybench_gemm', ['--sroa'])
        self.assertEqual(value, 1234.0)
        compile_.assert_called_once_with('polybench_gemm', '--sroa', ProjectEval.CLANG_PATH)
        get_perf.assert_called_once_with('polybench_gemm', 'size')

    def test_size_compile_failure_is_infinity(self):
        with mock.patch.object(ProjectEval.my_api, 'compileProject', return_value=False), \
             mock.patch.object(ProjectEval.my_api, 'get_perf') as get_perf:
            value = ProjectEval.get_project_size_perf('polybench_gemm', [])
        self.assertEqual(value, float('inf'))
        get_perf.assert_not_called()

    def test_false_or_nonpositive_size_is_not_misread_as_zero_optimum(self):
        for invalid in (False, None, 0, -1):
            with self.subTest(invalid=invalid), \
                 mock.patch.object(ProjectEval.my_api, 'compileProject', return_value=None), \
                 mock.patch.object(ProjectEval.my_api, 'get_perf', return_value=invalid):
                self.assertEqual(
                    ProjectEval.get_project_size_perf('polybench_gemm', []),
                    float('inf'),
                )


if __name__ == '__main__':
    unittest.main()
