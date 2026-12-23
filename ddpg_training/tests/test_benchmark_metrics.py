"""Finite checks for report/selection mismatches found during the source audit."""
import json
import math
from pathlib import Path
import unittest

from ddpg_training.src.benchmark_metrics import budgeted_run, pdt_median, quantile_speed_review


ROOT = Path(__file__).resolve().parents[2]


class BenchmarkMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT / 'ddpg_training/configs/pa8_fuzzy_ddpg_v2.json').read_text())

    def test_late_first_solution_is_not_a_success(self):
        run = budgeted_run([(.1, None), (.59, math.inf), (.601, 1.0)], .6)
        self.assertIsNone(run['first_solution_seconds'])
        self.assertIsNone(run['final_cost'])
        self.assertEqual(run['report_records'][-1], (.6, None))
        self.assertEqual(run['beyond_budget_records'], [(.601, 1.0)])
        json.dumps(run, allow_nan=False)

    def test_late_improvement_cannot_change_budgeted_cost(self):
        raw = [(.01, None), (.2, 2.0), (.59, 2.0), (.61, 1.0)]
        run = budgeted_run(raw, .6)
        self.assertEqual(run['final_cost'], 2.0)
        self.assertEqual(run['report_records'][-1], (.6, 2.0))
        self.assertEqual(run['events'], [(.2, 2.0)])
        self.assertEqual(raw[-1], (.61, 1.0))  # preserve the input evidence

    def test_early_stop_holds_actual_observed_incumbent(self):
        run = budgeted_run([(.1, 2.0), (.3, 1.5)], .6)
        self.assertEqual(run['report_records'][-1], (.6, 1.5))
        self.assertEqual(run['events'], [(.1, 2.0), (.3, 1.5)])

    def test_exact_horizon_and_equal_timestamps(self):
        run = budgeted_run([(.6, 2.0), (.6, 1.0)], .6)
        self.assertEqual(run['first_solution_seconds'], .6)
        self.assertEqual(run['report_records'], [(0.0, None), (.6, 1.0)])
        self.assertEqual(run['initial_cost'], 1.0)
        self.assertEqual(run['final_cost'], 1.0)

    def test_empty_run_and_setup_exhausting_budget(self):
        for records in ([], [(.7, None)]):
            run = budgeted_run(records, .6)
            self.assertEqual(run['report_records'], [(0.0, None), (.6, None)])
            self.assertIsNone(run['first_solution_seconds'])

    def test_improvement_is_not_interpolated_into_the_past(self):
        run = budgeted_run([(.2, 2.0), (.4, 1.0)], .6)
        cost_at_three_tenths = next(c for t, c in reversed(run['events']) if t <= .3)
        self.assertEqual(cost_at_three_tenths, 2.0)

    def test_pdt_upper_median_differs_from_inverse_cdf_and_average(self):
        # PDT uses UP rounding of p*(N-1), then zero-based nth_element.
        self.assertEqual(pdt_median([.01, .02, .10, .11]), .10)
        self.assertEqual(pdt_median([1.0, 2.0, math.inf, math.inf]), math.inf)
        self.assertEqual(pdt_median([1.0, 2.0, 3.0]), 2.0)
        result = quantile_speed_review([.01, .02, .10, .11], [.02, .04, .10, .11], self.cfg)
        self.assertAlmostEqual(result['time_reductions'][3], .5)  # .02 vs .04

    def test_setup_time_must_not_be_silently_removed(self):
        # The solve-only comparison would claim 20%; PDT's total clock does not.
        solve_flit, solve_base, setup = .08, .10, .02
        result = quantile_speed_review([setup + solve_flit] * 100,
                                      [setup + solve_base] * 100, self.cfg)
        self.assertAlmostEqual(result['mean_time_reduction'], 1 / 6)
        self.assertEqual(result['status'], 'point_estimate_target_not_met')

    def test_missing_quantiles_are_not_dropped(self):
        result = quantile_speed_review([.01] * 80 + [None] * 20, [.1] * 100, self.cfg)
        self.assertIsNone(result['mean_time_reduction'])
        self.assertEqual(result['status'], 'not_fully_evaluable')

    def test_malformed_records_rejected(self):
        cases = [[(.2, 1), (.1, 1)], [(.1, 1), (.2, 2)],
                 [(.1, 1), (.2, None)], [(math.nan, 1)], [(math.inf, 1)],
                 [(-.1, 1)], [(0, 1)], [(.1, 0)], [(.1, math.nan)]]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                budgeted_run(records, .6)
        for budget in (0, -1, math.nan, math.inf):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                budgeted_run([], budget)


if __name__ == '__main__':
    unittest.main()
