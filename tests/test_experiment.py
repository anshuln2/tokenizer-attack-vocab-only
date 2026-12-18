"""Small offline tests of replay logic, benchmarking, and evaluation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bpe_replay import experiment, real, synthetic
from bpe_replay.ordering import replay_rules
from bpe_replay.summary import summarize


class ReplayTests(unittest.TestCase):
    def test_blocked_observed_rule_goes_in_earliest_gap(self):
        native = [("a", "b"), ("ab", "c"), ("abc", "d"), ("a", "c"), ("b", "d")]
        observed = set("abcd") | {"abc", "abcd", "ac"}
        expected = [4, 1, 2, 3, 5]
        for method in ("V0", "V1", "V2"):
            order, ranks = replay_rules(method, native, observed, list("abcd"))
            self.assertEqual(ranks, expected if method != "V2" else list(range(1, 6)))
            ready = set("abcd")
            for a, b in order:
                self.assertTrue({a, b} <= ready)
                ready.add(a + b)

    def test_copied_truth_satisfies_zero_slack(self):
        data = synthetic.generate()
        bounds = synthetic.zero_slack_bounds(data)
        for point in [data["truth"], synthetic.fit_lp1(data)]:
            self.assertTrue(np.all(bounds[:, 0] - 1e-10 <= point))
            self.assertTrue(np.all(point <= bounds[:, 1] + 1e-10))
        change = synthetic.first_change(data, synthetic.first_round(data))
        np.testing.assert_array_equal(change[0]["counts"], [0, 450, 2700])
        np.testing.assert_array_equal(change[1]["counts"], [1350, 450, 450])

    def test_changed_settings_cannot_relabel_reference_paths(self):
        cfg = experiment.load_config("replay")
        cfg["synthetic"]["etas"] = [1.0]
        with self.assertRaises(ValueError):
            experiment.settings(cfg, "replay")

    def test_seed_mae_is_computed_before_pooling(self):
        path = np.array([[[0.4, 0.4, 0.2]], [[0.6, 0.2, 0.2]]])
        truth = np.array([0.5, 0.3, 0.2])
        result = dict(seeds=[1, 2], paths=np.stack([path] * 3), starts=path[:, 0], lp1=truth)
        with TemporaryDirectory() as folder:
            rows = summarize([result], ["a", "b", "c"], truth, ["test"], [1], Path(folder))
        self.assertAlmostEqual(rows[1]["pooled_average_mae_pp"], 0)
        self.assertAlmostEqual(rows[1]["average_mae_pp"], 20 / 3)

    def test_small_byte_engine_and_lp(self):
        # One source per pair. Maximizing the scheduled ab over cd and ef
        # gives a zero-slack solution. With the reversal, both beat ab.
        engine = real.engine_type()(list("abcdef"), ["ab", "cd", "ef"])
        ref = np.array([[8, 0, 0], [0, 8, 0], [0, 0, 8]], dtype="i")
        self.assertEqual(engine.train(ref, 1), [("a", "b")])
        observed = set("abcdef") | {"cd", "ef"}
        for flipped in (False, True):
            rows, n, changed, absent = engine.compare(ref, [("a", "b")], observed, flipped)
            self.assertEqual((n, changed, absent), (2, 2 * int(flipped), []))
            expected = np.array([[-8, 8, 0], [-8, 0, 8]])
            np.testing.assert_array_equal(rows[:, 2:], -expected if flipped else expected)
            estimate, cost, limits = real.solve(rows, 1, bounds=True)
            self.assertAlmostEqual(cost, 0.0)
            self.assertAlmostEqual(estimate.sum(), 1.0)
            np.testing.assert_allclose(limits[0], [0, 1 / 3] if flipped else [1 / 3, 1])


if __name__ == "__main__":
    unittest.main()
