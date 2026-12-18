"""Regression checks against the independent, archived ten-seed simulation."""

import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from bpe_replay import METHODS, synthetic

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "synthetic.npz"


class SyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic.generate()

    def test_target_and_reference_are_reproducible(self):
        notes = [note for source in self.data["target"] for note in source]
        self.assertEqual([len(s) for s in self.data["target"]], [500, 300, 200])
        self.assertEqual(len(set(notes)), 1000)
        self.assertEqual({len(note.encode("ascii")) for note in notes}, {44})
        self.assertEqual(
            sha256("\n".join(notes).encode()).hexdigest(),
            "430e90af9e9162136abd6ba73134e263c92d48e217fc4ce29a1e735fe2d3bf17",
        )
        for target, reference, copies in zip(self.data["target"], self.data["reference"], (6, 10, 15)):
            self.assertEqual(len(reference), 3000)
            self.assertEqual(Counter(reference), Counter(target * copies))
        np.testing.assert_array_equal(self.data["truth"], [0.5, 0.3, 0.2])
        self.assertEqual(len(self.data["observed"]), 46)
        self.assertEqual(self.data["order"][:2], [("t", "s"), ("i", "l")])

    def test_methods_only_receive_spelling_and_panels(self):
        public = {key: self.data[key] for key in ("observed", "reference")}
        first = synthetic.first_round(public)
        self.assertEqual(first["allocation"], (409, 200, 291))
        self.assertEqual(first["V0"]["order"], first["V1"]["order"])
        self.assertEqual(first["V2"]["order"], first["native"])
        self.assertEqual(first["native"][19], ("o", "w"))
        self.assertEqual(first["V0"]["order"][21], ("o", "w"))
        self.assertEqual([first[m]["reversals"] for m in METHODS], [0, 6, 7])

    def test_reproduction_of_lp1_and_all_nine_trajectory_prefixes(self):
        out = synthetic.run(self.data, steps=5, seeds=(7301,))
        with np.load(REFERENCE, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["etas"], out["etas"])
            np.testing.assert_array_equal(saved["starts"][:1], out["starts"])
            np.testing.assert_array_equal(saved["lp1"], out["lp1"])
            np.testing.assert_array_equal(saved["paths"][:, :, :1, :5], out["paths"])

    def test_different_merge_budget(self):
        data = synthetic.generate(merges=8)
        self.assertEqual(len(data["order"]), 8)
        self.assertEqual(data["target"], self.data["target"])
        result = synthetic.run(data, merges=8, steps=2, seeds=[7310], etas=(0.05,))
        self.assertEqual(result["paths"].shape, (1, 3, 1, 2, 3))
        np.testing.assert_allclose(result["paths"].sum(axis=-1), 1)
        with self.assertRaises(ValueError):
            synthetic.run(data, steps=1, merges=24)
