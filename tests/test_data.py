import tempfile
import unittest
from pathlib import Path

import numpy as np

from iidgcn.data import load_data
from iidgcn.graphs import ped_features


class TestData(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cohort.npz"
        self.series = np.random.default_rng(38).normal(size=(2, 23, 90))
        self.features = np.stack([ped_features(x) for x in self.series])

    def test_padded_series(self):
        self.series[1, 16:] = np.nan
        np.savez_compressed(
            self.path, series=self.series, lengths=[23, 16],
            labels=np.array([1, 0], dtype=np.int8), ids=["part-02", "part-01"],
        )
        cohort = load_data(self.path)
        self.assertEqual(cohort.features.shape, (2, 3, 90, 90))
        self.assertEqual(cohort.features.dtype, np.float64)
        np.testing.assert_array_equal(cohort.features[0], self.features[0])
        np.testing.assert_array_equal(cohort.features[1], ped_features(self.series[1, :16]))
        np.testing.assert_array_equal(cohort.ids, ["part-02", "part-01"])
        np.testing.assert_array_equal(cohort.labels, [1, 0])
        self.assertEqual(cohort.labels.dtype, np.int64)

    def test_unlabeled_inputs(self):
        np.savez(self.path, series=self.series)
        with self.assertRaises(ValueError):
            load_data(self.path)
        cohort = load_data(self.path, require_labels=False)
        np.testing.assert_array_equal(cohort.features, self.features)
        np.testing.assert_array_equal(cohort.ids, ["0", "1"])
        self.assertIsNone(cohort.labels)

    def test_precomputed_features(self):
        x = self.features.astype(np.float32)
        x[0, 1, 1, 1] = 1e-9
        x[1, 2, 2, 3] = -1e-9
        x[1, 2, 3, 2] = 0
        np.savez(self.path, features=x, labels=[0, 1], ids=[42, 19])
        cohort = load_data(self.path)
        np.testing.assert_array_equal(cohort.ids, ["42", "19"])
        f = cohort.features
        self.assertEqual(f.dtype, np.float64)
        self.assertTrue(np.all(f >= 0))
        np.testing.assert_array_equal(f, f.swapaxes(-1, -2))
        self.assertEqual(f[0, 1, 1, 1], 0)
        np.testing.assert_array_equal(f[0, 0], x[0, 0])

    def test_invalid_arrays(self):
        for fields in (
            {}, {"features": self.features, "series": self.series},
            {"series": self.series[:, :, :-1]}, {"series": self.series[:0]},
            {"series": self.series, "lengths": [23, 24]},
            {"series": self.series, "lengths": [1, 20]},
            {"series": self.series, "lengths": [12.5, 16.0]},
            {"features": self.features, "lengths": [15, 12]},
            {"features": self.features[:, :2]},
        ):
            with self.subTest(keys=list(fields)), self.assertRaises(ValueError):
                np.savez(self.path, **fields)
                load_data(self.path, require_labels=False)
        for i, j, value in ((0, 1, np.nan), (1, 1, 0.1), (0, 1, -0.1), (0, 1, 0.0), (0, 1, 1.1)):
            x = self.features.copy()
            x[0, 0, i, j] = value
            if value > 1:
                x[0, 0, j, i] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                np.savez(self.path, features=x, labels=[0, 1])
                load_data(self.path)

    def test_invalid_metadata(self):
        for labels in ([1], [0.0, 1.0], [0, -1], [1, 2], [[0], [1]]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                np.savez(self.path, series=self.series, labels=labels)
                load_data(self.path)
        for ids in ([0, 0], ["a", ""], ["a", "a "], ["a"], np.array([1, 2], dtype=object)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                np.savez(self.path, series=self.series, labels=[0, 1], ids=ids)
                load_data(self.path)

