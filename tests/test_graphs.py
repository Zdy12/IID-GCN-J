import math
import unittest
from itertools import combinations, product

import numpy as np

from iidgcn.graphs import ped_features, topk_adjacency


def reference_pair(x, y):
    """Direct empirical computation for two ROIs, independent of vectorization."""
    a = (x - x.mean()) / (x.std() + 1e-8) > 0
    b = (y - y.mean()) / (y.std() + 1e-8) > 0
    joint = {(r, s): np.mean((a == r) & (b == s)) for r, s in product((0, 1), repeat=2)}
    p = [sum(joint[r, s] for s in (0, 1)) for r in (0, 1)]
    q = [sum(joint[r, s] for r in (0, 1)) for s in (0, 1)]

    def entropy(probs):
        return -sum(v * math.log2(v) for v in probs if v > 0)

    red = sum(
        prob * math.log2(1 / (p[r] + q[s] - prob))
        for (r, s), prob in joint.items()
        if prob > 0
    )
    u1, u2 = entropy(p) - red, entropy(q) - red
    return red, (u1 + u2) / 2, entropy(joint.values()) - red - u1 - u2


class TestPED(unittest.TestCase):
    def test_empirical_formula(self):
        x = np.random.default_rng(42).normal(size=(171, 9))
        x[:, 0] = 7
        x[:, 1] = np.tile([-1, 0, 1], 57)  # Exact ties at the mean.
        x[:, 2] = x[:, 1] > 0
        f = ped_features(x)
        self.assertEqual(f.shape, (3, 9, 9))
        self.assertEqual(f.dtype, np.float64)
        np.testing.assert_array_equal(f, f.swapaxes(-1, -2))
        self.assertFalse(f.diagonal(axis1=1, axis2=2).any())
        for i, j in combinations(range(9), 2):
            np.testing.assert_allclose(f[:, i, j], reference_pair(x[:, i], x[:, j]), atol=1e-14)

    def test_known_binary_states(self):
        a = np.array([0, 0, 1, 1])
        b = np.array([0, 1, 0, 1])
        x = np.column_stack((a, b, a, 1 - a, np.ones_like(a)))
        f = ped_features(x)
        r = math.log2(4 / 3)
        np.testing.assert_allclose(f[:, 0, 1], [r, 1 - r, r])
        np.testing.assert_allclose(f[:, 0, 2], [1, 0, 0])
        np.testing.assert_allclose(f[:, 0, 3], [1, 0, 0])
        np.testing.assert_allclose(f[:, 0, 4], [0, 0.5, 0])
        np.testing.assert_array_equal(ped_features(np.ones((3, 4))), 0)

    def test_invalid_series(self):
        for x in (np.ones(5), np.ones((0, 3)), np.ones((4, 1)), [[0, 1], [1, np.nan]]):
            with self.assertRaises(ValueError):
                ped_features(x)


class TestTopK(unittest.TestCase):
    def test_union_and_ties(self):
        a = np.array([[0, 9, 6, 1], [9, 0, 5, 4], [6, 5, 0, 2], [1, 4, 2, 0]])
        ties = np.ones_like(a) - np.eye(4, dtype=int)
        f = np.stack((a, ties, a[::-1, ::-1])).astype(np.float32)
        original = f.copy()
        adj = topk_adjacency(f, k=1)
        np.testing.assert_array_equal(f, original)
        self.assertEqual(adj.dtype, f.dtype)
        expected = np.array([[0, 9, 6, 0], [9, 0, 0, 4], [6, 0, 0, 0], [0, 4, 0, 0]])
        np.testing.assert_array_equal(adj[0], expected)
        np.testing.assert_array_equal(adj[2], expected[::-1, ::-1])
        ties[1:, 1:] = 0
        np.testing.assert_array_equal(adj[1], ties)
        np.testing.assert_array_equal(topk_adjacency(f, k=3), f)

    def test_batched_paper_shape(self):
        rng = np.random.default_rng(17)
        f = np.stack([ped_features(rng.normal(size=(180, 90))) for _ in range(2)])
        adj = topk_adjacency(f)
        self.assertEqual(adj.shape, (2, 3, 90, 90))
        np.testing.assert_array_equal(adj, adj.swapaxes(-1, -2))
        for n in range(2):
            np.testing.assert_array_equal(adj[n], topk_adjacency(f[n], 30))
        self.assertTrue((np.count_nonzero(adj, axis=-1) >= 30).all())

    def test_malformed_inputs(self):
        f = np.zeros((3, 4, 4))
        for k in (False, 0, 4, 2.5):
            with self.assertRaises(ValueError):
                topk_adjacency(f, k)
        for shape in ((4, 4), (3, 4, 5), (1, 4, 4)):
            with self.assertRaises(ValueError):
                topk_adjacency(np.zeros(shape), 1)
        for i, j, value in ((1, 1, 1), (0, 1, 2), (0, 1, np.inf), (0, 1, -1)):
            bad = f.copy()
            bad[0, i, j] = value
            with self.assertRaises(ValueError):
                topk_adjacency(bad, 1)

