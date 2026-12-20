import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import predict
import train
from iidgcn.engine import Graphs, fit, metrics, splits
from iidgcn.graphs import ped_features
from iidgcn.model import IIDGCN


class ProtocolTests(unittest.TestCase):
    def test_paper_partitions(self):
        y = np.repeat([0, 1], [1341, 1660])
        plan = list(splits(y, repeats=10, seed=42))
        self.assertEqual(len(plan), 50)
        for block in range(0, len(plan), 5):
            group = plan[block:block + 5]
            for s in group:
                indices = np.concatenate((s.train, s.validation, s.test))
                np.testing.assert_array_equal(np.sort(indices), np.arange(len(y)))
                self.assertEqual(y[s.test].sum(), 332)
                self.assertIn(len(s.test), (600, 601))
            for role in ("test", "validation"):
                held_out = np.concatenate([getattr(s, role) for s in group])
                np.testing.assert_array_equal(np.sort(held_out), np.arange(len(y)))
        self.assertFalse(np.array_equal(plan[0].test, plan[5].test))
        for a, b in zip(plan, splits(y, repeats=10, seed=42)):
            np.testing.assert_array_equal(a.test, b.test)
        with self.assertRaises(ValueError):
            list(splits(np.array([0] * 10 + [1] * 4), repeats=1, seed=0))

    def test_metrics_use_class_one_and_continuous_scores(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.5, 0.7, 0.8, 0.4, 0.9])
        result = metrics(y, p)
        self.assertEqual(result["ACC"], 60)
        self.assertEqual(result["SPE"], 50)
        self.assertAlmostEqual(result["SEN"], 200 / 3)
        self.assertAlmostEqual(result["F1"], 200 / 3)
        self.assertAlmostEqual(result["AUC"], 50)

    def test_validation_restores_first_maximum(self):
        torch.manual_seed(33)
        rng = np.random.default_rng(42)
        graphs = Graphs.build(
            np.stack([ped_features(rng.normal(size=(16, 5))) for _ in range(6)]), k=2
        )
        model = IIDGCN(n_rois=5, hidden_dim=4, groups=2)
        states = []
        scores = [[0.9, 0.1], [0.1, 0.9], [0.2, 0.8], [0.8, 0.2]]

        def validate(net, inputs, rows, size):
            np.testing.assert_array_equal(rows, [4, 5])
            states.append(net.classifier.weight.detach().clone())
            return np.array(scores[len(states) - 1])

        with patch("iidgcn.engine.probabilities", side_effect=validate):
            best = fit(
                model, graphs, np.array([0, 1, 0, 1, 0, 1]), np.arange(4), np.array([4, 5]),
                epochs=4, batch_size=3, lr=0.001, gate_lambda=0.001, seed=42,
            )
        self.assertEqual(best, (2, 1.0))
        self.assertFalse(torch.equal(states[1], states[-1]))
        torch.testing.assert_close(model.classifier.weight, states[1])


class EndToEndTests(unittest.TestCase):
    def test_checkpoint_and_unlabeled_prediction(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, out = root / "data.npz", root / "run"
            x = np.random.default_rng(21).normal(size=(12, 30, 90))
            np.savez(data, series=x, labels=np.arange(12) % 2)
            train.main([
                "--data", str(data), "--out", str(out), "--device", "cpu",
                "--repeats", "1", "--epochs", "1", "--k", "12", "--seed", "71",
            ])
            with (out / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sorted(int(row["id"]) for row in rows), list(range(12)))
            with (out / "folds.csv").open(newline="", encoding="utf-8") as stream:
                folds = list(csv.DictReader(stream))
            self.assertEqual(len(folds), 5)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            for metric in ("ACC", "SEN", "SPE", "F1", "AUC"):
                values = [float(f[metric]) for f in folds]
                self.assertAlmostEqual(summary[metric]["mean"], np.mean(values))
                self.assertAlmostEqual(summary[metric]["sd"], np.std(values, ddof=1))

            test = [row for row in rows if row["fold"] == "1"]
            order = [int(row["id"]) for row in test]
            features = np.stack([ped_features(x[i]) for i in order])
            np.savez(root / "test.npz", features=features, ids=order)
            predict.main([
                "--checkpoint", str(out / "checkpoints" / "r01_f01.pt"),
                "--data", str(root / "test.npz"), "--out", str(root / "new.csv"),
            ])
            with (root / "new.csv").open(newline="", encoding="utf-8") as stream:
                new = list(csv.DictReader(stream))
            self.assertEqual([row["id"] for row in new], [row["id"] for row in test])
            for original, loaded in zip(test, new):
                self.assertAlmostEqual(float(original["p_mdd"]), float(loaded["p_mdd"]), places=6)
                self.assertEqual(original["prediction"], loaded["prediction"])

