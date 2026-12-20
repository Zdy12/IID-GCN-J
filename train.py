"""Run repeated stratified five-fold classification with IID-GCN."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch

from iidgcn.data import load_data
from iidgcn.engine import Graphs, fit, metrics, probabilities, splits
from iidgcn.model import IIDGCN


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data", type=Path, required=True, help="Input cohort NPZ")
    p.add_argument("--out", type=Path, required=True, help="New directory for this run")
    p.add_argument(
        "--device", choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu", help="Training device"
    )
    p.add_argument("--repeats", type=int, default=10, help="Five-fold repetitions")
    p.add_argument("--epochs", type=int, default=200, help="Training epochs per fold")
    p.add_argument("--batch-size", type=int, default=32, help="Participants per batch")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    p.add_argument("--seed", type=int, default=42, help="Base random seed")
    p.add_argument("--k", type=int, default=30, help="Top-k neighbors before symmetrization")
    p.add_argument("--hidden-dim", type=int, default=32, help="Node embedding width")
    p.add_argument("--groups", type=int, default=13, help="Latent groups per channel")
    p.add_argument("--eta-max", type=float, default=1.0, help="Edge modulation bound")
    p.add_argument("--gate-lambda", type=float, default=1e-3, help="Gate penalty weight")
    args = p.parse_args(argv)
    if min(args.repeats, args.epochs, args.batch_size, args.hidden_dim, args.groups) < 1:
        p.error("repeats, epochs, batch size, hidden dimension and groups must be positive")
    if not 1 <= args.k < 90 or not 0 < args.eta_max <= 1:
        p.error("require 1 <= k < 90 and 0 < eta-max <= 1 for nonnegative edge weights")
    if not 0 <= args.seed <= 2**32 - args.repeats:
        p.error("use a nonnegative seed with seed + repeats <= 2**32")
    if not (0 < args.lr < np.inf and 0 <= args.gate_lambda < np.inf):
        p.error("require finite lr > 0 and gate-lambda >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Select --device cpu.")
    if args.out.exists():
        p.error("output path already exists. Choose a new run directory.")
    return args


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    cohort = load_data(args.data)
    ids, labels = cohort.ids, cohort.labels
    plan = list(splits(labels, args.repeats, args.seed))
    graphs = Graphs.build(cohort.features, args.k)
    del cohort
    model_args = dict(n_rois=90, hidden_dim=args.hidden_dim, groups=args.groups, eta_max=args.eta_max)
    out = args.out
    (out / "checkpoints").mkdir(parents=True, exist_ok=False)
    settings = {k: v for k, v in vars(args).items() if k not in ("data", "out")}
    settings.update(
        participants=len(ids), folds=5, python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
    )
    write_json(out / "config.json", settings)

    results = []
    with (
        (out / "folds.csv").open("w", newline="", encoding="utf-8") as fold_file,
        (out / "predictions.csv").open("w", newline="", encoding="utf-8") as pred_file,
    ):
        folds, predictions = csv.writer(fold_file), csv.writer(pred_file)
        predictions.writerow(["repeat", "fold", "id", "label", "p_mdd", "prediction"])
        for index, split in enumerate(plan):
            # Reinitialize all parameters, optimizer state and shuffle order for each fold.
            seed = args.seed + index
            torch.manual_seed(seed)
            model = IIDGCN(**model_args).to(args.device)
            name = f"r{split.repeat:02d}_f{split.fold:02d}"
            print(f"[{index + 1}/{len(plan)}] {name} training", flush=True)
            epoch, val_acc = fit(
                model, graphs, labels, split.train, split.validation,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                gate_lambda=args.gate_lambda, seed=seed,
            )
            torch.save(
                {
                    "model_args": model_args, "k": args.k,
                    "epoch": epoch, "state_dict": model.state_dict(),
                },
                out / "checkpoints" / f"{name}.pt",
            )

            # The held-out fold is scored once, after restoring the selected epoch.
            test = split.test
            scores = probabilities(model, graphs, test, args.batch_size)
            result = metrics(labels[test], scores)
            if not results:
                folds.writerow([
                    "repeat", "fold", "n_train", "n_val", "n_test",
                    "best_epoch", "val_ACC", *result,
                ])
            results.append(result)
            folds.writerow([
                split.repeat, split.fold, len(split.train), len(split.validation),
                len(test), epoch, 100 * val_acc, *result.values(),
            ])
            predictions.writerows(
                (split.repeat, split.fold, ids[i], labels[i], float(p), int(p > 0.5))
                for i, p in zip(test, scores)
            )
            fold_file.flush()
            pred_file.flush()
            print(
                f"  epoch {epoch}, validation ACC {100 * val_acc:.2f}%, "
                f"test ACC {result['ACC']:.2f}%, AUC {result['AUC']:.2f}%",
                flush=True,
            )

    summary = {}
    for metric in results[0]:
        values = [r[metric] for r in results]
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
        summary[metric] = {"mean": mean, "sd": sd}
        print(f"{metric} {mean:.2f} +/- {sd:.2f} %")
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()

