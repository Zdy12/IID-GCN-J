"""Apply one validation-selected IID-GCN checkpoint to new participants."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from iidgcn.data import load_data
from iidgcn.engine import Graphs, probabilities
from iidgcn.model import IIDGCN


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu.")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = IIDGCN(**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    model.to(args.device)
    cohort = load_data(args.data, require_labels=False)
    graphs = Graphs.build(cohort.features, saved["k"])
    scores = probabilities(model, graphs, np.arange(len(cohort.ids)), args.batch_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "p_mdd", "prediction"])
        writer.writerows((i, float(p), int(p > 0.5)) for i, p in zip(cohort.ids, scores))


if __name__ == "__main__":
    main()

