"""Training, validation and prediction for one split of the cohort."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import Tensor

from .graphs import topk_adjacency
from .model import IIDGCN, objective


@dataclass(frozen=True)
class Split:
    repeat: int
    fold: int
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def splits(labels: np.ndarray, repeats: int, seed: int) -> Iterator[Split]:
    """Rotate the test and validation folds within each stratified partition."""
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected a vector of binary labels")
    if min(np.count_nonzero(labels == c) for c in (0, 1)) < 5:
        raise ValueError("Five-fold evaluation requires at least five participants per class")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for rep in range(repeats):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + rep)
        folds = [idx for _, idx in cv.split(np.zeros(len(labels)), labels)]
        for i, test in enumerate(folds):
            val = (i + 1) % 5
            train = np.concatenate([a for j, a in enumerate(folds) if j not in (i, val)])
            yield Split(rep + 1, i + 1, train, folds[val], test)


@dataclass(frozen=True)
class Graphs:
    features: Tensor
    adjacency: Tensor

    @classmethod
    def build(cls, features: np.ndarray, k: int) -> "Graphs":
        # Select neighbors before rounding PED values to model precision.
        adjacency = torch.from_numpy(topk_adjacency(features, k)).float()
        return cls(torch.from_numpy(features).float(), adjacency)

    def batch(self, rows: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
        return self.features[rows].to(device), self.adjacency[rows].to(device)


@torch.inference_mode()
def probabilities(model: IIDGCN, graphs: Graphs, rows: np.ndarray, batch_size: int) -> np.ndarray:
    """P(MDD) in the requested row order. No labels are needed for inference."""
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for batch in torch.as_tensor(rows, dtype=torch.long).split(batch_size):
        logits = model(*graphs.batch(batch, device)).logits
        outputs.append(logits.double().softmax(dim=1)[:, 1].cpu())
    scores = torch.cat(outputs).numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite class probabilities")
    return scores


def fit(
    model: IIDGCN,
    graphs: Graphs,
    labels: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    gate_lambda: float,
    seed: int,
) -> tuple[int, float]:
    """Restore the epoch with highest validation accuracy, favoring the first tie."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    targets = torch.from_numpy(labels)
    best_accuracy = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(train))
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            output = model(*graphs.batch(batch, device))
            loss = objective(output, targets[batch].to(device), gate_lambda)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()

        scores = probabilities(model, graphs, validation, batch_size)
        accuracy = float(np.mean((scores > 0.5) == labels[validation]))
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = {
                key: value.detach().to("cpu", copy=True)
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise ValueError("epochs must be positive")
    model.load_state_dict(best_state)
    return best_epoch, best_accuracy


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Report percentages with MDD as class 1 and HC as class 0."""
    predicted = scores > 0.5
    positive = labels == 1
    tp = int(np.sum(predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    if not (tp + fn) or not (tn + fp):
        raise ValueError("Both classes are required in a test fold")
    return {
        "ACC": 100 * (tp + tn) / len(labels),
        "F1": 100 * 2 * tp / (2 * tp + fp + fn),
        "SEN": 100 * tp / (tp + fn),
        "SPE": 100 * tn / (tn + fp),
        "AUC": 100 * float(roc_auc_score(labels, scores)),
    }

