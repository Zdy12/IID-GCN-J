"""IID-GCN binary classifier. The channel order is redundancy, uniqueness, synergy."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ClassifierOutput(NamedTuple):
    logits: Tensor
    gate_penalty: Tensor


def objective(output: ClassifierOutput, labels: Tensor, gate_lambda: float = 1e-3) -> Tensor:
    """Both terms are sums over the batch, as in the training objective."""
    classification = F.cross_entropy(output.logits, labels, reduction="sum")
    return classification + gate_lambda * output.gate_penalty


class ResidualEdgeGate(nn.Module):
    def __init__(self, n_rois: int, eta_max: float):
        super().__init__()
        if not math.isfinite(eta_max) or eta_max <= 0:
            raise ValueError("eta_max must be finite and positive")
        self.eta_max = eta_max
        self.scale = nn.Parameter(torch.ones(3, 1, 1))
        self.rho = nn.Parameter(torch.zeros(3, 1, 1))
        # One free entry per unordered pair makes M symmetric with zero diagonal.
        rows, cols = torch.triu_indices(n_rois, n_rois, offset=1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.register_buffer("diagonal", torch.eye(n_rois, dtype=torch.bool), persistent=False)
        self.offsets = nn.Parameter(torch.zeros(3, rows.numel()))

    def forward(self, features: Tensor, adjacency: Tensor) -> tuple[Tensor, Tensor]:
        upper = self.offsets.new_zeros((3, *self.diagonal.shape))
        upper[:, self.rows, self.cols] = self.offsets
        bias = upper + upper.transpose(-1, -2)
        gate = torch.sigmoid(self.scale * features + bias)
        # The penalty includes both directions, even for edges removed by top-k.
        deviation = (gate - 0.5).masked_fill(self.diagonal, 0)
        eta = self.eta_max * self.rho.tanh()
        adjusted = adjacency * (1 + 2 * eta * deviation)
        return adjusted.masked_fill(self.diagonal, 0), deviation.square().sum()


def normalize_adjacency(adjacency: Tensor) -> Tensor:
    """Add unit self-loops and compute D^(-1/2) B D^(-1/2)."""
    identity = torch.eye(adjacency.size(-1), dtype=adjacency.dtype, device=adjacency.device)
    b = adjacency + identity
    inv = b.sum(dim=-1).rsqrt()
    return inv.unsqueeze(-1) * b * inv.unsqueeze(-2)


class GraphEncoder(nn.Module):
    def __init__(self, n_rois: int, dim: int):
        super().__init__()
        self.project = nn.Linear(n_rois, dim, bias=False)
        self.layers = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(2))

    def forward(self, features: Tensor, normalized: Tensor) -> Tensor:
        h = self.project(features)
        for layer in self.layers:
            h = F.relu(layer(normalized @ h))
        return h


class MutualCrossAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # Pack each channel's three independent projections into one matrix.
        self.qkv = nn.ModuleList(nn.Linear(dim, 3 * dim, bias=False) for _ in range(3))
        self.scale = dim ** -0.5

    def forward(self, channels: list[Tensor]) -> list[Tensor]:
        # Compute all projections before any branch receives messages.
        projections = [layer(h).chunk(3, dim=-1) for layer, h in zip(self.qkv, channels)]
        updated = []
        for target, h in enumerate(channels):
            query = projections[target][0]
            for source, (_, key, value) in enumerate(projections):
                if source != target:
                    weights = F.softmax((query @ key.transpose(-1, -2)) * self.scale, dim=-1)
                    h = h + weights @ value
            updated.append(h)
        return updated


class HierarchicalReadout(nn.Module):
    def __init__(self, dim: int, groups: int):
        super().__init__()
        self.regional = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.grouping = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, groups))
            for _ in range(3)
        )
        self.channel = nn.ModuleList(
            nn.Linear((groups + 3) * dim, dim, bias=False) for _ in range(3)
        )
        # The projections are channel-specific. The scoring vectors v_e and q are shared.
        self.region_score = nn.Linear(dim, 1, bias=False)
        self.channel_score = nn.Linear(dim, 1, bias=False)

    def forward(self, channels: list[Tensor]) -> Tensor:
        summaries, scores = [], []
        for i, h in enumerate(channels):
            alpha = F.softmax(self.region_score(self.regional[i](h).tanh()), dim=1)
            region = (alpha * h).sum(dim=1)
            membership = F.softmax(self.grouping[i](h), dim=-1)
            grouped = (membership.transpose(1, 2) @ h).flatten(start_dim=1)
            g = torch.cat((h.mean(dim=1), h.amax(dim=1), region, grouped), dim=-1)
            summaries.append(g)
            scores.append(self.channel_score(self.channel[i](g).tanh()))
        beta = F.softmax(torch.stack(scores, dim=1), dim=1)
        return (beta * torch.stack(summaries, dim=1)).sum(dim=1)


class IIDGCN(nn.Module):
    def __init__(
        self, n_rois: int = 90, hidden_dim: int = 32, groups: int = 13, eta_max: float = 1.0
    ):
        super().__init__()
        if n_rois < 2 or hidden_dim < 1 or groups < 1:
            raise ValueError("Require at least two ROIs and positive hidden_dim and groups")
        self.n_rois = n_rois
        self.gate = ResidualEdgeGate(n_rois, eta_max)
        self.encoders = nn.ModuleList(GraphEncoder(n_rois, hidden_dim) for _ in range(3))
        self.cross_attention = MutualCrossAttention(hidden_dim)
        self.readout = HierarchicalReadout(hidden_dim, groups)
        self.classifier = nn.Linear((groups + 3) * hidden_dim, 2)

    def forward(self, features: Tensor, adjacency: Tensor) -> ClassifierOutput:
        """Use full PED profiles and weighted top-k graphs, each [batch, 3, M, M]."""
        if features.ndim != 4 or features.shape[1:] != (3, self.n_rois, self.n_rois):
            raise ValueError(f"Expected features with shape [batch, 3, {self.n_rois}, {self.n_rois}]")
        if adjacency.shape != features.shape:
            raise ValueError("Adjacency and feature tensors must have the same shape")
        adjusted, penalty = self.gate(features, adjacency)
        normalized = normalize_adjacency(adjusted)
        branches = [
            encoder(features[:, i], normalized[:, i]) for i, encoder in enumerate(self.encoders)
        ]
        fused = self.readout(self.cross_attention(branches))
        return ClassifierOutput(self.classifier(fused), penalty)

