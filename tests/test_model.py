import math
import unittest

import torch

from iidgcn.model import (
    ClassifierOutput,
    GraphEncoder,
    HierarchicalReadout,
    IIDGCN,
    MutualCrossAttention,
    ResidualEdgeGate,
    normalize_adjacency,
    objective,
)


class ClassifierTests(unittest.TestCase):
    def test_gate_penalty_includes_pruned_edges_in_both_directions(self):
        gate = ResidualEdgeGate(3, eta_max=0.5)
        features = torch.tensor([[0.0, 1, 2], [1, 0, 0], [2, 0, 0]]).repeat(2, 3, 1, 1)
        adjacency = features * (features > 1)
        adjusted, penalty = gate(features, adjacency)
        torch.testing.assert_close(adjusted, adjacency)
        expected = (torch.sigmoid(torch.tensor([1.0, 2.0])) - 0.5).square().sum()
        torch.testing.assert_close(penalty, 2 * 3 * 2 * expected)
        penalty.backward()
        self.assertTrue(torch.all(gate.offsets.grad[:, 0] > 0))

        with torch.no_grad():
            gate.offsets[0, 1] = -1
            gate.rho[0] = math.atanh(0.5)
        adjusted, _ = gate(features, adjacency)
        expected = adjacency.clone()
        expected[:, 0] *= 1 + 0.25 * (2 * torch.sigmoid(torch.tensor(1.0)) - 1)
        torch.testing.assert_close(adjusted, expected)

    def test_two_graph_layers_use_normalized_edges_and_full_profiles(self):
        adjacency = torch.tensor([[0.0, 3, 0], [3, 0, 0], [0, 0, 0]])
        normalized = normalize_adjacency(adjacency)
        expected = torch.tensor([[0.25, 0.75, 0], [0.75, 0.25, 0], [0, 0, 1]])
        torch.testing.assert_close(normalized, expected)
        features = torch.tensor([[0.0, 3, 1], [3, 0, 2], [1, 2, 0]])
        encoder = GraphEncoder(3, 3)
        with torch.no_grad():
            for layer in [encoder.project, *encoder.layers]:
                layer.weight.copy_(torch.eye(3))
        torch.testing.assert_close(encoder(features, normalized), expected @ expected @ features)

    def test_cross_messages_use_original_sources_and_row_softmax(self):
        module = MutualCrossAttention(2)
        with torch.no_grad():
            for projection in module.qkv:
                projection.weight.copy_(torch.eye(2).repeat(3, 1))
        channels = [torch.tensor([[[1.0, i], [i, -1.0]]]) for i in (0, 1, 2)]
        results = module(channels)
        for i, query in enumerate(channels):
            expected = query.clone()
            for j, source in enumerate(channels):
                if j != i:
                    weights = torch.softmax(query @ source.transpose(1, 2) / math.sqrt(2), -1)
                    expected += weights @ source
            torch.testing.assert_close(results[i], expected)

    def test_uniform_attention_uses_group_sums(self):
        module = HierarchicalReadout(dim=2, groups=2)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
        h = torch.tensor([[[1.0, 0], [1, 2], [4, 1]]])
        # Uniform region and channel scores. Each group receives half the total.
        result = module([h, 2 * h, 3 * h])
        expected = torch.tensor([[2.0, 1, 4, 2, 2, 1, 3, 1.5, 3, 1.5]])
        torch.testing.assert_close(result, 2 * expected)

    def test_summed_objective(self):
        output = ClassifierOutput(torch.zeros(2, 2), torch.tensor(3.0))
        loss = objective(output, torch.tensor([0, 1]))
        self.assertAlmostEqual(loss.item(), 2 * math.log(2) + 0.003, places=6)

    def test_paper_dimensions_and_backpropagation(self):
        model = IIDGCN()
        upper = torch.rand(2, 3, 90, 90).triu(1)
        features = upper + upper.transpose(-1, -2)
        output = model(features, features * (features > 0.7))
        self.assertEqual(output.logits.shape, (2, 2))
        self.assertEqual(model.classifier.in_features, 512)
        objective(output, torch.tensor([1, 0])).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)


if __name__ == "__main__":
    unittest.main()

