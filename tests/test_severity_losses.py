"""Unit tests for configurable severity loss functions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.training.losses import (  # noqa: E402
    MulticlassFocalLoss,
    build_severity_criterion,
)


class MulticlassFocalLossTests(unittest.TestCase):
    def test_cpu_shape_and_finite_loss(self) -> None:
        criterion = MulticlassFocalLoss(torch.tensor([1.0, 1.0, 1.0]))
        logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, -2.0]])
        targets = torch.tensor([0, 1])
        loss = criterion(logits, targets)
        self.assertEqual(tuple(loss.shape), ())
        self.assertTrue(torch.isfinite(loss).item())

    def test_balanced_synthetic_example(self) -> None:
        criterion = MulticlassFocalLoss(torch.ones(3), gamma=2.0)
        logits = torch.tensor(
            [[4.0, 0.0, -2.0], [0.0, 4.0, -2.0], [-2.0, 0.0, 4.0]]
        )
        targets = torch.tensor([0, 1, 2])
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertLess(float(loss), float(F.cross_entropy(logits, targets)))

    def test_imbalanced_synthetic_example_uses_alpha(self) -> None:
        targets = torch.tensor([0, 0, 0, 0, 1, 2])
        logits = torch.tensor(
            [
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ]
        )
        alpha = torch.tensor([0.5, 2.0, 4.0])
        unweighted = MulticlassFocalLoss(torch.ones(3), gamma=2.0)(logits, targets)
        weighted = MulticlassFocalLoss(alpha, gamma=2.0)(logits, targets)
        self.assertTrue(torch.isfinite(weighted).item())
        self.assertGreater(float(weighted), float(unweighted))

    def test_gamma_zero_matches_weighted_cross_entropy(self) -> None:
        alpha = torch.tensor([0.5, 1.25, 2.0])
        logits = torch.tensor([[1.2, -0.3, 0.1], [-0.2, 0.5, 1.1], [0.4, 0.1, -0.7]])
        targets = torch.tensor([0, 2, 1])
        focal = MulticlassFocalLoss(alpha, gamma=0.0)(logits, targets)
        weighted_ce = F.cross_entropy(logits, targets, weight=alpha)
        torch.testing.assert_close(focal, weighted_ce, rtol=1e-6, atol=1e-7)

    def test_extreme_finite_logits_have_finite_loss_and_gradients(self) -> None:
        criterion = MulticlassFocalLoss(torch.tensor([1.0, 3.0, 5.0]), gamma=2.0)
        logits = torch.tensor([[10000.0, -10000.0, 0.0], [-10000.0, 10000.0, 0.0]], requires_grad=True)
        targets = torch.tensor([2, 0])
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_weighted_ce_factory_preserves_existing_criterion(self) -> None:
        weights = torch.tensor([1.0, 2.0, 3.0])
        criterion = build_severity_criterion("weighted_ce", weights)
        self.assertIsInstance(criterion, torch.nn.CrossEntropyLoss)
        torch.testing.assert_close(criterion.weight, weights)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_amp_forward_and_backward(self) -> None:
        device = torch.device("cuda")
        criterion = MulticlassFocalLoss(torch.tensor([1.0, 2.0, 3.0])).to(device)
        logits = torch.randn(4, 3, device=device, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 1], device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            loss = criterion(logits, targets)
        self.assertEqual(loss.device.type, "cuda")
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())


if __name__ == "__main__":
    unittest.main()
