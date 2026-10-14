"""Severity losses for controlled objective-function comparisons."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MulticlassFocalLoss(nn.Module):
    """Class-weighted multiclass focal loss with weighted-CE normalization.

    For each example this computes ``-alpha_y * (1 - p_y)**gamma * log(p_y)``.
    The batch sum is normalized by the sum of selected alpha weights, matching
    PyTorch's weighted ``CrossEntropyLoss`` reduction when ``gamma == 0``.
    Computation is promoted to float32 for stability under CUDA AMP.
    """

    def __init__(self, alpha: Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        if alpha.ndim != 1 or alpha.numel() != 3:
            raise ValueError("alpha must contain one class weight for each of 3 classes")
        if not torch.isfinite(alpha).all().item() or torch.any(alpha <= 0).item():
            raise ValueError("alpha weights must be finite and positive")
        if gamma < 0.0 or not torch.isfinite(torch.tensor(gamma)).item():
            raise ValueError("gamma must be finite and nonnegative")
        self.register_buffer("alpha", alpha.detach().to(dtype=torch.float32).clone())
        self.gamma = float(gamma)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2 or logits.shape[1] != 3:
            raise ValueError(f"Expected logits with shape [batch, 3], got {tuple(logits.shape)}")
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError("targets must have shape [batch] matching logits")
        if targets.dtype != torch.long:
            raise TypeError("targets must use torch.long class indices")
        if targets.device != logits.device or self.alpha.device != logits.device:
            raise ValueError("logits, targets, and alpha must be on the same device")

        log_probabilities = F.log_softmax(logits.float(), dim=1)
        selected_log_probability = log_probabilities.gather(1, targets[:, None]).squeeze(1)
        selected_probability = selected_log_probability.exp()
        selected_alpha = self.alpha[targets]
        focal_factor = (1.0 - selected_probability).clamp_min_(0.0).pow(self.gamma)
        weighted_loss = -selected_alpha * focal_factor * selected_log_probability
        return weighted_loss.sum() / selected_alpha.sum().clamp_min(torch.finfo(torch.float32).tiny)


def build_severity_criterion(
    loss_name: str,
    class_weights: Tensor,
    *,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create weighted CE or focal loss using training-fold class weights."""
    if loss_name == "weighted_ce":
        # Keep the established weighted CrossEntropyLoss path unchanged.
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_name == "focal":
        return MulticlassFocalLoss(alpha=class_weights, gamma=focal_gamma)
    raise ValueError("loss_name must be 'weighted_ce' or 'focal'")


__all__ = ("MulticlassFocalLoss", "build_severity_criterion")
