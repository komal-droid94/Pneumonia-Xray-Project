"""Class-imbalance handling.

This dataset has ~2.9 PNEUMONIA images per NORMAL image. Left alone, a model can score
high accuracy by over-predicting the majority class, and in real deployments the
"rare" class flips (most screened patients are healthy). Three strategies are
implemented and selectable with  --imbalance  in train.py:

1. weighted  : CrossEntropy with class weights inversely proportional to frequency,
               so each class contributes equally to the loss.        (default)
2. focal     : Focal loss (Lin et al., 2017) — additionally down-weights easy,
               confidently-correct examples so training focuses on hard cases.
3. oversample: WeightedRandomSampler draws minority-class images more often so each
               batch is roughly balanced (implemented in train.py).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(labels, num_classes: int = 2) -> torch.Tensor:
    """w_c = N / (K * n_c)  — the 'balanced' scheme used by scikit-learn."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma

    def forward(self, logits, target):
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def make_criterion(strategy: str, train_labels) -> nn.Module:
    weights = compute_class_weights(train_labels)
    if strategy == "weighted":
        return nn.CrossEntropyLoss(weight=weights)
    if strategy == "focal":
        return FocalLoss(alpha=weights, gamma=2.0)
    # "oversample" balances via the sampler, "none" is the unweighted baseline
    return nn.CrossEntropyLoss()
