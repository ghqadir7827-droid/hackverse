"""
Training Objectives and Loss Formulations.
Fulfills Step 12 (Multiple Negatives Ranking Loss / Contrastive Learning)
and Step 14 (Neural Matching Head loss with confidence weighting).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultipleNegativesRankingLoss(nn.Module):
    """
    Primary bi-encoder objective (Step 12).
    Computes cross-entropy over dot-product similarities scaled by temperature.
    In a batch of (u_i, v_i), (u_i, v_j) for j != i acts as in-batch negative.
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, anchor_embeddings: torch.Tensor, positive_embeddings: torch.Tensor) -> torch.Tensor:
        # Cosine similarity matrix: (B, B)
        norm_anchors = F.normalize(anchor_embeddings, p=2, dim=1)
        norm_positives = F.normalize(positive_embeddings, p=2, dim=1)
        sim_matrix = torch.matmul(norm_anchors, norm_positives.T) / self.temperature

        labels = torch.arange(anchor_embeddings.size(0), device=anchor_embeddings.device)
        return self.cross_entropy(sim_matrix, labels)


class ContrastivePairLoss(nn.Module):
    """Margin-based contrastive pair loss."""

    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # target: 1 for positive, 0 for negative
        cos_sim = F.cosine_similarity(emb1, emb2)
        pos_loss = target * (1.0 - cos_sim).pow(2)
        neg_loss = (1.0 - target) * F.relu(cos_sim - self.margin).pow(2)
        return torch.mean(pos_loss + neg_loss)


class ConfidenceWeightedBCELoss(nn.Module):
    """
    Confidence-weighted binary cross entropy for matching head training.
    Accommodates weak supervision and synthetic confidence weights (Step 8 & 14).
    """

    def __init__(self, label_smoothing: float = 0.05):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # Smooth targets
        smooth_targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        clamped_preds = torch.clamp(logits, 1e-7, 1.0 - 1e-7)
        bce = F.binary_cross_entropy(clamped_preds, smooth_targets, reduction="none")
        weighted_loss = bce * weights
        return torch.mean(weighted_loss)
