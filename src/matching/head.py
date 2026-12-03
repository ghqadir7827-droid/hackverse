"""
Neural Matching Head with Multimodal Feature Fusion.
Fulfills Step 14:
Fuses:
1. Candidate Embedding (u)
2. Job Embedding (v)
3. Absolute Difference (|u - v|)
4. Element-wise Product (u * v)
5. Cosine Similarity (cos(u, v))
6. Grounded Skill Alignment Score
7. Experience Alignment Score
8. Role Alignment Score
9. Critical Missing Skills Penalty
into an MLP producing an uncalibrated match probability in [0, 1].
"""

from typing import List, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralMatchingHead(nn.Module):
    """Deep Feature Fusion MLP Matching Head."""

    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.embedding_dim = embedding_dim
        # 4 * embedding_dim (u, v, |u - v|, u * v) + 5 structured scalars = 4*D + 5
        self.input_dim = 4 * embedding_dim + 5

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        structured_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        u: (batch_size, embedding_dim)
        v: (batch_size, embedding_dim)
        structured_features: (batch_size, 5) containing:
          [cos_sim, skill_score, exp_score, role_sim, missing_penalty]
        """
        abs_diff = torch.abs(u - v)
        elem_prod = u * v

        fused = torch.cat([u, v, abs_diff, elem_prod, structured_features], dim=1)
        # Clamped output prevents gradient saturation at exact 0.0 or 1.0
        return torch.clamp(self.net(fused).squeeze(-1), 1e-7, 1.0 - 1e-7)

    @staticmethod
    def extract_structured_features(
        u: np.ndarray,
        v: np.ndarray,
        skill_align: Dict[str, Any],
        cand_exp_years: float,
        job_req_years: float,
        cand_roles: List[str],
        job_title: str,
    ) -> np.ndarray:
        """
        Constructs the 5 scalar features with smooth continuous dynamics:
        1. Cosine similarity
        2. Ontological Skill score
        3. Smooth continuous Experience ratio
        4. Smooth continuous Role title alignment
        5. Smooth Missing skill penalty
        """
        # 1. Cosine similarity
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)
        cos_sim = float(np.dot(u, v) / (norm_u * norm_v + 1e-8))
        cos_sim = max(-1.0, min(1.0, cos_sim))

        # 2. Skill score from ontology
        skill_score = float(skill_align.get("skill_score", 0.0))

        # 3. Smooth continuous Experience alignment (tanh saturation curve)
        if job_req_years <= 0:
            exp_score = 1.0
        else:
            ratio = cand_exp_years / max(0.5, job_req_years)
            exp_score = float(np.tanh(1.25 * ratio))

        # 4. Smooth continuous Role alignment (Jaccard token overlap + substring)
        job_title_lower = job_title.lower()
        role_sim = 0.2
        tokens_j = set(job_title_lower.split())
        for r in cand_roles:
            r_lower = r.lower()
            if r_lower in job_title_lower or job_title_lower in r_lower:
                role_sim = 1.0
                break
            tokens_c = set(r_lower.split())
            union = len(tokens_c.union(tokens_j))
            if union > 0:
                jaccard = len(tokens_c.intersection(tokens_j)) / union
                role_sim = max(role_sim, 0.2 + 0.8 * jaccard)

        # 5. Smooth continuous Missing critical skills penalty
        missing_count = len(skill_align.get("missing_skills", []))
        total_req = max(1, len(skill_align.get("matched_skills", [])) + missing_count)
        missing_ratio = missing_count / total_req
        missing_penalty = float(1.0 - np.exp(-1.5 * missing_ratio))

        return np.array([cos_sim, skill_score, exp_score, role_sim, missing_penalty], dtype=np.float32)
