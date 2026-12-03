"""
Evaluation Metrics Suite.
Fulfills Step 20:
- Retrieval: Recall@5, Recall@10, MRR, NDCG@5, NDCG@10
- Classification: Precision, Recall, Macro-F1, ROC-AUC
- Calibration: Brier Score, Expected Calibration Error (ECE)
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def evaluate_retrieval(
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    ground_truth_doc_indices: List[int],
    k_values: List[int] = [5, 10],
) -> Dict[str, float]:
    """
    Computes Recall@5, Recall@10, MRR, NDCG@5, NDCG@10 on dense embedding matrices.
    """
    sim_matrix = np.dot(query_embeddings, doc_embeddings.T)
    n_queries = len(ground_truth_doc_indices)

    recalls = {k: 0.0 for k in k_values}
    rr_sum = 0.0
    ndcg_sum = {k: 0.0 for k in k_values}

    for i, target_idx in enumerate(ground_truth_doc_indices):
        ranked = np.argsort(-sim_matrix[i])
        rank_pos = np.where(ranked == target_idx)[0]

        if len(rank_pos) > 0:
            rank = rank_pos[0] + 1
            rr_sum += 1.0 / rank

            for k in k_values:
                if rank <= k:
                    recalls[k] += 1.0
                    ndcg_sum[k] += 1.0 / np.log2(rank + 1)

    return {
        "MRR": round(rr_sum / max(1, n_queries), 4),
        "Recall@5": round(recalls[5] / max(1, n_queries), 4),
        "Recall@10": round(recalls[10] / max(1, n_queries), 4),
        "NDCG@5": round(ndcg_sum[5] / max(1, n_queries), 4),
        "NDCG@10": round(ndcg_sum[10] / max(1, n_queries), 4),
    }


def evaluate_classification(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """
    Computes Precision, Recall, F1, and ROC-AUC.
    """
    bin_targets = (targets >= 0.50).astype(int)
    bin_preds = (predictions >= threshold).astype(int)

    precision = float(precision_score(bin_targets, bin_preds, zero_division=0))
    recall = float(recall_score(bin_targets, bin_preds, zero_division=0))
    f1 = float(f1_score(bin_targets, bin_preds, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(bin_targets, predictions))
    except Exception:
        roc_auc = 0.5

    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4),
    }


def evaluate_calibration(
    probabilities: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Computes Brier Score and Expected Calibration Error (ECE).
    """
    probs = np.clip(probabilities.flatten(), 0.0, 1.0)
    bin_targets = (targets.flatten() >= 0.50).astype(float)

    brier = float(np.mean((probs - bin_targets) ** 2))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(probs)

    for i in range(n_bins):
        bin_mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if np.sum(bin_mask) > 0:
            bin_acc = float(np.mean(bin_targets[bin_mask]))
            bin_conf = float(np.mean(probs[bin_mask]))
            bin_weight = np.sum(bin_mask) / n_total
            ece += bin_weight * abs(bin_acc - bin_conf)

    return {
        "Brier_Score": round(brier, 4),
        "ECE": round(ece, 4),
    }
