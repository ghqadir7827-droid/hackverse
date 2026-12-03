"""
Deduplication and Duplicate Clustering Module.
Fulfills Step 4 and Section 16 (Duplicate Job Detection).
"""

from typing import List, Dict, Any, Set, Tuple
import numpy as np


class Deduplicator:
    """Detects and clusters near-duplicate job listings and candidate profiles."""

    def __init__(self, jaccard_threshold: float = 0.65, embedding_threshold: float = 0.95):
        self.jaccard_threshold = jaccard_threshold
        self.embedding_threshold = embedding_threshold

    @staticmethod
    def _extract_shingles(text: str) -> Set[str]:
        words = text.lower().split()
        if not words:
            return set()
        shingles = set(words)
        for i in range(len(words) - 1):
            shingles.add(f"{words[i]} {words[i+1]}")
        return shingles

    def jaccard_similarity(self, text_a: str, text_b: str) -> float:
        shingles_a = self._extract_shingles(text_a)
        shingles_b = self._extract_shingles(text_b)
        if not shingles_a or not shingles_b:
            return 0.0
        intersection = len(shingles_a.intersection(shingles_b))
        union = len(shingles_a.union(shingles_b))
        return float(intersection / union) if union > 0 else 0.0

    def cluster_and_canonicalize(self, items: List[Dict[str, Any]], text_field: str = "summary") -> List[Dict[str, Any]]:
        """Clusters near-duplicate dictionary records and retains the richest one."""
        clusters: List[List[Dict[str, Any]]] = []

        for item in items:
            t = f"{item.get('title', '')} {item.get(text_field, '')}"
            assigned_cluster = None
            for cluster in clusters:
                rep = cluster[0]
                rep_t = f"{rep.get('title', '')} {rep.get(text_field, '')}"
                if self.jaccard_similarity(t, rep_t) >= self.jaccard_threshold:
                    assigned_cluster = cluster
                    break

            if assigned_cluster is not None:
                assigned_cluster.append(item)
            else:
                clusters.append([item])

        canonicals = []
        for cluster in clusters:
            # Pick richest record: longest text + largest skill count
            def score_richness(x):
                skills_len = len(x.get("required_skills", []) or x.get("skills", []))
                text_len = len(str(x.get(text_field, "")))
                return skills_len * 50 + text_len

            sorted_cluster = sorted(cluster, key=score_richness, reverse=True)
            chosen = sorted_cluster[0].copy()
            chosen["cluster_size"] = len(cluster)
            canonicals.append(chosen)

        return canonicals
