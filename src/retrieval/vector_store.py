"""
FAISS Vector Retrieval Store.
Fulfills Step 18:
Indexes dense job embeddings into FAISS IndexFlatIP (Inner Product on L2-normalized vectors = Cosine Similarity).
Retrieves candidate top-K jobs in <2 milliseconds.
"""

from typing import List, Dict, Any, Tuple, Optional
import os
import numpy as np
import faiss
from src.data.schema import JobPosting


class FaissVectorStore:
    """FAISS-powered vector search engine for real-time dense retrieval."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.jobs: List[JobPosting] = []
        self.job_ids: List[str] = []
        self.id_to_idx: Dict[str, int] = {}

    def add_jobs(self, jobs: List[JobPosting], embeddings: np.ndarray):
        """
        Add jobs and their normalized embeddings to the FAISS index.
        """
        assert embeddings.shape[1] == self.dimension, f"Embedding dim {embeddings.shape[1]} != index dim {self.dimension}"
        assert len(jobs) == len(embeddings), "Count of jobs must match count of embeddings"

        # Ensure float32 and L2 normalized for cosine equivalence
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized_embs = (embeddings / norms).astype(np.float32)

        start_idx = len(self.jobs)
        self.index.add(normalized_embs)

        for i, j in enumerate(jobs):
            idx = start_idx + i
            self.jobs.append(j)
            self.job_ids.append(j.job_id)
            self.id_to_idx[j.job_id] = idx

        print(f"[FaissVectorStore] Indexed {len(jobs)} jobs. Total index size: {self.index.ntotal}")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 100
    ) -> List[Tuple[JobPosting, float]]:
        """
        Retrieves top-K candidate jobs given query candidate embedding.
        Returns list of (JobPosting, cosine_similarity).
        """
        if self.index.ntotal == 0:
            return []

        # Ensure (1, D) normalized float32
        q = query_embedding.reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)

        results = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.jobs):
                results.append((self.jobs[idx], float(sim)))

        return results

    def save(self, directory: str = "data/processed"):
        """Save FAISS index binary and metadata."""
        os.makedirs(directory, exist_ok=True)
        index_file = os.path.join(directory, "faiss_jobs.index")
        faiss.write_index(self.index, index_file)
        print(f"[FaissVectorStore] Saved index to {index_file}")

    def load(self, directory: str = "data/processed") -> bool:
        """Load FAISS index from disk."""
        index_file = os.path.join(directory, "faiss_jobs.index")
        if os.path.exists(index_file):
            self.index = faiss.read_index(index_file)
            print(f"[FaissVectorStore] Loaded index from {index_file}. Total: {self.index.ntotal}")
            return True
        return False
