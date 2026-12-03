"""
Baseline Matching Models:
1. Baseline 1: Skill Overlap (Jaccard / Soft-Recall)
2. Baseline 2: TF-IDF Cosine Similarity
3. Baseline 3: Okapi BM25
4. Baseline 4: Pretrained Sentence Transformer (Zero-shot Cosine)
Fulfills Step 10.
"""

from typing import List, Dict, Any, Optional
import math
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SkillOverlapBaseline:
    """Baseline 1: Jaccard and asymmetric recall of extracted/stated skills."""

    def __init__(self, mode: str = "jaccard"):
        self.mode = mode

    def score(self, candidate_skills: List[str], job_skills: List[str]) -> float:
        c_set = set(s.strip().lower() for s in candidate_skills if s.strip())
        j_set = set(s.strip().lower() for s in job_skills if s.strip())

        if not j_set:
            return 0.5  # Neutral if no required skills specified
        if not c_set:
            return 0.0

        intersection = c_set.intersection(j_set)
        if self.mode == "jaccard":
            union = c_set.union(j_set)
            return len(intersection) / len(union) if union else 0.0
        elif self.mode == "recall":
            return len(intersection) / len(j_set)
        else:
            # F1 harmonic mean
            prec = len(intersection) / len(c_set)
            rec = len(intersection) / len(j_set)
            return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


class TfidfCosineBaseline:
    """Baseline 2: Term Frequency - Inverse Document Frequency Cosine Similarity."""

    def __init__(self, max_features: int = 5000, stop_words: str = "english"):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words=stop_words,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[\w\+\#\.\-]+\b",
        )
        self.is_fit = False

    def fit(self, corpus: List[str]):
        if corpus:
            self.vectorizer.fit(corpus)
            self.is_fit = True
        return self

    def score(self, candidate_text: str, job_text: str) -> float:
        if not self.is_fit:
            # Fit on the pair dynamically if corpus wasn't pre-fit
            self.vectorizer.fit([candidate_text, job_text])
            self.is_fit = True

        vecs = self.vectorizer.transform([candidate_text, job_text])
        sim = cosine_similarity(vecs[0:1], vecs[1:2])[0][0]
        return float(max(0.0, min(1.0, sim)))


class BM25Baseline:
    """Baseline 3: Okapi BM25 Ranking with k1=1.5, b=0.75."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[List[str]] = []
        self.doc_len: List[int] = []
        self.avg_dl: float = 0.0
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[\w\+\#\.\-]+", text.lower())

    def fit(self, corpus_texts: List[str]):
        self.corpus = [self._tokenize(t) for t in corpus_texts]
        self.n_docs = len(self.corpus)
        if self.n_docs == 0:
            return self

        self.doc_len = [len(doc) for doc in self.corpus]
        self.avg_dl = sum(self.doc_len) / max(1, self.n_docs)

        self.df = {}
        for doc in self.corpus:
            unique_words = set(doc)
            for w in unique_words:
                self.df[w] = self.df.get(w, 0) + 1

        self.idf = {}
        for w, freq in self.df.items():
            # Standard Robertson-Spärck Jones IDF
            self.idf[w] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        return self

    def score(self, query_text: str, doc_text: str) -> float:
        """Compute BM25 score of doc against query, scaled to [0, 1] range."""
        q_tokens = self._tokenize(query_text)
        d_tokens = self._tokenize(doc_text)
        d_len = len(d_tokens)

        if not q_tokens or not d_tokens:
            return 0.0

        # Term counts in document
        tf_counts: Dict[str, int] = {}
        for t in d_tokens:
            tf_counts[t] = tf_counts.get(t, 0) + 1

        raw_score = 0.0
        avg_dl = self.avg_dl if self.avg_dl > 0 else float(d_len)
        denom_norm = self.k1 * (1.0 - self.b + self.b * (d_len / avg_dl))

        for q in set(q_tokens):
            if q not in tf_counts:
                continue
            tf = tf_counts[q]
            # IDF lookup or fallback for unseen words
            idf_val = self.idf.get(q, math.log(2.0))
            num = tf * (self.k1 + 1.0)
            denom = tf + denom_norm
            raw_score += idf_val * (num / denom)

        # Scale raw score smoothly to [0, 1] via sigmoid-like transformation
        scaled = 1.0 / (1.0 + math.exp(-0.25 * raw_score + 1.5))
        return float(max(0.0, min(1.0, scaled)))


class PretrainedSBERTBaseline:
    """Baseline 4: Zero-shot Cosine Similarity with Pretrained SentenceTransformer."""

    def __init__(self, encoder):
        self.encoder = encoder

    def score(self, candidate_text: str, job_text: str) -> float:
        embs = self.encoder.encode([candidate_text, job_text], normalize=True)
        # Cosine similarity of normalized unit vectors is dot product
        cos_sim = float(np.dot(embs[0], embs[1]))
        # Bound to [0, 1]
        return float(max(0.0, min(1.0, (cos_sim + 1.0) / 2.0 if cos_sim < 0 else cos_sim)))
