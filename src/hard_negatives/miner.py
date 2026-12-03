"""
Hard Negative Mining Engine.
Fulfills Step 13: Iterative hard-negative mining loop using vector similarity
to discover false-positive / boundary-case jobs that fool the initial encoder.
"""

from typing import List, Dict, Set, Tuple
import numpy as np
from src.data.schema import CandidateProfile, JobPosting, MatchingPair
from src.embeddings.encoder import TransformerBiEncoder
from src.skills.skill_similarity import SkillSimilarityAnalyzer


class HardNegativeMiner:
    """
    Identifies semantically confusing jobs that have high vector similarity
    with a candidate profile but distinct role requirements or skill mismatches.
    """

    def __init__(
        self,
        encoder: TransformerBiEncoder,
        similarity_analyzer: SkillSimilarityAnalyzer,
        top_k: int = 15,
        sim_threshold: float = 0.65,
    ):
        self.encoder = encoder
        self.similarity_analyzer = similarity_analyzer
        self.top_k = top_k
        self.sim_threshold = sim_threshold

    def mine_hard_negatives(
        self,
        candidates: List[CandidateProfile],
        jobs: List[JobPosting],
        positive_pairs: List[MatchingPair],
    ) -> List[MatchingPair]:
        """
        Mines hard negatives strictly from training candidates and training jobs.
        Prevents test-set leakage by accepting only pre-partitioned training pools.
        """
        # Build lookup of known positive job IDs per candidate
        known_positives: Dict[str, Set[str]] = {}
        for p in positive_pairs:
            if p.label >= 0.60:
                known_positives.setdefault(p.resume_id, set()).add(p.job_id)

        # Pre-encode all training jobs
        job_texts = [j.to_normalized_text() for j in jobs]
        job_embs = self.encoder.encode(job_texts, normalize=True)

        mined_pairs: List[MatchingPair] = []

        for cand in candidates:
            cand_text = cand.to_normalized_text()
            cand_emb = self.encoder.encode([cand_text], normalize=True)[0]

            # Cosine similarity across all training jobs
            sims = np.dot(job_embs, cand_emb)
            top_indices = np.argsort(-sims)[: self.top_k]

            c_positives = known_positives.get(cand.candidate_id, set())

            for j_idx in top_indices:
                score = float(sims[j_idx])
                target_job = jobs[j_idx]

                # Skip if already a known positive
                if target_job.job_id in c_positives:
                    continue

                # Check if high semantic similarity but low skill/role alignment
                align = self.similarity_analyzer.analyze(
                    candidate_skills=cand.skills,
                    job_required_skills=target_job.required_skills,
                    job_preferred_skills=target_job.preferred_skills,
                    experience_years=cand.years_of_experience,
                    job_required_years=target_job.experience_required,
                )

                # Hard negative criteria:
                # High embedding similarity (>= 0.60) but skill alignment is poor (< 0.45)
                # or missing critical core skills
                if score >= self.sim_threshold and (align["skill_score"] < 0.45 or len(align["missing_skills"]) >= 2):
                    pair_id = f"hn_{cand.candidate_id}_{target_job.job_id}"
                    mined_pairs.append(
                        MatchingPair(
                            pair_id=pair_id,
                            resume_id=cand.candidate_id,
                            job_id=target_job.job_id,
                            label=0.25,  # Low target relevance
                            confidence=0.85,  # High confidence that this is an adversarial negative
                            label_source="hard_negative",
                            candidate=cand,
                            job=target_job,
                            fit_class="REACH_FIT" if align["skill_score"] > 0.2 else "POOR_FIT",
                            candidate_text=cand_text,
                            job_text=target_job.to_normalized_text(),
                        )
                    )

        print(f"[HardNegativeMiner] Mined {len(mined_pairs)} adversarial hard-negative pairs.")
        return mined_pairs
