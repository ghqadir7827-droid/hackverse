"""
Two-Stage Retrieval & Personalized Neural Reranker.
Fulfills Step 19 (Reranking) and Step 25 (Personalized Job Feed).
Stage A: FAISS Dense Vector Retrieval (Top 100)
Stage B: Deep Neural Matching Head + Ontological Skill Fusion Reranking
Stage C: Deduplication, Seen Filtering, and Diversity Constraints -> Top 20
"""

from typing import List, Dict, Any, Optional, Set
import numpy as np
import torch

from src.data.schema import CandidateProfile, JobPosting
from src.embeddings.encoder import TransformerBiEncoder
from src.retrieval.vector_store import FaissVectorStore
from src.matching.head import NeuralMatchingHead
from src.matching.calibrator import MatchScoreCalibrator
from src.matching.classifier import FitClassifier
from src.matching.explainer import MatchExplainer
from src.skills.skill_similarity import SkillSimilarityAnalyzer


class TwoStageNeuralReranker:
    """
    Two-Stage Retrieval and Reranking Pipeline.
    Combines millisecond vector search recall with precise multimodal neural ranking.
    """

    def __init__(
        self,
        encoder: TransformerBiEncoder,
        vector_store: FaissVectorStore,
        matching_head: NeuralMatchingHead,
        calibrator: MatchScoreCalibrator,
        classifier: FitClassifier,
        explainer: MatchExplainer,
        similarity_analyzer: SkillSimilarityAnalyzer,
    ):
        self.encoder = encoder
        self.vector_store = vector_store
        self.matching_head = matching_head
        self.calibrator = calibrator
        self.classifier = classifier
        self.explainer = explainer
        self.similarity_analyzer = similarity_analyzer

    def rank_jobs_for_candidate(
        self,
        candidate: CandidateProfile,
        stage_a_top_k: int = 50,
        final_top_k: int = 20,
        seen_job_ids: Optional[Set[str]] = None,
        max_per_company: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Executes Stage A retrieval -> Stage B neural fusion reranking -> Stage C diversity filtering.
        """
        seen_job_ids = seen_job_ids or set()

        # 1. Encode candidate profile
        cand_text = candidate.to_normalized_text()
        cand_emb = self.encoder.encode([cand_text], normalize=True)[0]

        # 2. Stage A: Vector retrieval from FAISS
        retrieved_pairs = self.vector_store.search(cand_emb, top_k=stage_a_top_k)
        if not retrieved_pairs:
            return []

        # 3. Stage B: Neural matching head reranking
        scored_recommendations: List[Dict[str, Any]] = []

        cand_u = torch.tensor(cand_emb, dtype=torch.float32).unsqueeze(0)

        for job, cos_sim in retrieved_pairs:
            if job.job_id in seen_job_ids:
                continue

            # Skill alignment via ESCO / O*NET ontology
            skill_align = self.similarity_analyzer.analyze(
                candidate_skills=candidate.skills,
                job_required_skills=job.required_skills,
                job_preferred_skills=job.preferred_skills,
                experience_years=candidate.years_of_experience,
                job_required_years=job.experience_required,
            )

            job_text = job.to_normalized_text()
            job_emb = self.encoder.encode([job_text], normalize=True)[0]
            job_v = torch.tensor(job_emb, dtype=torch.float32).unsqueeze(0)

            # Extract structured features
            struct_feat = NeuralMatchingHead.extract_structured_features(
                u=cand_emb,
                v=job_emb,
                skill_align=skill_align,
                cand_exp_years=candidate.years_of_experience,
                job_req_years=job.experience_required,
                cand_roles=candidate.target_roles or candidate.job_titles,
                job_title=job.title,
            )
            struct_tensor = torch.tensor(struct_feat, dtype=torch.float32).unsqueeze(0)

            # Forward pass through Neural Matching Head
            with torch.no_grad():
                self.matching_head.eval()
                raw_prob = float(self.matching_head(cand_u, job_v, struct_tensor).item())

            # Calibrate to 0-100 Match Score
            calib_res = self.calibrator.score_and_confidence(raw_prob)
            match_score = calib_res["match_score"]
            confidence = calib_res["confidence"]

            # Fit Classification
            fit_res = self.classifier.classify(match_score)
            fit_class = fit_res["fit_class"]

            # Grounded Explanation
            explanation = self.explainer.explain(
                match_score=match_score,
                fit_class=fit_class,
                skill_analysis=skill_align,
                cand_exp_years=candidate.years_of_experience,
                job_req_years=job.experience_required,
                cand_roles=candidate.target_roles or candidate.job_titles,
                job_title=job.title,
                role_sim=float(struct_feat[3]),
            )

            scored_recommendations.append({
                "job_id": job.job_id,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "industry": job.industry,
                "summary": job.summary,
                "required_skills": job.required_skills,
                "preferred_skills": job.preferred_skills,
                "experience_required": job.experience_required,
                "match_score": match_score,
                "fit_class": fit_class,
                "confidence": confidence,
                "calibrated_probability": calib_res["calibrated_prob"],
                "raw_probability": raw_prob,
                "vector_cosine_similarity": round(float(cos_sim), 4),
                "matched_skills": explanation["matched_skills_raw"],
                "missing_skills": explanation["missing_skills_raw"],
                "experience_alignment": explanation["experience_level"],
                "role_alignment": explanation["role_level"],
                "explanation": explanation["narrative"],
                "detailed_breakdown": explanation,
            })

        # 4. Stage C: Rank by neural match score descending
        scored_recommendations.sort(key=lambda x: x["match_score"], reverse=True)

        # Apply diversity constraint: limit results from same company
        final_feed: List[Dict[str, Any]] = []
        company_counts: Dict[str, int] = {}

        for rec in scored_recommendations:
            comp = rec["company"]
            cnt = company_counts.get(comp, 0)
            if cnt < max_per_company:
                company_counts[comp] = cnt + 1
                final_feed.append(rec)
            if len(final_feed) >= final_top_k:
                break

        return final_feed
