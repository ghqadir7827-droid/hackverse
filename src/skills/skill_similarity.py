"""
Skill Similarity and Gap Analysis Engine.
Fulfills Step 5 and Section 8 (Skill Normalization).
Computes exact matches, ontological partial matches, missing skill gaps, and alignment scores.
"""

from typing import List, Dict, Any, Optional
from src.skills.normalizer import SkillNormalizer
from src.skills.ontology_mapper import OntologyMapper


class SkillSimilarityAnalyzer:
    """Calculates skill alignment, partial domain transferability, and missing requirements."""

    def __init__(
        self,
        normalizer: Optional[SkillNormalizer] = None,
        ontology_mapper: Optional[OntologyMapper] = None,
    ):
        self.normalizer = normalizer or SkillNormalizer()
        self.ontology_mapper = ontology_mapper or OntologyMapper()

    def compare_skills(
        self, candidate_skills: List[str], required_skills: List[str]
    ) -> Dict[str, Any]:
        cand_records = self.normalizer.normalize_list(candidate_skills)
        req_records = self.normalizer.normalize_list(required_skills)

        cand_map = {r["canonical_skill"].lower(): r["canonical_skill"] for r in cand_records}
        req_map = {r["canonical_skill"].lower(): r["canonical_skill"] for r in req_records}

        exact_matches = []
        partial_matches = []
        missing_skills = []

        for req_lower, req_canonical in req_map.items():
            if req_lower in cand_map:
                exact_matches.append(req_canonical)
            else:
                missing_skills.append(req_canonical)
                # Check ontological overlap
                related = self.ontology_mapper.get_related_skills(req_canonical)
                overlap = [cand_map[r.lower()] for r in related if r.lower() in cand_map]
                if overlap:
                    partial_matches.append({
                        "required": req_canonical,
                        "candidate_related": overlap,
                    })

        total_req = max(1, len(req_map))
        # Exact matches get 1.0 weight, partial domain alignments get 0.5 weight
        score = (len(exact_matches) * 1.0 + len(partial_matches) * 0.5) / total_req
        return {
            "score": round(score, 3),
            "matched_skills": exact_matches,
            "partial_matches": partial_matches,
            "missing_skills": missing_skills,
            "total_required": len(req_map),
            "total_candidate": len(cand_map),
        }

    def analyze(
        self,
        candidate_skills: List[str],
        job_required_skills: List[str],
        job_preferred_skills: Optional[List[str]] = None,
        experience_years: Optional[float] = None,
        job_required_years: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Unified analysis interface computing skill score, partial relatives, and missing gaps."""
        all_job_skills = list(job_required_skills)
        if job_preferred_skills:
            all_job_skills.extend(job_preferred_skills)

        comp = self.compare_skills(candidate_skills, job_required_skills)
        return {
            "skill_score": comp["score"],
            "matched_skills": comp["matched_skills"],
            "partial_skills": comp["partial_matches"],
            "missing_skills": comp["missing_skills"],
            "total_required": comp["total_required"],
            "total_candidate": comp["total_candidate"],
        }

