"""
Explainability Engine.
Fulfills Step 17:
Generates non-hallucinated explanations derived directly from structured feature activations,
ontology mappings, and skill gap analyses.
"""

from typing import List, Dict, Any


class MatchExplainer:
    """Produces faithful, structured explanations aligned with model internal representations."""

    def explain(
        self,
        match_score: float,
        fit_class: str,
        skill_analysis: Dict[str, Any],
        cand_exp_years: float,
        job_req_years: float,
        cand_roles: List[str],
        job_title: str,
        role_sim: float,
    ) -> Dict[str, Any]:
        """
        Builds structured breakdown:
        - Strong alignment skills (exact matches)
        - Partial alignment skills (ontological relatives)
        - Skill gaps (missing required skills)
        - Experience alignment assessment
        - Role alignment assessment
        - Summary narrative
        """
        matched_skills = skill_analysis.get("matched_skills", [])
        partial_skills = skill_analysis.get("partial_skills", [])
        missing_skills = skill_analysis.get("missing_skills", [])

        # Experience assessment
        if job_req_years <= 0:
            exp_text = "Strong (No minimum experience requirement)"
            exp_level = "Strong"
        elif cand_exp_years >= job_req_years:
            exp_text = f"Strong ({cand_exp_years} yrs candidate meets/exceeds {job_req_years} yrs required)"
            exp_level = "Strong"
        elif cand_exp_years >= job_req_years * 0.7:
            exp_text = f"Moderate ({cand_exp_years} yrs candidate vs {job_req_years} yrs required)"
            exp_level = "Moderate"
        else:
            exp_text = f"Developing ({cand_exp_years} yrs candidate vs {job_req_years} yrs required)"
            exp_level = "Developing"

        # Role alignment assessment
        if role_sim >= 0.7:
            role_level = "Strong"
        elif role_sim >= 0.4:
            role_level = "Moderate"
        else:
            role_level = "Pivoting / Adjacent"

        # Generate faithful narrative based on structured flags
        parts = []
        if role_level == "Strong":
            parts.append(f"Strong alignment in {job_title} roles")
        elif role_level == "Moderate":
            parts.append(f"Moderate occupational alignment with {job_title}")
        else:
            parts.append(f"Cross-disciplinary pivot toward {job_title}")

        if matched_skills:
            parts.append(f"backed by verified core proficiencies in {', '.join(matched_skills[:3])}")

        if missing_skills:
            parts.append(f"with notable gaps in {', '.join(missing_skills[:2])}")
        else:
            parts.append("with comprehensive coverage across required competencies")

        narrative = ". ".join(parts).capitalize() + "."

        # Formatted visual block
        strong_formatted = [f"✓ {s}" for s in matched_skills]
        partial_formatted = [f"△ {s.get('skill', s) if isinstance(s, dict) else s}" for s in partial_skills]
        gaps_formatted = [f"✗ {s}" for s in missing_skills]

        return {
            "match_score": match_score,
            "fit_class": fit_class,
            "strong_alignment": strong_formatted,
            "partial_alignment": partial_formatted,
            "skill_gaps": gaps_formatted,
            "matched_skills_raw": matched_skills,
            "missing_skills_raw": missing_skills,
            "experience_level": exp_level,
            "experience_assessment": exp_text,
            "role_level": role_level,
            "role_assessment": f"{role_level} alignment between candidate targets and {job_title}",
            "narrative": narrative,
        }
