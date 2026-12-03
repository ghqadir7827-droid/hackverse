"""
Skill Normalizer Module.
Fulfills Step 5.
Normalizes raw skill strings into structured canonical records containing ontology, id, and confidence.
"""

from typing import Dict, List, Any, Optional
from src.skills.synonym_mapper import SynonymMapper
from src.skills.ontology_mapper import OntologyMapper


class SkillNormalizer:
    """Standardizes raw skill tokens to canonical representations with ontological metadata."""

    def __init__(
        self,
        synonym_mapper: Optional[SynonymMapper] = None,
        ontology_mapper: Optional[OntologyMapper] = None,
    ):
        self.synonym_mapper = synonym_mapper or SynonymMapper()
        self.ontology_mapper = ontology_mapper or OntologyMapper()

    def normalize_single(self, raw_skill: str) -> Dict[str, Any]:
        """
        Normalizes a single skill token into a structured canonical record.
        Example: "React.js" -> { "raw_skill": "React.js", "canonical_skill": "React", "ontology": "ESCO", "skill_id": "...", "confidence": 0.95 }
        """
        if not raw_skill or not raw_skill.strip():
            return {
                "raw_skill": "",
                "canonical_skill": "Unknown",
                "ontology": "None",
                "skill_id": "none",
                "confidence": 0.0,
            }

        cleaned = raw_skill.strip()
        matched = self.synonym_mapper.map_synonym(cleaned)

        if matched:
            canonical = matched["canonical"]
            domain = self.ontology_mapper.get_domain(canonical)
            return {
                "raw_skill": cleaned,
                "canonical_skill": canonical,
                "ontology": matched["ontology"],
                "skill_id": matched["skill_id"],
                "domain": domain,
                "confidence": matched["confidence"],
            }

        # Fallback: cleaned Title Case representation
        canonical = cleaned.title()
        return {
            "raw_skill": cleaned,
            "canonical_skill": canonical,
            "ontology": "Custom/Unmapped",
            "skill_id": f"custom_{cleaned.lower().replace(' ', '_')}",
            "domain": "General Competency",
            "confidence": 0.50,
        }

    def normalize_list(self, raw_skills: List[str]) -> List[Dict[str, Any]]:
        """Normalizes and deduplicates a list of raw skills."""
        seen = set()
        records = []
        for s in raw_skills:
            if not s or not s.strip():
                continue
            rec = self.normalize_single(s)
            canon = rec["canonical_skill"]
            if canon.lower() not in seen:
                seen.add(canon.lower())
                records.append(rec)
        return records

    normalize = normalize_single


    def canonical_names_only(self, raw_skills: List[str]) -> List[str]:
        """Convenience method returning list of unique canonical strings."""
        return [r["canonical_skill"] for r in self.normalize_list(raw_skills)]
