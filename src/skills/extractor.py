"""
Skill Entity Extractor.
Fulfills Step 5.
Extracts skill mentions from unstructured resume and job description texts.
"""

import re
from typing import List, Set
from src.skills.synonym_mapper import SynonymMapper, SYNONYM_TAXONOMY


class SkillExtractor:
    """Extracts candidate and required skill entities from raw text spans."""

    def __init__(self, synonym_mapper: SynonymMapper):
        self.synonym_mapper = synonym_mapper
        self.patterns = []
        self._compile_patterns()

    def _compile_patterns(self):
        for entry in SYNONYM_TAXONOMY.values():
            canonical = entry["canonical"]
            for alias in entry["aliases"]:
                escaped = re.escape(alias)
                # Word boundary check, accounting for +, #, .
                pattern = re.compile(rf"(?<![\w+#.]){escaped}(?![\w+#.])", flags=re.IGNORECASE)
                self.patterns.append((pattern, canonical))

    def extract_skills_from_text(self, text: str) -> List[str]:
        if not text or not isinstance(text, str):
            return []

        matched_canonicals: Set[str] = set()
        for pat, canonical in self.patterns:
            if pat.search(text):
                matched_canonicals.add(canonical)

        return sorted(list(matched_canonicals))
