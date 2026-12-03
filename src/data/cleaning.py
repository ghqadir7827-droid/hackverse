"""
Data Preprocessing, Text Cleaning, and Boilerplate Removal.
Fulfills Step 4.
"""

import re
import html
from typing import Optional
from src.data.pii_removal import PIIRemover


class TextPreprocessor:
    """Cleans raw resume and job text, strips HTML, removes boilerplate, and applies PII redaction."""

    def __init__(self, pii_remover: Optional[PIIRemover] = None):
        self.pii_remover = pii_remover or PIIRemover()

    def clean(self, raw_text: str) -> str:
        if not raw_text or not isinstance(raw_text, str):
            return ""

        # Decode HTML entities (&amp;, &lt;, etc.)
        text = html.unescape(raw_text)

        # Remove HTML/XML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Normalize linebreaks and remove non-printable characters
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

        # Remove repetitive boilerplate lines (e.g. EEOC disclaimers, page numbers)
        boilerplate_patterns = [
            r"Equal Opportunity Employer.*?disability\.",
            r"Page \d+ of \d+",
            r"References available upon request",
            r"All rights reserved\.",
        ]
        for bp in boilerplate_patterns:
            text = re.sub(bp, " ", text, flags=re.IGNORECASE)

        # Apply PII removal & demographic filtering
        text, _ = self.pii_remover.redact_pii(text)

        # Normalize multiple spaces and extra newlines
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()
