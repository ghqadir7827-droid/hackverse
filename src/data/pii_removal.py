"""
PII Detection, Redaction, and Demographic Fairness Auditing Module.
Fulfills Step 4, Section 23 (Bias & Fairness), and Section 24 (PII Protection).
"""

import re
from typing import Dict, Any, List, Tuple


# Robust Regular Expression Patterns for PII
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
PHONE_REGEX = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
URL_REGEX = re.compile(r"https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)")
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b[A-Z]{1,2}\d{6,8}[A-Z]?\b")
ZIP_REGEX = re.compile(r"\b\d{5}(?:-\d{4})?\b")

# Protected Demographic Patterns
DEMOGRAPHIC_TERMS = [
    r"\b(male|female|man|woman|gender|marital status|single|married|divorced)\b",
    r"\b(christian|muslim|hindu|jewish|buddhist|religion|caste)\b",
    r"\b(caucasian|african american|hispanic|latino|asian|ethnicity|race)\b",
    r"\b(age:\s*\d{1,2}|born in \d{4}|birth date|dob)\b",
    r"\b(disability|handicap|pregnant|maternity)\b",
]


class PIIRemover:
    """Removes sensitive personally identifiable information and audits demographic attributes."""

    def __init__(self, mask_contact: bool = True, neutralize_demographics: bool = True):
        self.mask_contact = mask_contact
        self.neutralize_demographics = neutralize_demographics

    def redact_pii(self, text: str) -> Tuple[str, Dict[str, int]]:
        """Masks emails, phone numbers, URLs, SSNs, and zip codes."""
        if not text or not isinstance(text, str):
            return "", {}

        counts = {"emails": 0, "phones": 0, "urls": 0, "ids": 0, "zips": 0}

        counts["emails"] = len(EMAIL_REGEX.findall(text))
        text = EMAIL_REGEX.sub("[EMAIL]", text)

        counts["phones"] = len(PHONE_REGEX.findall(text))
        text = PHONE_REGEX.sub("[PHONE]", text)

        counts["urls"] = len(URL_REGEX.findall(text))
        text = URL_REGEX.sub("[LINK]", text)

        counts["ids"] = len(SSN_REGEX.findall(text))
        text = SSN_REGEX.sub("[GOV_ID]", text)

        counts["zips"] = len(ZIP_REGEX.findall(text))
        text = ZIP_REGEX.sub("[ZIP]", text)

        if self.neutralize_demographics:
            for pat in DEMOGRAPHIC_TERMS:
                text = re.sub(pat, " ", text, flags=re.IGNORECASE)

        return text, counts

    def audit_protected_attributes(self, text: str) -> Dict[str, Any]:
        """Audits whether sensitive demographic tokens appear in the text."""
        categories = ["gender", "religion", "ethnicity", "age", "disability"]
        flagged = []
        details = []
        for cat, pat in zip(categories, DEMOGRAPHIC_TERMS):
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                flagged.extend(matches)
                for m in set(matches):
                    details.append({"category": cat, "token": m})

        return {
            "is_clean": len(flagged) == 0,
            "flags_found": len(flagged) > 0,
            "detected_count": len(flagged),
            "flagged_tokens": list(set(flagged)),
            "details": details,
        }


def redact_pii(text: str) -> str:
    """Convenience helper to redact PII from text."""
    remover = PIIRemover(neutralize_demographics=False)
    redacted, _ = remover.redact_pii(text)
    return redacted


def audit_protected_attributes(text: str) -> Dict[str, Any]:
    """Convenience helper to audit demographic attributes in text."""
    remover = PIIRemover()
    return remover.audit_protected_attributes(text)

