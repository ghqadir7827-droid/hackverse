"""
Data preprocessing package exporting cleaning, PII redaction, and deduplication modules.
"""

from src.data.cleaning import clean_job_text, strip_html, normalize_whitespace
from src.data.pii_removal import redact_pii, audit_protected_attributes
from src.data.deduplication import MinHashDeduplicator, deduplicate_profiles
from src.data.schema import CandidateProfile, JobPosting, MatchingPair

__all__ = [
    "clean_job_text",
    "strip_html",
    "normalize_whitespace",
    "redact_pii",
    "audit_protected_attributes",
    "MinHashDeduplicator",
    "deduplicate_profiles",
    "CandidateProfile",
    "JobPosting",
    "MatchingPair",
]
