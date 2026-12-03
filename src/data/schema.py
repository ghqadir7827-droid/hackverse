"""
Pydantic Data Schemas and Validation Models.
Fulfills Step 4, Step 6, Step 7, and Step 8.
Defines Candidate Profiles, Job Postings, and Pairwise Matching Examples with explicit Label Provenance.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator


class CandidateProfile(BaseModel):
    candidate_id: str
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[Dict[str, Any]] = Field(default_factory=list)
    education: List[Dict[str, Any]] = Field(default_factory=list)
    projects: List[Dict[str, Any]] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    job_titles: List[str] = Field(default_factory=list)
    years_of_experience: float = 0.0
    target_roles: List[str] = Field(default_factory=list)

    @field_validator("years_of_experience", mode="before")
    @classmethod
    def parse_exp(cls, v):
        try:
            return float(v)
        except Exception:
            return 0.0

    def to_normalized_text(self) -> str:
        """Normalized representation for embedding model input (Step 6)."""
        roles_str = ", ".join(self.target_roles or self.job_titles) or "General Specialist"
        skills_str = ", ".join(self.skills) if self.skills else "None specified"

        exp_bullets = []
        for e in self.experience:
            role = e.get("role", "")
            duration = e.get("years", "")
            desc = e.get("description", "")
            exp_bullets.append(f"{role} ({duration}y): {desc}")
        exp_str = " | ".join(exp_bullets) if exp_bullets else f"{self.years_of_experience} years of experience"

        proj_bullets = []
        for p in self.projects:
            name = p.get("name", "")
            desc = p.get("description", "")
            proj_bullets.append(f"{name}: {desc}")
        proj_str = " | ".join(proj_bullets) if proj_bullets else ""

        edu_bullets = []
        for ed in self.education:
            deg = ed.get("degree", "")
            field = ed.get("field", "")
            edu_bullets.append(f"{deg} in {field}".strip())
        edu_str = ", ".join(edu_bullets) if edu_bullets else "Bachelor's Degree"

        text = (
            f"Candidate Role: {roles_str}\n"
            f"Professional Summary: {self.summary}\n"
            f"Skills: {skills_str}\n"
            f"Experience: {exp_str}\n"
            f"Projects: {proj_str}\n"
            f"Education: {edu_str}"
        )
        return text.strip()

    to_embedding_text = to_normalized_text


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str = "Confidential Employer"
    summary: str = ""
    responsibilities: List[str] = Field(default_factory=list)
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    education: str = "Bachelor's Degree or equivalent"
    experience_required: float = 0.0
    location: str = "Remote / Flexible"
    employment_type: str = "Full-time"
    industry: str = "Technology"

    @field_validator("experience_required", mode="before")
    @classmethod
    def parse_req_exp(cls, v):
        try:
            return float(v)
        except Exception:
            return 0.0

    def to_normalized_text(self) -> str:
        """Normalized representation for embedding model input (Step 7)."""
        req_str = ", ".join(self.required_skills) if self.required_skills else "None specified"
        pref_str = ", ".join(self.preferred_skills) if self.preferred_skills else "None specified"
        resp_str = " | ".join(self.responsibilities) if self.responsibilities else self.summary

        text = (
            f"Job Title: {self.title}\n"
            f"Company: {self.company} | Industry: {self.industry} | Location: {self.location}\n"
            f"Role Summary: {self.summary}\n"
            f"Responsibilities: {resp_str}\n"
            f"Required Skills: {req_str}\n"
            f"Preferred Skills: {pref_str}\n"
            f"Experience Required: {self.experience_required} years\n"
            f"Education: {self.education}"
        )
        return text.strip()

    to_embedding_text = to_normalized_text


class MatchingPair(BaseModel):
    pair_id: str
    resume_id: str
    job_id: str
    label: float  # 0.0 to 1.0 continuous or binary target
    confidence: float  # Weight of label authenticity (0.0 to 1.0)
    label_source: str  # verified | dataset | ontology | weak_supervision | synthetic | hard_negative
    candidate: CandidateProfile
    job: JobPosting
    fit_class: str = "STRETCH_FIT"  # SAFE_FIT | STRETCH_FIT | REACH_FIT | POOR_FIT
    candidate_text: str = ""
    job_text: str = ""

    @property
    def candidate_id(self) -> str:
        return self.resume_id

    @field_validator("label_source")
    @classmethod
    def validate_source(cls, v):
        allowed = {"verified", "dataset", "ontology", "weak_supervision", "synthetic", "hard_negative"}
        if v not in allowed:
            raise ValueError(f"label_source must be one of {allowed}, got '{v}'")
        return v

