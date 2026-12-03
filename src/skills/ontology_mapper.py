"""
Ontology Mapper for ESCO v1.1 and O*NET 28.0.
Fulfills Step 5.
Maps canonical skills to taxonomic domains, related concepts, and occupational Job Zones.
"""

from typing import Dict, List, Optional


ONTOLOGY_HIERARCHY: Dict[str, Dict] = {
    "JavaScript": {
        "domain": "Frontend & Fullstack Development",
        "broader_pillar": "Information and Communication Technologies",
        "related": ["TypeScript", "React", "Node.js", "Vue", "Angular"],
        "job_zones": [3, 4],
    },
    "TypeScript": {
        "domain": "Frontend & Fullstack Development",
        "broader_pillar": "Information and Communication Technologies",
        "related": ["JavaScript", "React", "Next.js", "Node.js"],
        "job_zones": [4],
    },
    "Python": {
        "domain": "Backend & Data Science",
        "broader_pillar": "Software Engineering & Data Analysis",
        "related": ["FastAPI", "Flask", "Django", "PyTorch", "SQL", "Pandas"],
        "job_zones": [4, 5],
    },
    "Java": {
        "domain": "Enterprise Backend Systems",
        "broader_pillar": "Software Engineering",
        "related": ["Spring Boot", "Kotlin", "Microservices", "Hibernate"],
        "job_zones": [4],
    },
    "C++": {
        "domain": "Systems & Performance Computing",
        "broader_pillar": "Systems Engineering",
        "related": ["C", "Rust", "CUDA", "Embedded Systems"],
        "job_zones": [4, 5],
    },
    "FastAPI": {
        "domain": "Backend Frameworks",
        "broader_pillar": "Web API Architecture",
        "related": ["Python", "REST APIs", "Docker", "PostgreSQL"],
        "job_zones": [4],
    },
    "React": {
        "domain": "Frontend Frameworks",
        "broader_pillar": "Web User Interface Development",
        "related": ["JavaScript", "TypeScript", "Next.js", "HTML5", "CSS3"],
        "job_zones": [3, 4],
    },
    "Docker": {
        "domain": "DevOps & Cloud Infrastructure",
        "broader_pillar": "Systems Architecture & Operations",
        "related": ["Kubernetes", "AWS", "CI/CD", "Linux", "Microservices"],
        "job_zones": [4],
    },
    "Kubernetes": {
        "domain": "DevOps & Cloud Infrastructure",
        "broader_pillar": "Systems Architecture & Operations",
        "related": ["Docker", "AWS", "Terraform", "Cloud Platforms"],
        "job_zones": [4, 5],
    },
    "AWS": {
        "domain": "Cloud Platforms",
        "broader_pillar": "Cloud Computing Infrastructure",
        "related": ["Docker", "Kubernetes", "Terraform", "CI/CD"],
        "job_zones": [4],
    },
    "SQL": {
        "domain": "Databases & Data Modeling",
        "broader_pillar": "Data Management",
        "related": ["PostgreSQL", "Database Design", "Data Analysis"],
        "job_zones": [3, 4],
    },
    "PostgreSQL": {
        "domain": "Databases & Data Modeling",
        "broader_pillar": "Relational Database Management",
        "related": ["SQL", "Backend Development", "Redis"],
        "job_zones": [4],
    },
    "Machine Learning": {
        "domain": "Artificial Intelligence",
        "broader_pillar": "Advanced Analytics & Applied AI",
        "related": ["Deep Learning", "Python", "PyTorch", "NLP", "Scikit-Learn"],
        "job_zones": [4, 5],
    },
    "PyTorch": {
        "domain": "Machine Learning Frameworks",
        "broader_pillar": "Deep Learning Engineering",
        "related": ["Machine Learning", "Deep Learning", "Transformers", "Python"],
        "job_zones": [4, 5],
    },
    "REST APIs": {
        "domain": "Web Architecture",
        "broader_pillar": "Application Integration",
        "related": ["FastAPI", "Python", "Microservices", "HTTP"],
        "job_zones": [3, 4],
    },
}


class OntologyMapper:
    """Provides taxonomic hierarchy, domain pillars, and related concept discovery."""

    def __init__(self):
        self.hierarchy = ONTOLOGY_HIERARCHY

    def get_domain(self, canonical_skill: str) -> str:
        return self.hierarchy.get(canonical_skill, {}).get("domain", "General Technology")

    def get_related_skills(self, canonical_skill: str) -> List[str]:
        return self.hierarchy.get(canonical_skill, {}).get("related", [])

    def get_job_zones(self, canonical_skill: str) -> List[int]:
        return self.hierarchy.get(canonical_skill, {}).get("job_zones", [3])
