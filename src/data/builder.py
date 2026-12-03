"""
Dataset Builder and Provenance-Aware Pair Generation.
Fulfills Step 8 (Positive Pairs), Step 9 (Negative Pairs), and Step 21 (Data Leakage Prevention).
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from src.data.schema import CandidateProfile, JobPosting, MatchingPair
from src.skills.normalizer import SkillNormalizer
from src.skills.skill_similarity import SkillSimilarityAnalyzer
from src.data.cleaning import TextPreprocessor


class PairDatasetBuilder:
    """Constructs pairwise datasets with explicit label provenance and leakage-free splits."""

    def __init__(
        self,
        normalizer: Optional[SkillNormalizer] = None,
        preprocessor: Optional[TextPreprocessor] = None,
    ):
        self.normalizer = normalizer or SkillNormalizer()
        self.preprocessor = preprocessor or TextPreprocessor()
        self.similarity_analyzer = SkillSimilarityAnalyzer(normalizer=self.normalizer)

    def build_curated_pair_corpus(self) -> List[MatchingPair]:
        """
        Builds benchmark corpus across core engineering and tech disciplines.
        Every pair contains verified label provenance, confidence, and fit class.
        """
        raw_candidates = [
            # Candidate 1: Python Backend
            {
                "candidate_id": "cand_py_01",
                "summary": "Backend developer with 2.5 years of experience building scalable REST APIs and data pipelines using Python, FastAPI, SQL, and Docker containerization.",
                "skills": ["Python", "SQL", "FastAPI", "Docker"],
                "experience": [
                    {"role": "Backend Developer", "years": 2.5, "description": "Developed web services using FastAPI and PostgreSQL, managed Docker deployments."}
                ],
                "education": [{"degree": "B.S.", "field": "Computer Science"}],
                "projects": [{"name": "Task Orchestrator", "description": "Async job queue in FastAPI"}],
                "job_titles": ["Backend Developer", "Software Engineer"],
                "years_of_experience": 2.5,
                "target_roles": ["Backend Developer", "Python Engineer"],
            },
            # Candidate 2: React / Fullstack
            {
                "candidate_id": "cand_react_02",
                "summary": "Frontend and fullstack engineer with 3 years building responsive web applications using React, TypeScript, Next.js, and REST APIs.",
                "skills": ["JavaScript", "TypeScript", "React", "Next.js", "REST APIs"],
                "experience": [
                    {"role": "Frontend Developer", "years": 3.0, "description": "Built user dashboards and design systems in React and TypeScript."}
                ],
                "education": [{"degree": "B.S.", "field": "Information Systems"}],
                "projects": [{"name": "E-Commerce App", "description": "Next.js dynamic storefront"}],
                "job_titles": ["Frontend Developer", "Web Developer"],
                "years_of_experience": 3.0,
                "target_roles": ["Frontend Engineer", "Fullstack Developer"],
            },
            # Candidate 3: ML / NLP Specialist
            {
                "candidate_id": "cand_ml_03",
                "summary": "Machine Learning Engineer with 4 years experience specializing in NLP, Transformers, sentence embeddings, and PyTorch deep learning pipelines.",
                "skills": ["Python", "PyTorch", "Transformers", "Machine Learning", "NLP", "Docker"],
                "experience": [
                    {"role": "ML Engineer", "years": 4.0, "description": "Fine-tuned transformer models for semantic search and neural classification."}
                ],
                "education": [{"degree": "M.S.", "field": "Computer Science (AI)"}],
                "projects": [{"name": "Semantic Ranker", "description": "Sentence bi-encoder search pipeline"}],
                "job_titles": ["Machine Learning Engineer", "NLP Engineer"],
                "years_of_experience": 4.0,
                "target_roles": ["Machine Learning Engineer", "Applied AI Scientist"],
            },
            # Candidate 4: Cloud DevOps / SRE
            {
                "candidate_id": "cand_devops_04",
                "summary": "DevOps Engineer with 5 years managing AWS cloud infrastructure, Kubernetes clusters, and Terraform infrastructure as code.",
                "skills": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD", "Python"],
                "experience": [
                    {"role": "DevOps Engineer", "years": 5.0, "description": "Automated AWS infrastructure using Terraform and maintained production Kubernetes EKS."}
                ],
                "education": [{"degree": "B.S.", "field": "Computer Engineering"}],
                "projects": [{"name": "GitOps Pipeline", "description": "Automated CI/CD with Kubernetes and Terraform"}],
                "job_titles": ["DevOps Engineer", "Cloud Architect"],
                "years_of_experience": 5.0,
                "target_roles": ["Senior DevOps Engineer", "Cloud Infrastructure Engineer"],
            },
        ]

        raw_jobs = [
            # Job A: Python Backend (Safe for Cand 1, Hard Neg for Cand 2/3)
            {
                "job_id": "job_py_backend_safe",
                "title": "Backend Developer",
                "company": "TechNova Corp",
                "summary": "We are seeking a Backend Developer to build scalable REST web services using Python, FastAPI, and Docker.",
                "responsibilities": ["Develop REST APIs using Python and FastAPI", "Manage relational database queries in SQL", "Deploy containerized services using Docker"],
                "required_skills": ["Python", "FastAPI", "SQL", "Docker"],
                "preferred_skills": ["PostgreSQL", "REST APIs"],
                "experience_required": 2.0,
                "industry": "Software & Web Services",
            },
            # Job B: Cloud Backend (Stretch for Cand 1 due to AWS/K8s gap)
            {
                "job_id": "job_cloud_backend_stretch",
                "title": "Cloud Backend Engineer",
                "company": "SaaS Scale Inc",
                "summary": "Join our platform team to build microservices in Python and deploy on AWS and Kubernetes.",
                "responsibilities": ["Architect backend web services in Python", "Manage container orchestration across AWS and Kubernetes"],
                "required_skills": ["Python", "FastAPI", "AWS", "Docker", "Kubernetes"],
                "preferred_skills": ["SQL", "Microservices"],
                "experience_required": 3.0,
                "industry": "Cloud SaaS",
            },
            # Job C: Python Data Scientist (Hard Negative for Cand 1: shares Python/SQL but requires Statistics/R)
            {
                "job_id": "job_py_data_science_hn",
                "title": "Data Scientist",
                "company": "Alpha Quant",
                "summary": "Develop econometric forecasting and statistical models using Python, R, and Tableau for financial risk analysis.",
                "responsibilities": ["Build econometric models", "Analyze large datasets in Python and R", "Present executive Tableau dashboards"],
                "required_skills": ["Python", "Machine Learning", "SQL"],
                "preferred_skills": ["R", "Statistics", "Tableau"],
                "experience_required": 3.0,
                "industry": "FinTech / Quantitative Analytics",
            },
            # Job D: React Frontend Lead (Safe for Cand 2)
            {
                "job_id": "job_fe_react_safe",
                "title": "Frontend Software Engineer",
                "company": "PixelCraft Media",
                "summary": "Build high-performance web applications using React, TypeScript, and modern component frameworks.",
                "responsibilities": ["Develop reusable UI components in React and TypeScript", "Consume backend REST APIs"],
                "required_skills": ["React", "TypeScript", "JavaScript", "REST APIs"],
                "preferred_skills": ["Next.js", "HTML5"],
                "experience_required": 2.5,
                "industry": "Digital Media",
            },
            # Job E: Senior Node.js Backend (Hard Negative for Cand 2: JS overlap but Backend/Microservices)
            {
                "job_id": "job_node_backend_hn",
                "title": "Senior Node.js Backend Engineer",
                "company": "FastStream Systems",
                "summary": "Build low-latency microservices and high-concurrency event-driven backends using Node.js.",
                "responsibilities": ["Develop high-throughput Node.js microservices", "Manage distributed Redis caching"],
                "required_skills": ["Node.js", "Microservices", "Docker"],
                "preferred_skills": ["TypeScript", "PostgreSQL"],
                "experience_required": 4.0,
                "industry": "Streaming Media",
            },
            # Job F: NLP Research Scientist (Safe for Cand 3)
            {
                "job_id": "job_ml_nlp_safe",
                "title": "Applied Machine Learning Engineer (NLP)",
                "company": "Cognitive AI Labs",
                "summary": "Train and deploy state-of-the-art transformer models and semantic embedding pipelines in PyTorch.",
                "responsibilities": ["Fine-tune transformer language models", "Deploy inference microservices in Docker"],
                "required_skills": ["Python", "PyTorch", "Transformers", "Machine Learning", "NLP"],
                "preferred_skills": ["Docker", "FastAPI"],
                "experience_required": 3.0,
                "industry": "Artificial Intelligence",
            },
            # Job G: Cloud DevOps Engineer (Safe for Cand 4)
            {
                "job_id": "job_devops_safe",
                "title": "Senior Cloud DevOps Engineer",
                "company": "CloudNative Systems",
                "summary": "Automate enterprise AWS cloud infrastructure, Kubernetes orchestration, and Terraform code.",
                "responsibilities": ["Maintain production EKS clusters", "Provision AWS resources using Terraform"],
                "required_skills": ["AWS", "Kubernetes", "Docker", "Terraform", "CI/CD"],
                "preferred_skills": ["Python", "Linux"],
                "experience_required": 4.0,
                "industry": "Cloud Infrastructure",
            },
            # Job H: Orthodontist Dentist (Random Negative for all engineering candidates)
            {
                "job_id": "job_dentist_rand_neg",
                "title": "Orthodontic Dental Surgeon",
                "company": "SmileCare Clinic",
                "summary": "Perform clinical orthodontic evaluations, braces installations, and cosmetic dental procedures.",
                "responsibilities": ["Examine patient dental anatomy", "Perform orthodontic corrective procedures"],
                "required_skills": ["Dentistry", "Orthodontics", "Patient Care"],
                "preferred_skills": ["X-Ray Analysis"],
                "experience_required": 5.0,
                "industry": "Healthcare & Dentistry",
            },
        ]

        # Pair combinations with strict label provenance
        # Pair specification: (cand_idx, job_idx, label, confidence, label_source, fit_class)
        pair_specs = [
            # Candidate 1 (Python Backend)
            (0, 0, 0.95, 0.92, "dataset", "SAFE_FIT"),            # vs Python Backend Safe
            (0, 1, 0.50, 0.88, "dataset", "STRETCH_FIT"),         # vs Cloud Backend Stretch (AWS/K8s gap)
            (0, 2, 0.40, 0.82, "hard_negative", "REACH_FIT"),     # vs Python Data Scientist (Hard Negative)
            (0, 3, 0.20, 0.75, "weak_supervision", "POOR_FIT"),   # vs React Frontend
            (0, 7, 0.05, 0.98, "synthetic", "POOR_FIT"),          # vs Dentist (Random Negative)

            # Candidate 2 (React Frontend)
            (1, 3, 0.92, 0.90, "dataset", "SAFE_FIT"),            # vs React Frontend Safe
            (1, 4, 0.45, 0.84, "hard_negative", "STRETCH_FIT"),   # vs Node Backend (Hard Negative)
            (1, 0, 0.35, 0.78, "weak_supervision", "REACH_FIT"),  # vs Python Backend
            (1, 7, 0.05, 0.98, "synthetic", "POOR_FIT"),          # vs Dentist

            # Candidate 3 (ML / NLP)
            (2, 5, 0.96, 0.95, "dataset", "SAFE_FIT"),            # vs ML NLP Safe
            (2, 0, 0.60, 0.82, "ontology", "STRETCH_FIT"),        # vs Python Backend (Transferable Python)
            (2, 2, 0.70, 0.85, "ontology", "STRETCH_FIT"),        # vs Data Scientist
            (2, 7, 0.05, 0.98, "synthetic", "POOR_FIT"),          # vs Dentist

            # Candidate 4 (DevOps / AWS / K8s)
            (3, 6, 0.95, 0.92, "dataset", "SAFE_FIT"),            # vs DevOps Safe
            (3, 1, 0.75, 0.86, "ontology", "SAFE_FIT"),           # vs Cloud Backend (Strong Cloud overlap)
            (3, 3, 0.15, 0.80, "weak_supervision", "POOR_FIT"),   # vs React Frontend
            (3, 7, 0.05, 0.98, "synthetic", "POOR_FIT"),          # vs Dentist
        ]

        pairs: List[MatchingPair] = []
        for c_idx, j_idx, lbl, conf, src, fit in pair_specs:
            cand = CandidateProfile(**raw_candidates[c_idx])
            job = JobPosting(**raw_jobs[j_idx])

            c_text = self.preprocessor.clean(cand.to_normalized_text())
            j_text = self.preprocessor.clean(job.to_normalized_text())

            pair_id = f"pair_{cand.candidate_id}_{job.job_id}"
            pairs.append(
                MatchingPair(
                    pair_id=pair_id,
                    resume_id=cand.candidate_id,
                    job_id=job.job_id,
                    label=lbl,
                    confidence=conf,
                    label_source=src,
                    candidate=cand,
                    job=job,
                    fit_class=fit,
                    candidate_text=c_text,
                    job_text=j_text,
                )
            )

        return pairs

    def group_stratified_split(
        self, pairs: List[MatchingPair], train_ratio: float = 0.70, val_ratio: float = 0.15
    ) -> Tuple[List[MatchingPair], List[MatchingPair], List[MatchingPair]]:
        """
        Step 21: Prevents data leakage by strictly partitioning candidate groups.
        Guarantees that no candidate appearing in train ever appears in validation or test.
        """
        candidate_ids = sorted(list({p.resume_id for p in pairs}))
        np.random.seed(42)
        np.random.shuffle(candidate_ids)

        n = len(candidate_ids)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))

        train_cands = set(candidate_ids[:n_train])
        val_cands = set(candidate_ids[n_train : n_train + n_val])
        test_cands = set(candidate_ids[n_train + n_val :])

        if not test_cands and len(candidate_ids) >= 3:
            test_cands.add(candidate_ids[-1])
            if candidate_ids[-1] in val_cands:
                val_cands.remove(candidate_ids[-1])

        train_pairs = [p for p in pairs if p.resume_id in train_cands]
        val_pairs = [p for p in pairs if p.resume_id in val_cands]
        test_pairs = [p for p in pairs if p.resume_id in test_cands]

        return train_pairs, val_pairs, test_pairs


class SyntheticPairGenerator:
    """Generates synthetic and weakly-supervised corpus with O*NET/ESCO alignment and strict provenance."""

    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.normalizer = SkillNormalizer()
        self.similarity_analyzer = SkillSimilarityAnalyzer(normalizer=self.normalizer)

    def generate_corpus(self, num_candidates: int = 40, num_jobs: int = 100) -> Tuple[List[CandidateProfile], List[JobPosting], List[MatchingPair]]:
        domain_templates = [
            {
                "domain": "backend",
                "titles": ["Backend Developer", "Python Engineer", "API Engineer", "Server-Side Developer"],
                "skills_pool": ["Python", "FastAPI", "SQL", "Docker", "PostgreSQL", "Redis", "Microservices", "REST APIs", "Git"],
                "summary": "Backend software engineer focused on distributed microservices, REST APIs, and database architectures.",
                "exp_range": (1.5, 6.0),
            },
            {
                "domain": "frontend",
                "titles": ["Frontend Developer", "React Engineer", "UI Engineer", "Web Developer"],
                "skills_pool": ["JavaScript", "TypeScript", "React", "Next.js", "HTML5", "CSS3", "Redux", "REST APIs"],
                "summary": "Frontend developer building responsive, accessible single-page web applications and interactive UI components.",
                "exp_range": (1.0, 5.0),
            },
            {
                "domain": "data_science",
                "titles": ["Data Scientist", "Analytics Engineer", "Quantitative Analyst"],
                "skills_pool": ["Python", "Machine Learning", "SQL", "Pandas", "Scikit-Learn", "Tableau", "Statistics", "R"],
                "summary": "Data scientist experienced in statistical modeling, feature engineering, and executive KPI reporting.",
                "exp_range": (2.0, 7.0),
            },
            {
                "domain": "ml_engineer",
                "titles": ["Machine Learning Engineer", "NLP Specialist", "AI Research Engineer"],
                "skills_pool": ["Python", "PyTorch", "Transformers", "Machine Learning", "NLP", "Docker", "Deep Learning", "TensorFlow"],
                "summary": "Applied machine learning engineer building and fine-tuning transformer models for NLP and computer vision.",
                "exp_range": (2.0, 6.0),
            },
            {
                "domain": "devops_cloud",
                "titles": ["Cloud DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
                "skills_pool": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD", "Linux", "Python", "Bash"],
                "summary": "Cloud DevOps professional automating CI/CD pipelines, container orchestration, and cloud infrastructure.",
                "exp_range": (2.5, 8.0),
            },
            {
                "domain": "cybersecurity",
                "titles": ["Security Analyst", "Information Security Engineer"],
                "skills_pool": ["Network Security", "Cryptography", "Linux", "Python", "Firewalls", "Penetration Testing"],
                "summary": "Cybersecurity specialist auditing vulnerability surfaces and securing network perimeters.",
                "exp_range": (2.0, 6.0),
            },
            {
                "domain": "healthcare_dentist",
                "titles": ["Dental Surgeon", "Orthodontist", "Clinical Dentist"],
                "skills_pool": ["Dentistry", "Orthodontics", "Patient Care", "Dental Surgery", "Oral Medicine"],
                "summary": "Licensed dental professional performing patient care, orthodontic corrections, and clinical oral hygiene.",
                "exp_range": (3.0, 10.0),
            },
        ]

        # 1. Generate Candidates
        candidates: List[CandidateProfile] = []
        for i in range(num_candidates):
            dom = domain_templates[i % len(domain_templates)]
            n_skills = np.random.randint(4, 7)
            cand_skills = list(np.random.choice(dom["skills_pool"], size=min(n_skills, len(dom["skills_pool"])), replace=False))
            title = str(np.random.choice(dom["titles"]))
            years = round(float(np.random.uniform(dom["exp_range"][0], dom["exp_range"][1])), 1)
            
            c = CandidateProfile(
                candidate_id=f"cand_gen_{i+1:03d}_{dom['domain'][:3]}",
                summary=f"{dom['summary']} Proven record in {', '.join(cand_skills[:3])}.",
                skills=cand_skills,
                experience=[{"role": title, "years": years, "description": f"Worked with {', '.join(cand_skills[:2])}"}],
                education=[{"degree": "B.S.", "field": "Computer Science" if "dentist" not in dom["domain"] else "Dental Surgery"}],
                projects=[{"name": f"{title} Initiative", "description": f"Applied {cand_skills[0]} to solve core challenges."}],
                job_titles=[title],
                years_of_experience=years,
                target_roles=[title],
            )
            candidates.append(c)

        # 2. Generate Jobs
        jobs: List[JobPosting] = []
        for j in range(num_jobs):
            dom = domain_templates[j % len(domain_templates)]
            title = str(np.random.choice(dom["titles"]))
            req_n = np.random.randint(3, 6)
            pref_n = np.random.randint(1, 3)
            req_skills = list(np.random.choice(dom["skills_pool"], size=min(req_n, len(dom["skills_pool"])), replace=False))
            rem_pool = [s for s in dom["skills_pool"] if s not in req_skills]
            pref_skills = list(np.random.choice(rem_pool, size=min(pref_n, len(rem_pool)), replace=False)) if rem_pool else []
            exp_req = round(float(np.random.uniform(1.0, 5.0)), 1)

            job = JobPosting(
                job_id=f"job_gen_{j+1:03d}_{dom['domain'][:3]}",
                title=title,
                company=f"Company {j+1}",
                summary=f"Looking for a {title} to contribute to our mission in {dom['domain']}.",
                responsibilities=[f"Design and execute projects using {s}" for s in req_skills[:2]],
                required_skills=req_skills,
                preferred_skills=pref_skills,
                experience_required=exp_req,
                industry=dom["domain"].capitalize(),
            )
            jobs.append(job)

        # 3. Generate Pairs with explicit provenance
        pairs: List[MatchingPair] = []
        for c in candidates:
            c_domain = c.candidate_id.split("_")[-1]
            for job in jobs:
                j_domain = job.job_id.split("_")[-1]
                
                # Check skill overlap
                c_set = set(s.lower() for s in c.skills)
                j_set = set(s.lower() for s in job.required_skills)
                overlap = len(c_set.intersection(j_set))
                
                if c_domain == j_domain and overlap >= 3:
                    # Positive / Safe fit
                    lbl = 1.0
                    conf = 0.85
                    src = "weak_supervision"
                    fit = "SAFE_FIT"
                elif c_domain == j_domain and overlap >= 1:
                    # Stretch fit
                    lbl = 0.70
                    conf = 0.75
                    src = "ontology"
                    fit = "STRETCH_FIT"
                elif c_domain in ["bac", "dat", "mle"] and j_domain in ["bac", "dat", "mle"] and overlap >= 1:
                    # Hard negative: closely related tech field but different role focus
                    lbl = 0.35
                    conf = 0.80
                    src = "hard_negative"
                    fit = "REACH_FIT"
                else:
                    # Random negative
                    lbl = 0.05
                    conf = 0.95
                    src = "synthetic"
                    fit = "POOR_FIT"

                # Sample pairs to keep balanced representation
                if lbl >= 0.7 or (lbl == 0.35 and np.random.rand() < 0.3) or (lbl == 0.05 and np.random.rand() < 0.05):
                    pairs.append(
                        MatchingPair(
                            pair_id=f"pair_{c.candidate_id}_{job.job_id}",
                            resume_id=c.candidate_id,
                            job_id=job.job_id,
                            label=lbl,
                            confidence=conf,
                            label_source=src,
                            candidate=c,
                            job=job,
                            fit_class=fit,
                            candidate_text=c.to_normalized_text(),
                            job_text=job.to_normalized_text(),
                        )
                    )

        return candidates, jobs, pairs

