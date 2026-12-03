# Neural Job–Candidate Semantic Matching Engine: API Reference

## 1. Overview
The **Neural Job–Candidate Semantic Matching Engine** exposes a RESTful FastAPI microservice that computes calibrated candidate-job compatibility, executes two-stage vector retrieval, mines hard negatives, provides explainable skill breakdowns, and captures downstream interaction feedback.

- **Base URL**: `http://127.0.0.1:8000`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`
- **OpenAPI Schema**: `http://127.0.0.1:8000/openapi.json`

---

## 2. Endpoints

### `POST /api/match`
Computes the calibrated match score (0–100), 4-tier fit classification, grounded skill alignment, experience alignment, and natural language explanation for a single candidate profile and job posting.

#### Request Body
```json
{
  "candidate": {
    "candidate_id": "cand_py_01",
    "summary": "Backend developer with 2.5 years experience building scalable REST APIs and data pipelines using Python, FastAPI, SQL, and Docker.",
    "skills": ["Python", "SQL", "FastAPI", "Docker"],
    "experience": [
      {
        "role": "Backend Developer",
        "years": 2.5,
        "description": "Developed web services using FastAPI and PostgreSQL, managed Docker deployments."
      }
    ],
    "education": [{"degree": "B.S.", "field": "Computer Science"}],
    "projects": [{"name": "Task Orchestrator", "description": "Async job queue in FastAPI"}],
    "job_titles": ["Backend Developer", "Software Engineer"],
    "years_of_experience": 2.5,
    "target_roles": ["Backend Developer", "Python Engineer"]
  },
  "job": {
    "job_id": "job_cloud_backend_stretch",
    "title": "Cloud Backend Engineer",
    "company": "SaaS Scale Inc",
    "summary": "Join our platform team to build microservices in Python and deploy on AWS and Kubernetes.",
    "responsibilities": [
      "Architect backend web services in Python",
      "Manage container orchestration across AWS and Kubernetes"
    ],
    "required_skills": ["Python", "FastAPI", "AWS", "Docker", "Kubernetes"],
    "preferred_skills": ["SQL", "Microservices"],
    "experience_required": 3.0,
    "industry": "Cloud SaaS"
  }
}
```

#### Response Body (`200 OK`)
```json
{
  "candidate_id": "cand_py_01",
  "job_id": "job_cloud_backend_stretch",
  "match_score": 68.4,
  "fit_class": "STRETCH FIT",
  "confidence": 0.82,
  "calibrated_probability": 0.684,
  "raw_probability": 0.6214,
  "matched_skills": ["Python", "FastAPI", "Docker"],
  "missing_skills": ["AWS", "Kubernetes"],
  "experience_alignment": "Moderate",
  "experience_score": 0.83,
  "role_alignment": "Strong",
  "role_score": 1.0,
  "explanation": "Strong alignment in Cloud Backend Engineer roles backed by verified core proficiencies in Python, FastAPI, Docker with notable gaps in AWS, Kubernetes.",
  "disclaimer": "Calibrated score represents candidate-job compatibility/relevance, not employment outcome.",
  "breakdown": {
    "strong_alignment": ["✓ Python", "✓ FastAPI", "✓ Docker"],
    "partial_alignment": ["△ SQL"],
    "skill_gaps": ["✗ AWS", "✗ Kubernetes"],
    "experience_assessment": "Moderate (2.5 yrs candidate vs 3.0 yrs required)"
  }
}
```

---

### `POST /api/match/batch`
Performs batch scoring across multiple candidate-job pairs in a single HTTP request.

---

### `GET /api/recommendations/{candidate_id}`
Retrieves personalized, ranked job postings for a candidate using **Two-Stage Vector Retrieval & Neural Feature Fusion Reranking**:
1. **Stage A**: FAISS `IndexFlatIP` retrieves top 50 semantically proximate jobs in <2ms.
2. **Stage B**: Multimodal Neural Matching Head reranks candidates incorporating ESCO/O*NET skill overlaps.
3. **Stage C**: Applies company diversity constraints and returns the top $K$ jobs.

#### Query Parameters
- `top_k` (int, default=10, min=1, max=50): Number of recommendations to return.

---

### `GET /api/job/{job_id}/match/{candidate_id}`
Computes the matching evaluation between an indexed job and candidate ID.

---

### `POST /api/feedback`
Step 26: Continuous interaction telemetry endpoint. Logs candidate actions for offline retraining dataset compilation.

#### Request Body
```json
{
  "candidate_id": "cand_py_01",
  "job_id": "job_cloud_backend_stretch",
  "interaction_type": "applied",
  "rating": 4.5,
  "notes": "Candidate proceeded to stage 2 interview"
}
```

#### Valid `interaction_type` values:
`viewed` | `saved` | `applied` | `interview` | `offer` | `rejection`
