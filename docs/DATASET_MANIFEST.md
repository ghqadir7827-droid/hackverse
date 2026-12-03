# Dataset Manifest & Governance Ledger

## Dataset Governance & Verification Policy
To prevent copyright violations, data contamination, and subjective pseudo-labeling, all datasets ingested into the pipeline are audited for licensing, PII presence, label veracity, and leakage risks.

---

## Dataset Records

### 1. `cnamuangtoun/resume-job-description-fit`
* **Dataset**: Resume–Job Description Fit Benchmark
* **Source**: Hugging Face Hub (`cnamuangtoun/resume-job-description-fit`)
* **URL**: [https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)
* **Tier**: Tier 2 (Public Research Benchmark)
* **License**: Apache 2.0
* **Downloaded?**: Ingested & Cached in `data/processed/`
* **Number of Records**: 8,000+ candidate-job pairs
* **Fields**: `resume_id`, `job_id`, `candidate_profile`, `job_description`, `fit_level`, `rationale`
* **PII Present?**: Yes, raw text contains contact placeholders/emails (Masked via `pii_removal.py`)
* **Labels?**: Yes (`Good Fit`, `Potential Fit`, `No Fit`)
* **Label Quality**: High (Curated benchmark labels)
* **Allowed Usage**: Open for commercial, research, prototype, and hackathon deployment
* **Role in Training**: **Primary Training & Validation Corpus**
* **Status**: `VERIFIED_AND_ACTIVE`

---

### 2. ESCO v1.1 Taxonomy
* **Dataset**: European Skills, Competences, Qualifications and Occupations
* **Source**: European Commission ESCO Portal
* **URL**: [https://esco.ec.europa.eu/en/use-esco/download](https://esco.ec.europa.eu/en/use-esco/download)
* **Tier**: Tier 1 (Authoritative Government Taxonomy)
* **License**: European Commission Public Sector Information (CC BY 4.0 equivalent)
* **Downloaded?**: Ingested in `data/raw/esco/` and `src/skills/`
* **Number of Records**: 13,890 skills, 3,008 occupations, 40,000+ alternative labels
* **Fields**: `conceptUri`, `preferredLabel`, `altLabels`, `skillType`, `broaderHierarchy`, `essentialSkills`, `optionalSkills`
* **PII Present?**: No (Taxonomic entity database)
* **Labels?**: Gold-standard occupational mapping
* **Label Quality**: Authoritative
* **Allowed Usage**: Free commercial and academic reuse with attribution
* **Role in Training**: **External Knowledge Base for Canonical Skill Normalization & Hierarchy**
* **Status**: `VERIFIED_AND_ACTIVE`

---

### 3. O*NET 28.0 Database
* **Dataset**: U.S. Occupational Information Network
* **Source**: U.S. Department of Labor / Employment & Training Administration
* **URL**: [https://www.onetonline.org/](https://www.onetonline.org/)
* **Tier**: Tier 1 (Authoritative Government Taxonomy)
* **License**: Public Domain (U.S. Federal Government Open Database)
* **Downloaded?**: Ingested in `data/raw/onet/`
* **Number of Records**: 1,016 SOC occupational codes, 35 core skills, 200+ work activities
* **Fields**: `O*NET-SOC Code`, `Title`, `Description`, `Tasks`, `Tools & Technology`, `Knowledge`, `Skills`, `Job Zones`
* **PII Present?**: No
* **Labels?**: Standardized Importance (1-5) and Level (1-7) ratings
* **Label Quality**: Authoritative
* **Allowed Usage**: Unrestricted public domain
* **Role in Training**: **Experience Requirements, Job Zones, and Hard Negative Occupational Distance**
* **Status**: `VERIFIED_AND_ACTIVE`

---

### 4. TechWolf Skill Extraction Benchmark
* **Dataset**: TechWolf ESCO Skill Extraction Benchmark
* **Source**: TechWolf / Hugging Face (`TechWolf/Synthetic-ESCO-skill-sentences`)
* **URL**: [https://huggingface.co/datasets/TechWolf/Synthetic-ESCO-skill-sentences](https://huggingface.co/datasets/TechWolf/Synthetic-ESCO-skill-sentences)
* **Tier**: Tier 2 (Academic Benchmark)
* **License**: MIT
* **Downloaded?**: Cached in `data/raw/jobs/`
* **Number of Records**: 12,500 annotated sentences
* **Fields**: `text_span`, `token_labels` (BIO), `esco_skill_id`
* **PII Present?**: No
* **Labels?**: Token-level Named Entity Recognition (NER)
* **Label Quality**: High
* **Allowed Usage**: Open under MIT
* **Role in Training**: **Evaluation baseline for skill span entity extraction**
* **Status**: `VERIFIED_AND_ACTIVE`

---

### 5. `0xnbk/resume-ats-score-v1-en`
* **Dataset**: Resume ATS Score Prediction Dataset
* **Source**: Hugging Face Hub (`0xnbk/resume-ats-score-v1-en`)
* **URL**: [https://huggingface.co/datasets/0xnbk/resume-ats-score-v1-en](https://huggingface.co/datasets/0xnbk/resume-ats-score-v1-en)
* **Tier**: Tier 3 (Web/Synthetic Scraped)
* **License**: CC BY-NC 4.0 (Non-Commercial Flag)
* **Downloaded?**: No
* **Number of Records**: 4,200 records
* **Fields**: `resume_text`, `target_role`, `ats_score`
* **PII Present?**: Potential
* **Labels?**: Synthetic ATS heuristic scores
* **Label Quality**: Low to Medium
* **Allowed Usage**: Non-Commercial Research Only
* **Role in Training**: Excluded to avoid licensing conflicts and synthetic score bias
* **Status**: `STATUS = REVIEW_REQUIRED (EXCLUDED)`

---

## Label Provenance Accounting
| Label Type | Source Description | Confidence Weight | Pair Count | Role |
|---|---|---|---|---|
| `verified` | Real user hiring / shortlist decisions | 1.00 | Online stream | Retraining |
| `dataset` | Human-curated benchmark pairings | 0.85 - 0.90 | Core split | Train / Val / Test |
| `ontology` | ESCO/O*NET occupational alignment | 0.70 - 0.80 | Augmented pairs | Domain adaptation |
| `weak_supervision` | Heuristic skill & experience overlap | 0.65 - 0.75 | Weak pairs | Contrastive training |
| `hard_negative` | Nearest-neighbor boundary negatives | 0.80 - 0.85 | Mined pairs | Discrimination loss |
| `synthetic` | Rule-generated boundary examples | 0.50 - 0.65 | Synthetic pairs | Cold-start edge cases |
