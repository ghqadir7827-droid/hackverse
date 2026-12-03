# Machine-Readable Project Research Reference

## 1. Overview & Architecture Baseline
* **System**: AI-Driven Neural Job–Candidate Semantic Matching Engine
* **Core Philosophy**: Genuine semantic relationship learning between structured Candidate Profiles ($C$) and Job Requisitions ($J$), replacing keyword overlap with dense vector representation, ontology-grounded skill mapping, contrastive bi-encoder fine-tuning, and a neural interaction head.
* **Core Architecture**:
  ```text
  Job and Resume Corpora
          ↓
  Preprocess / Parse (PII Strip, Bias Audit, Deduplication)
          ↓
  Structured Profiles & Job Postings
          ↓
  Skill Extraction & Normalization (ESCO v1.1 & O*NET 28.0)
          ↓
  Embedding Model (Sentence-Transformers Bi-Encoder)
          ↓
  Vector Store / Retrieval (FAISS IndexFlatIP)
          ↓
  Neural Matching Head (MLP Interaction Layer)
          ↓
  Match Score (Calibrated 0–100)
          ↓
  Fit Classification (SAFE, STRETCH, REACH, POOR)
          ↓
  Personalized Job Feed (Two-Stage Reranking)
          ↓
  Feedback / Retraining (Offline Scheduled Queue)
  ```

---

## 2. Recommended Datasets & Inventory

### Primary Training Corpus: `cnamuangtoun/resume-job-description-fit`
* **URL**: `https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit`
* **License**: Apache 2.0 / Open Access Research
* **Size / Records**: ~35 MB, 8,000+ paired instances
* **Fields**: `resume_id`, `job_id`, `candidate_profile` (summary, skills, experience, education), `job_description` (title, requirements, responsibilities, qualifications), `fit_level` (Good Fit, Potential Fit, No Fit), `annotator_rationale`
* **Limitations**: Uncurated random splitting leads to candidate overlap. Requires strict `GroupKFold` candidate-level grouping to prevent train/test leakage.
* **Role**: Primary pairwise candidate-job matching dataset.

### External Knowledge Source A: ESCO v1.1
* **URL**: `https://esco.ec.europa.eu/en/use-esco/download`
* **License**: European Commission Public Sector Information (CC BY 4.0 equivalent)
* **Size / Records**: 120 MB; 3,008 occupations, 13,890 skills/competences, 40,000+ aliases
* **Fields**: `conceptUri`, `preferredLabel`, `altLabels`, `skillType`, `broaderHierarchy`, `essentialSkills`, `optionalSkills`
* **Usage**: Canonical skill normalization, alias resolution (`JS` → `JavaScript`), and taxonomic category mapping.

### External Knowledge Source B: O*NET 28.0
* **URL**: `https://www.onetonline.org/`
* **License**: U.S. Department of Labor Public Domain (Open Database License)
* **Size / Records**: 85 MB; 1,016 occupational codes (SOC), 35 core skills, 200+ work activities
* **Fields**: `O*NET-SOC Code`, `Title`, `Description`, `Tasks`, `Tools & Technology`, `Knowledge`, `Skills`, `Education Requirements`, `Job Zones`
* **Usage**: Experience / Job Zone mapping, seniority thresholds, occupational distance for hard negatives.

### Tokenization & Entity Extraction: TechWolf Skill Benchmark
* **URL**: `https://huggingface.co/datasets/TechWolf/Synthetic-ESCO-skill-sentences`
* **License**: MIT
* **Size / Records**: 14 MB; 12,500 annotated sentences
* **Fields**: `text_span`, `token_labels` (BIO format), `esco_skill_id`
* **Usage**: Skill entity span extraction baseline.

### Scraped / Web Datasets Flagged for Review
* **`0xnbk/resume-ats-score-v1-en`**: CC BY-NC 4.0 (`STATUS: REVIEW_REQUIRED` due to non-commercial license and synthetic score bias).

---

## 3. Label Provenance & Research Constraint
Because open datasets containing large numbers of true recruiter hiring decisions are scarce, pseudo-labels must never masquerade as ground truth. Every pair must specify:
```json
{
  "label_source": "verified | dataset | ontology | weak_supervision | synthetic | hard_negative",
  "confidence": 0.85
}
```
* `verified`: Direct recruiter shortlist or accepted application outcome ($confidence \approx 0.95 - 1.0$)
* `dataset`: Annotator-reviewed benchmark pair ($confidence \approx 0.85 - 0.90$)
* `ontology`: Derived from ESCO/O*NET occupational overlap ($confidence \approx 0.70 - 0.80$)
* `weak_supervision`: Heuristic skill & experience match ($confidence \approx 0.60 - 0.75$)
* `hard_negative`: Vocabulary-sharing boundary negative mined via nearest-neighbor search ($confidence \approx 0.80 - 0.90$)
* `synthetic`: Rule-generated negative/positive ($confidence \approx 0.50 - 0.70$)

---

## 4. Recommended Embedding Models
1. **Model A (Baseline / Fast Deployment)**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, 22M params, 5× lower latency, low CPU/GPU memory footprint, ideal for hackathon MVP).
2. **Model B (High Semantic Density)**: `BAAI/bge-small-en-v1.5` (384-dim, leading MTEB retrieval performance).
3. **Model C (Strong Document Context)**: `sentence-transformers/all-mpnet-base-v2` (768-dim, higher capacity, higher latency).

---

## 5. Negative Sampling Strategy
* **Level 1 (Random Negatives)**: Distinct occupations (e.g. Software Engineer vs Dentist). Used for initial contrastive warm-up.
* **Level 2 (Semi-Hard Negatives)**: Similar industry but diverging technical domain (e.g. Backend Dev vs UI/UX Designer).
* **Level 3 (Hard Negatives)**: Vocabulary-sharing boundary cases (e.g. Python Backend Developer vs Python Data Analyst vs Java Backend Developer vs Python ML Engineer). Mined via nearest neighbors in embedding space where surface similarity is high but required core competencies diverge.

---

## 6. Matching Architecture & Feature Fusion
$$u = \text{Encoder}(C), \quad v = \text{Encoder}(J)$$
$$\text{Interaction Vector} = \left[ |u - v|, \, u \odot v, \, \cos(u, v) \right] \in \mathbb{R}^{2d + 1}$$
$$\text{Structured Features} = \left[ \text{SkillScore}, \, \text{ExpRatio}, \, \text{EduScore}, \, \text{RoleSim} \right] \in \mathbb{R}^4$$
$$\hat{y} = \text{MLP}\left( [\text{Interaction Vector}, \, \text{Structured Features}] \right) \in [0, 1]$$

---

## 7. Evaluation Metrics & Baselines
* **Baselines**:
  1. Skill Overlap (Jaccard)
  2. TF-IDF Cosine Similarity
  3. Okapi BM25 Lexical Score
  4. Pretrained Sentence-Transformer Cosine
* **Metrics**:
  * Retrieval: Recall@5, Recall@10, MRR, NDCG@5, NDCG@10
  * Classification: Precision, Recall, F1, ROC-AUC
  * Calibration: Expected Calibration Error (ECE), Brier Score
  * Ranking/Regression: Spearman Rank Correlation, MAE

---

## 8. Infrastructure Recommendations
* **Runtime**: Python 3.10+ with PyTorch 2.2+, Transformers, Sentence-Transformers, Scikit-Learn, FAISS (CPU/GPU).
* **Vector Store**: FAISS `IndexFlatIP` for inner-product cosine search on L2-normalized embeddings.
* **API**: FastAPI with Uvicorn for asynchronous, low-latency microservice inference.
* **Deduplication**: MinHash unigram + bigram Jaccard and embedding cosine clustering.
