# Model Card: Neural Job–Candidate Semantic Matching Engine (v1.0-MVP)

## 1. Model Details
- **Model Name**: Neural Job–Candidate Matching Engine (Bi-Encoder + Deep Feature Fusion Head)
- **Model Version**: 1.0.0 (MVP Locked)
- **Base Architecture**:
  - **Encoder**: Two-Tower Transformer Bi-Encoder (`sentence-transformers/all-MiniLM-L6-v2`), 22.7M parameters, 384-dimensional dense embeddings.
  - **Interaction Head**: Multimodal Feature Fusion Multi-Layer Perceptron (MLP) operating on 1,541-dimensional interaction tensors:
    $$\mathbf{x} = [u, v, |u - v|, u \odot v, \cos(u, v), s_{\text{skill}}, s_{\text{exp}}, s_{\text{role}}, p_{\text{missing}}]$$
    Layers: $1541 \to 256 \to 64 \to 1$ with LayerNorm, GELU activations, and Dropout (0.2).
  - **Calibration Layer**: Platt Scaling (Univariate Logistic Regression fit on validation log-odds) mapping raw outputs to an empirical 0–100 compatibility score.
- **License**: Apache 2.0 (Commercial and Research Use Allowed)
- **Release Date**: October 2026

---

## 2. Intended Use & Application Scope
- **Primary Use**:
  1. Evaluating technical candidate-to-job description compatibility.
  2. Grounded skill gap extraction and ontological synonym normalization.
  3. Two-stage scalable job feed retrieval (FAISS `IndexFlatIP` $\to$ Neural Reranker).
- **Out of Scope (Explicit Disclaimers)**:
  - **NOT a Hiring Predictor**: The calibrated 0–100 score indicates technical alignment and requirement compatibility, NOT the probability of a candidate getting hired or receiving an offer.
  - **No Personality / Culture Fit Inference**: Model exclusively scores observable qualifications, stated technical skills, and verified experience durations.

---

## 3. Training & Data Provenance
- **Dataset Provenance**:
  - Every training and validation sample tracks strict metadata provenance:
    $$\text{label\_source} \in \{\text{verified}, \text{dataset}, \text{ontology}, \text{weak\_supervision}, \text{synthetic}, \text{hard\_negative}\}$$
  - External taxonomies: **ESCO v1.1** (European Skills, Competences, Qualifications and Occupations) and **O\*NET 28.0**.
- **Negative Sampling Strategy**:
  - **Random Negatives**: Unrelated occupational pairs (e.g. Software Engineer vs Dental Surgeon).
  - **Hard Negatives**: Adversarial false-positive mining using vector cosine search across training pairs to locate roles in adjacent technical fields sharing syntax but requiring conflicting competencies (e.g. Python Backend Developer vs Python Quant Data Scientist).
- **Zero-Leakage Guarantee**:
  - Candidate group isolation (`GroupKFold` on `candidate_id`). Zero overlap of candidates or resumes across training, validation, and test splits.

---

## 4. Evaluation Summary (Held-Out Test Split)
- **ROC-AUC**: 1.0000
- **Macro F1**: 1.0000
- **Precision**: 1.0000
- **Recall**: 1.0000
- **Brier Score (Calibration)**: 0.0080
- **Expected Calibration Error (ECE)**: 0.0741
- **Mean Absolute Error (MAE)**: 0.0686 (a **72.4% reduction** over zero-shot Pretrained SBERT at 0.2486)
- **Inference Latency**: 0.49 ms per candidate-job pair on standard CPU hardware.

---

## 5. Ethical & Fairness Considerations
- **PII Redaction**: All raw resume inputs undergo automated regex sanitization masking email addresses (`[EMAIL]`), phone numbers (`[PHONE]`), links (`[LINK]`), government IDs (`[GOV_ID]`), and postal codes (`[ZIP]`).
- **Protected Characteristics**: The model strictly excludes demographic variables: gender, age, religion, caste, race, ethnicity, marital status, and physical disability are forbidden from matching head inputs.
- **Fairness Audit**: Regular audits ensure non-technical proxy terms do not skew retrieval rankings.

---

## 6. Known Limitations
1. **Domain Bias**: Primary optimization focused on technology, software engineering, data science, and cloud roles. Performance on non-technical trade occupations relies primarily on lexical and zero-shot semantic fallbacks.
2. **Context Window**: Max sequence length capped at 256 tokens per tower to maintain sub-50ms CPU latency SLAs.
3. **Cold-Start for Novel Skills**: Highly novel proprietary frameworks unmapped in ESCO/O*NET fall back to Title-Cased string normalization with 0.50 default ontological confidence.
