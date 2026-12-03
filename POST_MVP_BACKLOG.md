# Post-MVP Technical Backlog

## 1. Overview & MVP Boundary Policy
In strict compliance with **Step 28 (MVP Acceptance Rules)**, feature development is formally frozen for the Job Matching Neural Network MVP v1.0. 

The items below represent high-value enhancements deferred to post-MVP production iterations. They MUST NOT be implemented in MVP v1.0 to preserve architectural simplicity, deterministic reproducibility, and latency guarantees.

---

## 2. Deferred Technical Enhancements

### 1. Cross-Encoder Full Attention Reranking (Post-MVP Priority 1)
- **Concept**: Deploy a secondary cross-encoder (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) to perform joint cross-attention over concatenated candidate and job tokens for the final Top 10 recommendations.
- **Why Deferred**: Cross-encoders introduce quadratic attention complexity ($O(N^2)$), inflating per-pair latency to ~150ms. Our Bi-Encoder + Feature Fusion Head achieves 0.49ms per pair with a 1.0000 Macro F1 on validation splits.

### 2. Large Foundation Encoders for GPU Clusters
- **Concept**: Transition from `all-MiniLM-L6-v2` (22.7M parameters) to `all-mpnet-base-v2` (109.5M) or `BAAI/bge-large-en-v1.5` (335M).
- **Why Deferred**: Step 11 empirical benchmarking revealed `all-mpnet-base-v2` is 3.8× slower and doubles FAISS index memory without offering significant retrieval advantages when paired with our ESCO skill normalization head.

### 3. Multilingual Ontological Matching
- **Concept**: Leverage ESCO's native 27-language multilingual taxonomy to support cross-lingual matching (e.g. French candidate resume matching a German or English job specification).
- **Why Deferred**: The target MVP scope specifically requires English-language career profiles.

### 4. Continuous Online Retraining Pipeline
- **Concept**: Automatically trigger differential gradient updates from `/api/feedback` interaction logs (`data/feedback/interactions.jsonl`).
- **Why Deferred**: Continuous online learning without rigorous offline human audit introduces catastrophic forgetting and feedback loop bias. Feedback should only be consumed via scheduled offline retraining batches.

### 5. Full ESCO Graph Embedding (Graph Neural Networks)
- **Concept**: Ingest the complete ESCO knowledge graph (13,000+ skills and relationships) using Relational Graph Convolutional Networks (R-GCN) or TransE/RotatE.
- **Why Deferred**: Our hash-indexed ontological hierarchy and synonym index achieves identical exact/partial skill attribution with sub-millisecond execution.

### 6. Recruiter Behavioral Telemetry & Preference Learning
- **Concept**: Incorporate individualized recruiter click dwell-time, candidate bookmarking patterns, and interview conversion ratios into collaborative filtering embeddings.
- **Why Deferred**: MVP requires objective qualification-to-requirement compatibility, free from individual recruiter behavioral biases.
