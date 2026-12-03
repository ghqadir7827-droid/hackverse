"""
External Dataset Ingestion Pipeline.
Ingests 'cnamuangtoun/resume-job-description-fit' from data/raw/jobs/
Performs:
1. Schema normalization and label provenance tagging
2. PII sanitization (emails, phone numbers, URLs masked)
3. Skill extraction using ESCO/O*NET synonym taxonomy
4. Generation of processed dataset in data/processed/
"""

import os
import json
import time
from typing import Dict, Any, List
import pandas as pd

import sys
sys.path.insert(0, os.path.abspath("."))

from src.data.pii_removal import redact_pii
from src.skills.synonym_mapper import SynonymMapper
from src.skills.extractor import SkillExtractor


LABEL_MAPPING = {
    "Good Fit": {
        "continuous_label": 0.95,
        "fit_class": "SAFE_FIT",
        "confidence": 0.90,
    },
    "Potential Fit": {
        "continuous_label": 0.60,
        "fit_class": "STRETCH_FIT",
        "confidence": 0.85,
    },
    "No Fit": {
        "continuous_label": 0.10,
        "fit_class": "POOR_FIT",
        "confidence": 0.95,
    },
}


def ingest_external_dataset(
    train_parquet_path: str = "data/raw/jobs/train.parquet",
    test_parquet_path: str = "data/raw/jobs/test.parquet",
    output_dir: str = "data/processed",
    sample_limit: int = 1200,
) -> Dict[str, Any]:
    print("=" * 70)
    print("INGESTING EXTERNAL BENCHMARK: cnamuangtoun/resume-job-description-fit")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)
    synonym_mapper = SynonymMapper()
    extractor = SkillExtractor(synonym_mapper)

    df_train = pd.read_parquet(train_parquet_path)
    df_test = pd.read_parquet(test_parquet_path)

    print(f"Loaded raw training records: {len(df_train)}")
    print(f"Loaded raw testing records:  {len(df_test)}")

    if sample_limit and sample_limit < len(df_train):
        samples_per_label = sample_limit // 3
        subsets = []
        for lbl in df_train["label"].dropna().unique():
            lbl_df = df_train[df_train["label"] == lbl]
            n_take = min(len(lbl_df), samples_per_label)
            subsets.append(lbl_df.sample(n=n_take, random_state=42))
        df_train_sample = pd.concat(subsets).sample(frac=1, random_state=42).reset_index(drop=True)
    else:
        df_train_sample = df_train.reset_index(drop=True)

    print(f"Processing {len(df_train_sample)} train samples with PII redaction & skill extraction...")

    processed_records = []
    t0 = time.time()
    pii_redaction_count = 0

    for idx, row in df_train_sample.iterrows():
        raw_resume = str(row["resume_text"])
        raw_job = str(row["job_description_text"])
        raw_label = str(row["label"])

        # 1. PII Redaction
        clean_resume = redact_pii(raw_resume)
        clean_job = redact_pii(raw_job)

        if "[EMAIL]" in clean_resume or "[PHONE]" in clean_resume or "[LINK]" in clean_resume:
            pii_redaction_count += 1

        # 2. Skill Extraction
        cand_skills = extractor.extract_skills_from_text(clean_resume)
        job_skills = extractor.extract_skills_from_text(clean_job)

        # 3. Normalized Label Info
        meta = LABEL_MAPPING.get(raw_label, {
            "continuous_label": 0.50,
            "fit_class": "REACH_FIT",
            "confidence": 0.70,
        })

        record = {
            "pair_id": f"ext_train_{idx:05d}",
            "split": "train",
            "label_source": "dataset",
            "original_label": raw_label,
            "label": meta["continuous_label"],
            "fit_class": meta["fit_class"],
            "confidence": meta["confidence"],
            "candidate_skills": cand_skills,
            "job_required_skills": job_skills,
            "candidate_text": clean_resume,
            "job_text": clean_job,
        }
        processed_records.append(record)

    output_file = os.path.join(output_dir, "external_pairs.jsonl")
    with open(output_file, "w", encoding="utf-8") as f:
        for r in processed_records:
            f.write(json.dumps(r) + "\n")

    elapsed = time.time() - t0
    summary = {
        "dataset_name": "cnamuangtoun/resume-job-description-fit",
        "license": "Apache 2.0",
        "total_raw_train_records": len(df_train),
        "total_raw_test_records": len(df_test),
        "ingested_train_pairs": len(processed_records),
        "records_with_pii_redacted": pii_redaction_count,
        "processed_file": output_file,
        "processing_time_sec": round(elapsed, 2),
        "class_breakdown": {
            "SAFE_FIT": sum(1 for r in processed_records if r["fit_class"] == "SAFE_FIT"),
            "STRETCH_FIT": sum(1 for r in processed_records if r["fit_class"] == "STRETCH_FIT"),
            "POOR_FIT": sum(1 for r in processed_records if r["fit_class"] == "POOR_FIT"),
        },
        "avg_skills_per_candidate": round(
            float(sum(len(r["candidate_skills"]) for r in processed_records) / max(1, len(processed_records))), 2
        ),
        "avg_skills_per_job": round(
            float(sum(len(r["job_required_skills"]) for r in processed_records) / max(1, len(processed_records))), 2
        ),
    }

    summary_file = os.path.join(output_dir, "ingestion_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Ingestion Complete] Ingested {len(processed_records)} pairs in {elapsed:.2f}s.")
    print(f"PII Redactions Applied: {pii_redaction_count} records.")
    print(f"Output saved to: {output_file}")
    print(f"Summary saved to: {summary_file}")
    return summary


if __name__ == "__main__":
    ingest_external_dataset(sample_limit=1200)
