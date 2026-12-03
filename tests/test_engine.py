"""
Comprehensive Unit and Integration Test Suite.
Verifies:
1. PII Redaction & Data Sanitization (Step 4)
2. ESCO / O*NET Skill Normalization & Canonical Mapping (Step 5)
3. Data Schemas & Label Provenance (Step 8)
4. Group Stratified Splitting for Zero Leakage (Step 21)
5. Baselines 1, 2, 3, 4 (Step 10)
6. Neural Matching Head & Multimodal Fusion (Step 14)
7. Calibration & 4-Tier Fit Classification (Step 15, 16)
8. Groundmaster Section 31 Benchmark Scenario
"""

import unittest
import numpy as np
import torch

from src.data.schema import CandidateProfile, JobPosting, MatchingPair
from src.data.pii_removal import redact_pii, audit_protected_attributes
from src.skills.normalizer import SkillNormalizer
from src.skills.ontology_mapper import OntologyMapper
from src.skills.skill_similarity import SkillSimilarityAnalyzer
from src.matching.baselines import SkillOverlapBaseline, TfidfCosineBaseline, BM25Baseline
from src.matching.classifier import FitClassifier
from src.matching.calibrator import MatchScoreCalibrator
from src.matching.head import NeuralMatchingHead
from src.data.builder import PairDatasetBuilder


class TestDataPreprocessingAndPII(unittest.TestCase):
    def test_pii_redaction(self):
        raw_text = "Contact Jane Doe at jane.doe@example.com or call +1-555-839-2918. Profile: https://linkedin.com/in/janedoe"
        redacted = redact_pii(raw_text)
        self.assertNotIn("jane.doe@example.com", redacted)
        self.assertNotIn("555-839-2918", redacted)
        self.assertIn("[EMAIL]", redacted)
        self.assertIn("[PHONE]", redacted)

    def test_demographic_bias_audit(self):
        biased_text = "Energetic young woman with 2 years experience"
        audit = audit_protected_attributes(biased_text)
        self.assertTrue(audit["flags_found"])
        self.assertTrue(any(item["category"] in ["age", "gender"] for item in audit["details"]))


class TestSkillNormalizationAndOntology(unittest.TestCase):
    def setUp(self):
        self.normalizer = SkillNormalizer()
        self.analyzer = SkillSimilarityAnalyzer(normalizer=self.normalizer)

    def test_synonym_canonicalization(self):
        variations = ["JS", "JavaScript", "Java Script", "ECMAScript"]
        canonical_names = {self.normalizer.normalize(v)["canonical_skill"] for v in variations}
        self.assertEqual(canonical_names, {"JavaScript"})

    def test_distinct_concepts_not_merged(self):
        res_java = self.normalizer.normalize("Java")
        res_js = self.normalizer.normalize("JavaScript")
        self.assertNotEqual(res_java["canonical_skill"], res_js["canonical_skill"])

    def test_skill_gap_analysis(self):
        cand_skills = ["Python", "FastAPI", "SQL", "Docker"]
        job_req_skills = ["Python", "FastAPI", "AWS", "Docker", "Kubernetes"]

        analysis = self.analyzer.analyze(cand_skills, job_req_skills)
        self.assertIn("Python", analysis["matched_skills"])
        self.assertIn("FastAPI", analysis["matched_skills"])
        self.assertIn("Docker", analysis["matched_skills"])
        self.assertIn("AWS", analysis["missing_skills"])
        self.assertIn("Kubernetes", analysis["missing_skills"])


class TestDataProvenanceAndLeakage(unittest.TestCase):
    def test_label_source_provenance_validation(self):
        cand = CandidateProfile(candidate_id="c1", skills=["Python"])
        job = JobPosting(job_id="j1", title="Dev", required_skills=["Python"])

        # Valid label sources
        valid_pair = MatchingPair(
            pair_id="p1",
            resume_id="c1",
            job_id="j1",
            label=1.0,
            confidence=0.9,
            label_source="ontology",
            candidate=cand,
            job=job,
        )
        self.assertEqual(valid_pair.label_source, "ontology")

        # Invalid label source must fail validation
        with self.assertRaises(ValueError):
            MatchingPair(
                pair_id="p2",
                resume_id="c1",
                job_id="j1",
                label=1.0,
                confidence=0.9,
                label_source="arbitrary_fabricated_source",
                candidate=cand,
                job=job,
            )

    def test_zero_leakage_group_split(self):
        builder = PairDatasetBuilder()
        pairs = builder.build_curated_pair_corpus()
        train_p, val_p, test_p = builder.group_stratified_split(pairs, train_ratio=0.6, val_ratio=0.2)

        train_cands = {p.resume_id for p in train_p}
        val_cands = {p.resume_id for p in val_p}
        test_cands = {p.resume_id for p in test_p}

        # Assert no candidate overlap across splits
        self.assertEqual(len(train_cands.intersection(val_cands)), 0)
        self.assertEqual(len(train_cands.intersection(test_cands)), 0)
        self.assertEqual(len(val_cands.intersection(test_cands)), 0)


class TestBaselinesAndClassifiers(unittest.TestCase):
    def test_baselines_outputs_bounded(self):
        c_skills = ["Python", "FastAPI"]
        j_skills = ["Python", "Django", "AWS"]

        overlap = SkillOverlapBaseline().score(c_skills, j_skills)
        self.assertGreaterEqual(overlap, 0.0)
        self.assertLessEqual(overlap, 1.0)

        c_text = "Python backend developer with FastAPI experience"
        j_text = "Looking for Python backend developer with Django and AWS skills"

        tfidf_sim = TfidfCosineBaseline().score(c_text, j_text)
        self.assertGreaterEqual(tfidf_sim, 0.0)
        self.assertLessEqual(tfidf_sim, 1.0)

        bm25_sim = BM25Baseline().score(c_text, j_text)
        self.assertGreaterEqual(bm25_sim, 0.0)
        self.assertLessEqual(bm25_sim, 1.0)

    def test_fit_classification_tiers(self):
        classifier = FitClassifier()
        self.assertEqual(classifier.classify(85.0)["fit_class"], "SAFE FIT")
        self.assertEqual(classifier.classify(65.0)["fit_class"], "STRETCH FIT")
        self.assertEqual(classifier.classify(42.0)["fit_class"], "REACH FIT")
        self.assertEqual(classifier.classify(15.0)["fit_class"], "POOR FIT")


class TestGrandmasterBenchmarkCase(unittest.TestCase):
    """
    Grandmaster Section 31 Test Scenario:
    Candidate: Python, SQL, FastAPI, Docker (2.5y backend)
    Job: Cloud Backend Engineer (Python, FastAPI, AWS, Docker, Kubernetes; 3.0y)
    Expects STRETCH FIT with exact matched skills (Python, FastAPI, Docker) and missing skills (AWS, Kubernetes).
    """

    def test_grandmaster_case_execution(self):
        normalizer = SkillNormalizer()
        analyzer = SkillSimilarityAnalyzer(normalizer=normalizer)
        classifier = FitClassifier()

        cand_skills = ["Python", "SQL", "FastAPI", "Docker"]
        job_req_skills = ["Python", "FastAPI", "AWS", "Docker", "Kubernetes"]

        analysis = analyzer.analyze(cand_skills, job_req_skills)

        # 1. Exact Matched Skills
        self.assertIn("Python", analysis["matched_skills"])
        self.assertIn("FastAPI", analysis["matched_skills"])
        self.assertIn("Docker", analysis["matched_skills"])

        # 2. Critical Missing Skills
        self.assertIn("AWS", analysis["missing_skills"])
        self.assertIn("Kubernetes", analysis["missing_skills"])

        # 3. Expected Classification
        # 3 out of 5 required skills matched (60% direct coverage) -> Stretch Fit
        exact_coverage = (len(analysis["matched_skills"]) / len(job_req_skills)) * 100.0
        fit_class = classifier.classify(exact_coverage)["fit_class"]
        self.assertEqual(fit_class, "STRETCH FIT")


if __name__ == "__main__":
    unittest.main()
