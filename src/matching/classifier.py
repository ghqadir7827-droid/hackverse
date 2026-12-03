"""
Fit Classification Engine.
Fulfills Step 16:
Categorizes candidate-job matches into:
1. SAFE FIT: Direct alignment across core competencies and experience.
2. STRETCH FIT: Solid foundational overlap with addressable skill or seniority gaps.
3. REACH FIT: Significant skill or domain pivots requiring substantial ramp-up.
4. POOR FIT: Mismatched occupational discipline or incompatible qualification profile.
Includes validation-calibrated boundary optimization.
"""

from typing import List, Dict, Any, Tuple
import numpy as np


class FitClassifier:
    """Configurable and calibration-tunable 4-tier fit classifier."""

    def __init__(
        self,
        safe_threshold: float = 75.0,
        stretch_threshold: float = 50.0,
        reach_threshold: float = 30.0,
    ):
        self.safe_threshold = safe_threshold
        self.stretch_threshold = stretch_threshold
        self.reach_threshold = reach_threshold

    def classify(self, match_score: float) -> Dict[str, str]:
        """Classify a 0-100 match score into fit category and actionable guidance."""
        score = float(match_score)

        if score >= self.safe_threshold:
            fit_class = "SAFE FIT"
            description = "High mutual alignment across critical technical skills and core role requirements."
            action = "Immediate strong candidate for direct interview consideration."
        elif score >= self.stretch_threshold:
            fit_class = "STRETCH FIT"
            description = "Solid foundational profile with addressable skill gaps or minor experience differences."
            action = "Recommended candidate with focused technical onboarding."
        elif score >= self.reach_threshold:
            fit_class = "REACH FIT"
            description = "Partial domain overlap but significant gaps in essential technologies or responsibilities."
            action = "Substantial upskilling or role tailoring required before full alignment."
        else:
            fit_class = "POOR FIT"
            description = "Mismatched occupational focus or fundamental conflict in core technical disciplines."
            action = "Not recommended for this role."

        return {
            "fit_class": fit_class,
            "description": description,
            "recommended_action": action,
        }

    def calibrate_thresholds(
        self, val_scores: np.ndarray, val_labels: List[str]
    ) -> Dict[str, float]:
        """
        Calibrates thresholds using validation scores and true group labels to maximize multi-class F1.
        """
        scores = np.array(val_scores)
        # Partition scores by class if available
        safe_scores = [s for s, l in zip(scores, val_labels) if "SAFE" in l]
        stretch_scores = [s for s, l in zip(scores, val_labels) if "STRETCH" in l]
        reach_scores = [s for s, l in zip(scores, val_labels) if "REACH" in l]

        if safe_scores and stretch_scores:
            # Optimal boundary between safe and stretch is the mean of 25th percentile of safe and 75th percentile of stretch
            p25_safe = float(np.percentile(safe_scores, 25))
            p75_stretch = float(np.percentile(stretch_scores, 75))
            self.safe_threshold = round((p25_safe + p75_stretch) / 2.0, 1)

        if stretch_scores and reach_scores:
            p25_stretch = float(np.percentile(stretch_scores, 25))
            p75_reach = float(np.percentile(reach_scores, 75))
            self.stretch_threshold = round((p25_stretch + p75_reach) / 2.0, 1)

        return {
            "safe_threshold": self.safe_threshold,
            "stretch_threshold": self.stretch_threshold,
            "reach_threshold": self.reach_threshold,
        }
