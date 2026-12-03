"""
Match Score Calibration Engine.
Fulfills Step 15:
Implements Platt Logistic Scaling and Isotonic Calibration.
Converts raw matching probability into an empirically calibrated 0–100 Match Score.
Evaluates Expected Calibration Error (ECE) and Brier Score.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


class MatchScoreCalibrator:
    """
    Calibrates raw neural matching head probabilities to match empirical validation relevance rates.
    Explicitly reflects candidate-job compatibility/relevance, NOT probability of getting hired.
    """

    def __init__(self, method: str = "platt"):
        self.method = method
        self.platt_model: Optional[LogisticRegression] = None
        self.isotonic_model: Optional[IsotonicRegression] = None
        self.is_fit = False

    def fit(self, raw_probs: np.ndarray, targets: np.ndarray):
        """Fit calibration curve on held-out validation predictions."""
        raw_probs = np.clip(raw_probs.flatten(), 1e-5, 1.0 - 1e-5)
        # Convert binary or continuous targets to binary thresholded labels for calibration fitting
        binary_targets = (targets.flatten() >= 0.60).astype(int)

        if self.method == "platt":
            # Platt scaling: fit logistic regression on log-odds
            log_odds = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            self.platt_model = LogisticRegression(C=1.0, solver="lbfgs")
            self.platt_model.fit(log_odds, binary_targets)
        else:
            self.isotonic_model = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
            self.isotonic_model.fit(raw_probs, binary_targets)

        self.is_fit = True
        return self

    def calibrate(self, raw_prob: float) -> float:
        """Calibrate a single probability into [0.0, 1.0]."""
        p = float(np.clip(raw_prob, 1e-5, 1.0 - 1e-5))
        if not self.is_fit:
            # Fallback identity calibration
            return p

        if self.method == "platt" and self.platt_model is not None:
            log_odd = np.array([[np.log(p / (1.0 - p))]])
            calibrated_p = float(self.platt_model.predict_proba(log_odd)[0, 1])
            return calibrated_p
        elif self.isotonic_model is not None:
            return float(self.isotonic_model.predict([p])[0])
        return p

    def score_and_confidence(
        self, raw_prob: float, base_confidence: float = 0.85
    ) -> Dict[str, Any]:
        """
        Returns calibrated 0-100 score, confidence, and non-employment disclaimer (Step 15).
        """
        calibrated_p = self.calibrate(raw_prob)
        match_score = round(calibrated_p * 100.0, 1)
        
        # Smooth confidence curve with continuous boundary transition
        boundary_dist = abs(calibrated_p - 0.5) * 2.0  # 0 at boundary, 1 at extremes
        smooth_dist = float(np.tanh(2.0 * boundary_dist))
        effective_conf = round(float(base_confidence * 0.7 + smooth_dist * 0.3), 2)

        return {
            "match_score": match_score,
            "confidence": effective_conf,
            "calibrated_prob": round(calibrated_p, 4),
            "raw_probability": round(raw_prob, 4),
            "disclaimer": "Calibrated score represents candidate-job compatibility/relevance, not employment outcome.",
        }

    @staticmethod
    def compute_calibration_metrics(
        probs: np.ndarray, targets: np.ndarray, n_bins: int = 10
    ) -> Dict[str, float]:
        """Calculates Brier Score and Expected Calibration Error (ECE)."""
        probs = np.clip(probs.flatten(), 0.0, 1.0)
        bin_targets = (targets.flatten() >= 0.60).astype(float)
        
        # Brier Score = Mean Squared Error of probabilities
        brier = float(np.mean((probs - bin_targets) ** 2))

        # Expected Calibration Error (ECE)
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n_total = len(probs)

        for i in range(n_bins):
            bin_mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            if np.sum(bin_mask) > 0:
                bin_acc = float(np.mean(bin_targets[bin_mask]))
                bin_conf = float(np.mean(probs[bin_mask]))
                bin_weight = np.sum(bin_mask) / n_total
                ece += bin_weight * abs(bin_acc - bin_conf)

        return {"brier_score": round(brier, 4), "ece": round(ece, 4)}
