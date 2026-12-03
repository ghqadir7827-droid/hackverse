"""
Root Evaluation CLI Entrypoint.
Runs the comprehensive 7-configuration ablation benchmark.
"""

from src.evaluation.ablation import AblationBenchmark

if __name__ == "__main__":
    benchmark = AblationBenchmark()
    benchmark.run_study()
