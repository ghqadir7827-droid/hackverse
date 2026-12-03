"""
Root Training CLI Entrypoint.
Runs end-to-end training pipeline for the Neural Matching Engine.
"""

from src.training.trainer import NeuralMatchingTrainer

if __name__ == "__main__":
    trainer = NeuralMatchingTrainer(epochs=12)
    trainer.train_pipeline()
