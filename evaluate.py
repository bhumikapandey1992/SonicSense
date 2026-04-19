"""
Entry point for evaluating SonicSense on the held-out test set.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pt
"""

import argparse

from config import cfg
from src.data.dataloader import build_dataloaders
from src.model.wav2vec2_emotion import SonicSenseModel
from src.evaluation.evaluator import Evaluator


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate SonicSense")
    p.add_argument("--checkpoint", type=str, default=str(cfg.app.model_checkpoint))
    return p.parse_args()


def main():
    args = parse_args()
    _, _, test_loader = build_dataloaders(cfg)
    model = SonicSenseModel.load(args.checkpoint, cfg.model)
    evaluator = Evaluator(model, test_loader, cfg)
    evaluator.run()


if __name__ == "__main__":
    main()
