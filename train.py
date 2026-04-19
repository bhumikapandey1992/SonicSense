"""
Entry point for training SonicSense.

Usage (local):
    python train.py

Usage (Colab / script with overrides):
    python train.py --phase1_epochs 5 --phase2_epochs 10 --batch_size 8
"""

import argparse

from config import cfg
from src.data.dataloader import build_dataloaders
from src.model.wav2vec2_emotion import SonicSenseModel
from src.training.trainer import Trainer


def parse_args():
    p = argparse.ArgumentParser(description="Train SonicSense emotion classifier")
    p.add_argument("--phase1_epochs", type=int, default=None)
    p.add_argument("--phase2_epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--phase1_lr", type=float, default=None)
    p.add_argument("--phase2_lr", type=float, default=None)
    p.add_argument("--no_aug", action="store_true", help="Disable augmentation")
    return p.parse_args()


def main():
    args = parse_args()

    # Apply CLI overrides to cfg
    if args.phase1_epochs:
        cfg.training.phase1_epochs = args.phase1_epochs
    if args.phase2_epochs:
        cfg.training.phase2_epochs = args.phase2_epochs
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.phase1_lr:
        cfg.training.phase1_lr = args.phase1_lr
    if args.phase2_lr:
        cfg.training.phase2_lr = args.phase2_lr
    if args.no_aug:
        cfg.augmentation.enabled = False

    train_loader, val_loader, _ = build_dataloaders(cfg)
    model = SonicSenseModel(cfg.model)
    trainer = Trainer(model, train_loader, val_loader, cfg)
    trainer.run()


if __name__ == "__main__":
    main()
