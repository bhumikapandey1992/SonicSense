"""
DataLoader factory.

Call build_dataloaders(cfg) once at the start of training — it:
  1. Scans raw_dir for RAVDESS files
  2. Creates a stratified 70 / 15 / 15 split (reproducible via cfg.data.random_seed)
  3. Saves split indices to data/splits/ for reproducibility
  4. Wraps each split in a RAVDESSDataset + DataLoader
"""

from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor

from config import Config
from src.data.augmentation import build_augmentation_pipeline
from src.data.dataset import RAVDESSDataset


def _collate_fn(batch):
    """
    Pad input_values to the longest sequence in the batch.
    Wav2Vec2FeatureExtractor can also do this, but doing it here keeps
    the Dataset __getitem__ simple and padding-strategy-agnostic.
    """
    import torch
    import torch.nn.functional as F

    max_len = max(item["input_values"].shape[0] for item in batch)
    input_values = torch.stack(
        [F.pad(item["input_values"], (0, max_len - item["input_values"].shape[0]))
         for item in batch]
    )
    labels = torch.stack([item["label"] for item in batch])
    paths = [item["path"] for item in batch]
    return {"input_values": input_values, "labels": labels, "paths": paths}


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).

    If cached split indices exist in cfg.data.splits_dir they are reused,
    otherwise a fresh stratified split is created and saved.
    """
    data_cfg = cfg.data
    splits_dir = data_cfg.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_idx_path = splits_dir / "train.json"
    val_idx_path   = splits_dir / "val.json"
    test_idx_path  = splits_dir / "test.json"

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        cfg.model.pretrained_name,
        return_attention_mask=False,
    )

    # ── build or reload split ─────────────────────────────────────────────────
    if train_idx_path.exists() and val_idx_path.exists() and test_idx_path.exists():
        print("Loading cached split indices …")
        train_ds = RAVDESSDataset.from_split_index(
            train_idx_path, data_cfg, feature_extractor,
            augment_fn=build_augmentation_pipeline(cfg.augmentation) if cfg.augmentation.enabled else None,
        )
        val_ds = RAVDESSDataset.from_split_index(
            val_idx_path, data_cfg, feature_extractor
        )
        test_ds = RAVDESSDataset.from_split_index(
            test_idx_path, data_cfg, feature_extractor
        )
    else:
        all_files = RAVDESSDataset.scan(data_cfg.raw_dir, data_cfg)
        if not all_files:
            raise FileNotFoundError(
                f"No RAVDESS WAV files found under {data_cfg.raw_dir}.\n"
                "Run:  python -m src.data.download --method kaggle"
            )

        # Compute labels for stratification without loading audio
        all_labels = [
            data_cfg.EMOTIONS.index(data_cfg.EMOTION_MAP[p.stem.split("-")[2]])
            for p in all_files
        ]

        # Stratified 70 / 15 / 15
        rng = np.random.default_rng(data_cfg.random_seed)
        indices = np.arange(len(all_files))
        test_size  = 1.0 - data_cfg.train_ratio
        val_ratio_of_rest = data_cfg.val_ratio / test_size

        train_idx, temp_idx, train_lbl, temp_lbl = train_test_split(
            indices, all_labels,
            test_size=test_size,
            stratify=all_labels,
            random_state=data_cfg.random_seed,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1.0 - val_ratio_of_rest,
            stratify=temp_lbl,
            random_state=data_cfg.random_seed,
        )

        train_files = [all_files[i] for i in train_idx]
        val_files   = [all_files[i] for i in val_idx]
        test_files  = [all_files[i] for i in test_idx]

        aug = build_augmentation_pipeline(cfg.augmentation) if cfg.augmentation.enabled else None

        train_ds = RAVDESSDataset(train_files, data_cfg, feature_extractor, augment_fn=aug)
        val_ds   = RAVDESSDataset(val_files,   data_cfg, feature_extractor)
        test_ds  = RAVDESSDataset(test_files,  data_cfg, feature_extractor)

        # Persist indices
        train_ds.save_split_index(train_idx_path)
        val_ds.save_split_index(val_idx_path)
        test_ds.save_split_index(test_idx_path)

        _print_split_summary(train_ds, val_ds, test_ds, data_cfg.EMOTIONS)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        collate_fn=_collate_fn,
        drop_last=True,      # keeps batch norm stable on last small batch
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        collate_fn=_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        collate_fn=_collate_fn,
    )

    return train_loader, val_loader, test_loader


def _print_split_summary(train_ds, val_ds, test_ds, emotions):
    total = len(train_ds) + len(val_ds) + len(test_ds)
    print(f"\n{'='*48}")
    print(f"  Dataset split  (total={total})")
    print(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    print(f"{'='*48}")
    print(f"  {'Emotion':<12}  {'Train':>6}  {'Val':>6}  {'Test':>6}")
    print(f"  {'-'*36}")
    for emotion in emotions:
        tr = train_ds.class_counts()[emotion]
        va = val_ds.class_counts()[emotion]
        te = test_ds.class_counts()[emotion]
        print(f"  {emotion:<12}  {tr:>6}  {va:>6}  {te:>6}")
    print(f"{'='*48}\n")
