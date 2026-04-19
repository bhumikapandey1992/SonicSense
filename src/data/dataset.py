"""
PyTorch Dataset for the RAVDESS corpus.

RAVDESS filename convention (7 fields separated by '-'):
    Modality - VocalChannel - Emotion - Intensity - Statement - Repetition - Actor
    e.g.  03-01-06-01-02-01-12.wav
                  ^^
                  emotion code (01-08) — index 2 (0-based)

Only Audio-only speech files (Modality == "03") are included.
Song files (Modality == "02") are silently skipped.
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset
from transformers import Wav2Vec2FeatureExtractor

from config import DataConfig


# ── helpers ────────────────────────────────────────────────────────────────────

def _parse_label(filepath: Path, emotion_map: Dict[str, str], emotions: List[str]) -> int:
    """Extract integer class index from a RAVDESS filename."""
    parts = filepath.stem.split("-")
    if len(parts) < 3:
        raise ValueError(f"Unexpected filename format: {filepath.name}")
    emotion_code = parts[2]
    emotion_name = emotion_map[emotion_code]
    return emotions.index(emotion_name)


def _scan_files(raw_dir: Path, emotion_map: Dict[str, str]) -> List[Path]:
    """Recursively collect all valid RAVDESS speech WAV files."""
    files = []
    for wav in sorted(raw_dir.rglob("*.wav")):
        parts = wav.stem.split("-")
        if len(parts) < 3:
            continue
        modality = parts[0]
        emotion_code = parts[2]
        if modality != "03":        # skip song files
            continue
        if emotion_code not in emotion_map:
            continue
        files.append(wav)
    return files


def _load_and_resample(
    path: Path, target_sr: int
) -> Tuple[np.ndarray, int]:
    """Load a WAV file and resample to target_sr. Returns (mono_float32_array, sr)."""
    waveform, sr = torchaudio.load(str(path))
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0).numpy().astype(np.float32), target_sr


def _pad_or_truncate(array: np.ndarray, max_samples: int) -> np.ndarray:
    """Ensure a fixed-length 1-D array by zero-padding or centre-cropping."""
    length = array.shape[0]
    if length >= max_samples:
        start = (length - max_samples) // 2
        return array[start : start + max_samples]
    pad = max_samples - length
    return np.pad(array, (0, pad), mode="constant")


# ── dataset ────────────────────────────────────────────────────────────────────

class RAVDESSDataset(Dataset):
    """
    Args:
        file_paths:   list of Path objects pointing to .wav files
        data_cfg:     DataConfig (sample_rate, max_duration, emotion mappings)
        feature_extractor: Wav2Vec2FeatureExtractor — handles normalisation
        augment_fn:   optional callable (np.ndarray, int) → np.ndarray (train only)
    """

    def __init__(
        self,
        file_paths: List[Path],
        data_cfg: DataConfig,
        feature_extractor: Wav2Vec2FeatureExtractor,
        augment_fn: Optional[Callable] = None,
    ):
        self.files = file_paths
        self.cfg = data_cfg
        self.feature_extractor = feature_extractor
        self.augment_fn = augment_fn
        self.max_samples = int(data_cfg.sample_rate * data_cfg.max_duration)

        # Pre-compute labels (fast — no audio I/O)
        self.labels: List[int] = [
            _parse_label(p, data_cfg.EMOTION_MAP, data_cfg.EMOTIONS)
            for p in self.files
        ]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.files[idx]
        label = self.labels[idx]

        audio, sr = _load_and_resample(path, self.cfg.sample_rate)
        audio = _pad_or_truncate(audio, self.max_samples)

        if self.augment_fn is not None:
            audio = self.augment_fn(samples=audio, sample_rate=sr)

        # Wav2Vec2FeatureExtractor returns a dict with 'input_values'
        inputs = self.feature_extractor(
            audio,
            sampling_rate=self.cfg.sample_rate,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs["input_values"].squeeze(0)  # (T,)

        return {
            "input_values": input_values,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }

    # ── class utilities ────────────────────────────────────────────────────────

    @classmethod
    def scan(cls, raw_dir: Path, data_cfg: DataConfig) -> List[Path]:
        """Return all valid file paths under raw_dir (no audio loaded)."""
        return _scan_files(raw_dir, data_cfg.EMOTION_MAP)

    def label_names(self) -> List[str]:
        return [self.cfg.EMOTIONS[l] for l in self.labels]

    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {e: 0 for e in self.cfg.EMOTIONS}
        for l in self.labels:
            counts[self.cfg.EMOTIONS[l]] += 1
        return counts

    def save_split_index(self, save_path: Path) -> None:
        """Persist file paths so splits are reproducible across runs."""
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump([str(p) for p in self.files], f, indent=2)

    @classmethod
    def from_split_index(
        cls,
        index_path: Path,
        data_cfg: DataConfig,
        feature_extractor: Wav2Vec2FeatureExtractor,
        augment_fn: Optional[Callable] = None,
    ) -> "RAVDESSDataset":
        """Re-create a dataset from a saved index file."""
        with open(index_path) as f:
            paths = [Path(p) for p in json.load(f)]
        return cls(paths, data_cfg, feature_extractor, augment_fn)
