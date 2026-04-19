"""
Central configuration for SonicSense.
Override any value via environment variables or by importing and mutating cfg.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


ROOT = Path(__file__).parent

@dataclass
class DataConfig:
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    splits_dir: Path = ROOT / "data" / "splits"
    sample_rate: int = 16_000          # Wav2Vec2 expects 16 kHz
    max_duration: float = 5.0          # seconds — clips longer than this are truncated
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    # test_ratio is implicit: 1 - train - val = 0.15
    random_seed: int = 42

    # RAVDESS emotion mapping (from filename modality-vocal-emotion-... encoding)
    # emotion code → label index
    EMOTION_MAP: dict = field(default_factory=lambda: {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgusted",
        "08": "surprised",
    })
    EMOTIONS: List[str] = field(default_factory=lambda: [
        "neutral", "calm", "happy", "sad",
        "angry", "fearful", "disgusted", "surprised",
    ])
    NUM_CLASSES: int = 8


@dataclass
class AugmentationConfig:
    enabled: bool = True
    noise_amplitude: float = 0.015     # AddGaussianNoise max amplitude
    pitch_shift_semitones: float = 2.0 # ±semitones
    time_stretch_rate_min: float = 0.9
    time_stretch_rate_max: float = 1.1
    augment_prob: float = 0.5          # probability of applying each transform


@dataclass
class ModelConfig:
    pretrained_name: str = "facebook/wav2vec2-base"
    num_classes: int = 8
    dropout: float = 0.3
    # Phase-1: train only the classification head
    # Phase-2: also unfreeze the last N transformer layers
    unfreeze_last_n_layers: int = 3


@dataclass
class TrainingConfig:
    output_dir: Path = ROOT / "checkpoints"
    batch_size: int = 16
    num_workers: int = 2
    # Phase 1
    phase1_epochs: int = 10
    phase1_lr: float = 3e-4
    # Phase 2
    phase2_epochs: int = 20
    phase2_lr: float = 1e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    mixed_precision: bool = True       # fp16 on CUDA
    log_every_n_steps: int = 20
    mlflow_experiment: str = "SonicSense"
    mlflow_tracking_uri: str = str(ROOT / "mlruns")
    mlflow_ui_port: int = 5001        # port 5000 is taken by macOS AirPlay Receiver


@dataclass
class EvalConfig:
    plots_dir: Path = ROOT / "outputs" / "plots"
    reports_dir: Path = ROOT / "outputs" / "reports"
    n_worst_samples: int = 10          # misclassified samples to display


@dataclass
class AppConfig:
    model_checkpoint: Path = ROOT / "checkpoints" / "best_model.pt"
    server_name: str = "0.0.0.0"
    server_port: int = 7860
    share: bool = False                # set True for HuggingFace Spaces tunnel


# ── singleton ──────────────────────────────────────────────────────────────────
class Config:
    data = DataConfig()
    augmentation = AugmentationConfig()
    model = ModelConfig()
    training = TrainingConfig()
    eval = EvalConfig()
    app = AppConfig()


cfg = Config()
