"""
Audio augmentation pipeline built with audiomentations.

Only applied to the training split — val/test receive raw waveforms.
"""

from audiomentations import (
    AddGaussianNoise,
    Compose,
    PitchShift,
    TimeStretch,
)

from config import AugmentationConfig


def build_augmentation_pipeline(aug_cfg: AugmentationConfig) -> Compose:
    """
    Returns a callable that accepts (samples: np.ndarray, sample_rate: int)
    and returns an augmented np.ndarray of the same length.

    Each transform is applied independently with probability aug_cfg.augment_prob,
    so on average ~50 % of training clips receive each individual transform.
    """
    return Compose(
        transforms=[
            AddGaussianNoise(
                min_amplitude=0.001,
                max_amplitude=aug_cfg.noise_amplitude,
                p=aug_cfg.augment_prob,
            ),
            PitchShift(
                min_semitones=-aug_cfg.pitch_shift_semitones,
                max_semitones=aug_cfg.pitch_shift_semitones,
                p=aug_cfg.augment_prob,
            ),
            TimeStretch(
                min_rate=aug_cfg.time_stretch_rate_min,
                max_rate=aug_cfg.time_stretch_rate_max,
                p=aug_cfg.augment_prob,
                leave_length_unchanged=True,  # keeps fixed-length contract
            ),
        ]
    )
