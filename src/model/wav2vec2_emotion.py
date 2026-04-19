"""
SonicSense emotion classifier built on top of facebook/wav2vec2-base.

Architecture
------------
  Wav2Vec2Model  (pre-trained, 12 transformer layers)
       │
  Mean-pool over time  (masked — ignores padding frames)
       │
  ClassificationHead
    Linear(768 → 256) → GELU → LayerNorm → Dropout → Linear(256 → num_classes)

Fine-tuning strategy
--------------------
  Phase 1  freeze_base()         — train head only  (~1.8 M params)
  Phase 2  unfreeze_top_n(n=3)   — also unfreeze last 3 transformer layers
                                   (~28 M additional params become trainable)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

from config import ModelConfig


# ── classification head ────────────────────────────────────────────────────────

class ClassificationHead(nn.Module):
    """
    Two-layer MLP that maps a pooled 768-d Wav2Vec2 representation
    to class logits.

    Using GELU (instead of ReLU) matches the activation style used inside
    Wav2Vec2 itself, and LayerNorm before dropout stabilises training when
    the backbone is partially frozen.
    """

    def __init__(self, hidden_size: int, num_classes: int, dropout: float):
        super().__init__()
        self.dense   = nn.Linear(hidden_size, 256)
        self.act     = nn.GELU()
        self.norm    = nn.LayerNorm(256)
        self.dropout = nn.Dropout(dropout)
        self.out     = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.dropout(x)
        return self.out(x)


# ── main model ─────────────────────────────────────────────────────────────────

class SonicSenseModel(nn.Module):
    """
    Wav2Vec2 + emotion classification head.

    Args:
        model_cfg: ModelConfig dataclass instance
    """

    HIDDEN_SIZE = 768   # wav2vec2-base hidden dimension

    def __init__(self, model_cfg: ModelConfig):
        super().__init__()
        self.cfg = model_cfg

        self.backbone = Wav2Vec2Model.from_pretrained(model_cfg.pretrained_name)
        self.head = ClassificationHead(
            hidden_size=self.HIDDEN_SIZE,
            num_classes=model_cfg.num_classes,
            dropout=model_cfg.dropout,
        )

        # Start in Phase 1: only the head is trainable
        self.freeze_base()

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_values:  (B, T)  raw waveform samples, normalised by feature extractor
            attention_mask:(B, T)  1 for real frames, 0 for padding  [optional]

        Returns:
            logits: (B, num_classes)
        """
        outputs = self.backbone(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        hidden = outputs.last_hidden_state   # (B, T', 768)

        # Masked mean-pool: average only over non-padding frames
        if attention_mask is not None:
            # Wav2Vec2 downsamples ~320× — project mask to feature-map length
            feat_mask = self._get_feature_mask(attention_mask, hidden.size(1))
            feat_mask = feat_mask.unsqueeze(-1).float()   # (B, T', 1)
            pooled = (hidden * feat_mask).sum(1) / feat_mask.sum(1).clamp(min=1e-9)
        else:
            pooled = hidden.mean(dim=1)   # (B, 768)

        return self.head(pooled)

    def _get_feature_mask(
        self, attention_mask: torch.Tensor, target_len: int
    ) -> torch.Tensor:
        """
        Down-project the raw-waveform attention mask to match the length of
        Wav2Vec2's convolutional feature maps (stride ≈ 320).
        We use the model's own utility for accuracy.
        """
        # get_feat_extract_output_lengths maps raw lengths → feature lengths
        raw_lengths  = attention_mask.sum(dim=1)   # (B,)
        feat_lengths = self.backbone._get_feat_extract_output_lengths(raw_lengths)
        feat_lengths = feat_lengths.clamp(max=target_len)

        feat_mask = torch.zeros(
            attention_mask.size(0), target_len,
            dtype=torch.bool, device=attention_mask.device
        )
        for i, length in enumerate(feat_lengths):
            feat_mask[i, :length] = True
        return feat_mask

    # ── freeze / unfreeze ─────────────────────────────────────────────────────

    def freeze_base(self) -> None:
        """Phase 1 — freeze entire Wav2Vec2 backbone, train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._log_trainable("Phase 1 (head only)")

    def unfreeze_top_n(self, n: Optional[int] = None) -> None:
        """
        Phase 2 — unfreeze the last *n* transformer layers of the encoder
        (default: cfg.unfreeze_last_n_layers).  The CNN feature extractor
        stays frozen — fine-tuning it rarely helps and is expensive.
        """
        if n is None:
            n = self.cfg.unfreeze_last_n_layers

        encoder_layers = self.backbone.encoder.layers   # ModuleList, 12 items
        total = len(encoder_layers)
        cutoff = max(0, total - n)

        for i, layer in enumerate(encoder_layers):
            trainable = i >= cutoff
            for param in layer.parameters():
                param.requires_grad = trainable

        # Also unfreeze layer-norm on top of the encoder stack
        for param in self.backbone.encoder.layer_norm.parameters():
            param.requires_grad = True

        self._log_trainable(f"Phase 2 (head + top {n} transformer layers)")

    def _log_trainable(self, phase_label: str) -> None:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"  [{phase_label}]  "
            f"trainable={trainable:,} / total={total:,}  "
            f"({100*trainable/total:.1f} %)"
        )

    # ── parameter groups for the optimiser ───────────────────────────────────

    def trainable_parameter_groups(
        self, head_lr: float, backbone_lr: float
    ) -> list:
        """
        Returns two param-groups so the optimiser can apply a lower LR to the
        unfrozen backbone layers than to the freshly initialised head.
        """
        head_params     = list(self.head.parameters())
        backbone_params = [
            p for p in self.backbone.parameters() if p.requires_grad
        ]
        groups = [{"params": head_params, "lr": head_lr}]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        return groups

    # ── I/O ──────────────────────────────────────────────────────────────────

    def save(self, path: Path, extra: Optional[Dict] = None) -> None:
        """
        Save model weights + config.
        *extra* can hold epoch, best_val_acc, etc. for trainer bookkeeping.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "model_cfg":   self.cfg,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        print(f"  Checkpoint saved → {path}")

    @classmethod
    def load(cls, path: Path, model_cfg: Optional[ModelConfig] = None) -> "SonicSenseModel":
        """
        Re-create model from a checkpoint produced by .save().
        If model_cfg is omitted, the one stored in the checkpoint is used.
        """
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = model_cfg or payload["model_cfg"]
        model = cls(cfg)
        model.load_state_dict(payload["model_state"])
        print(f"  Loaded checkpoint from {path}")
        return model

    # ── convenience ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (class_indices, probabilities) — useful for inference / Gradio app.
        """
        self.eval()
        logits = self(input_values, attention_mask)
        probs  = torch.softmax(logits, dim=-1)
        preds  = probs.argmax(dim=-1)
        return preds, probs
