"""
Two-phase training loop for SonicSense.

Phase 1 — head only (backbone frozen):
    Trains the ClassificationHead rapidly with a higher LR.
    Converges in ~10 epochs; gives a solid starting point for Phase 2.

Phase 2 — head + top-N transformer layers:
    Unfreezes the last cfg.model.unfreeze_last_n_layers encoder layers.
    Uses a lower LR on the backbone params to avoid catastrophic forgetting.
    Runs for cfg.training.phase2_epochs.

MLflow is used for all experiment tracking.  Run `mlflow ui` in the project
root to inspect runs in a browser.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlflow
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from src.model.wav2vec2_emotion import SonicSenseModel
from src.training.metrics import (
    PredictionStore,
    RunningMeter,
    classification_report_str,
    compute_metrics,
)


class Trainer:
    """
    Orchestrates the two-phase fine-tuning of SonicSenseModel.

    Args:
        model:        SonicSenseModel instance (already in Phase 1 freeze state)
        train_loader: DataLoader for the training split
        val_loader:   DataLoader for the validation split
        cfg:          global Config
    """

    def __init__(
        self,
        model: SonicSenseModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Config,
    ):
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.t_cfg        = cfg.training
        self.class_names  = cfg.data.EMOTIONS

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"  Training on: {self.device}")

        self.scaler       = GradScaler(enabled=self.t_cfg.mixed_precision and self.device.type == "cuda")
        self.criterion    = nn.CrossEntropyLoss(label_smoothing=0.1)

        self.best_val_acc = 0.0
        self.best_ckpt    = Path(self.t_cfg.output_dir) / "best_model.pt"

    # ── public entry point ────────────────────────────────────────────────────

    def run(self) -> None:
        """Run Phase 1 then Phase 2 inside a single MLflow run."""
        mlflow.set_tracking_uri(self.t_cfg.mlflow_tracking_uri)
        mlflow.set_experiment(self.t_cfg.mlflow_experiment)

        with mlflow.start_run(run_name="sonicsense_finetune") as run:
            self._log_params()
            print(f"\n  MLflow run id: {run.info.run_id}")

            # ── Phase 1 ──────────────────────────────────────────────────────
            print("\n" + "="*56)
            print("  PHASE 1 — training classification head only")
            print("="*56)
            optimizer, scheduler = self._build_optimizer(
                head_lr=self.t_cfg.phase1_lr,
                backbone_lr=0.0,           # backbone frozen — param group not added
                num_epochs=self.t_cfg.phase1_epochs,
            )
            self._run_phase(
                phase=1,
                num_epochs=self.t_cfg.phase1_epochs,
                optimizer=optimizer,
                scheduler=scheduler,
            )

            # ── Phase 2 ──────────────────────────────────────────────────────
            print("\n" + "="*56)
            print(f"  PHASE 2 — unfreezing top {self.cfg.model.unfreeze_last_n_layers} transformer layers")
            print("="*56)
            self.model.unfreeze_top_n()
            optimizer, scheduler = self._build_optimizer(
                head_lr=self.t_cfg.phase2_lr * 10,    # head still gets a higher LR
                backbone_lr=self.t_cfg.phase2_lr,
                num_epochs=self.t_cfg.phase2_epochs,
            )
            self._run_phase(
                phase=2,
                num_epochs=self.t_cfg.phase2_epochs,
                optimizer=optimizer,
                scheduler=scheduler,
            )

            print(f"\n  Training complete.  Best val accuracy: {self.best_val_acc:.4f}")
            print(f"  Best checkpoint  → {self.best_ckpt}")
            mlflow.log_metric("best_val_accuracy", self.best_val_acc)

    # ── phase runner ──────────────────────────────────────────────────────────

    def _run_phase(
        self,
        phase: int,
        num_epochs: int,
        optimizer: AdamW,
        scheduler: CosineAnnealingLR,
    ) -> None:
        global_step = 0

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()

            train_loss, train_metrics, global_step = self._train_epoch(
                epoch, num_epochs, optimizer, global_step
            )
            val_loss, val_metrics = self._val_epoch(epoch)
            scheduler.step()

            elapsed = time.time() - t0
            self._print_epoch(phase, epoch, num_epochs, train_loss, val_loss,
                              train_metrics, val_metrics, elapsed)

            # Log to MLflow
            step_tag = f"p{phase}_epoch_{epoch}"
            mlflow.log_metrics({
                f"p{phase}/train_loss":     train_loss,
                f"p{phase}/val_loss":       val_loss,
                f"p{phase}/train_accuracy": train_metrics["accuracy"],
                f"p{phase}/val_accuracy":   val_metrics["accuracy"],
                f"p{phase}/train_f1_macro": train_metrics["f1_macro"],
                f"p{phase}/val_f1_macro":   val_metrics["f1_macro"],
                f"p{phase}/lr":             scheduler.get_last_lr()[0],
            }, step=epoch + (phase - 1) * 100)

            # Save best
            val_acc = val_metrics["accuracy"]
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.model.save(
                    self.best_ckpt,
                    extra={"epoch": epoch, "phase": phase, "val_accuracy": val_acc},
                )
                mlflow.log_artifact(str(self.best_ckpt))

    # ── epoch runners ─────────────────────────────────────────────────────────

    def _train_epoch(
        self,
        epoch: int,
        total_epochs: int,
        optimizer: AdamW,
        global_step: int,
    ) -> Tuple[float, Dict, int]:
        self.model.train()
        loss_meter = RunningMeter("loss")
        pred_store = PredictionStore()

        pbar = tqdm(
            self.train_loader,
            desc=f"  train {epoch}/{total_epochs}",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in pbar:
            input_values = batch["input_values"].to(self.device)
            labels       = batch["labels"].to(self.device)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(input_values)
                loss   = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.t_cfg.grad_clip
            )
            self.scaler.step(optimizer)
            self.scaler.update()

            bs = labels.size(0)
            loss_meter.update(loss.item(), bs)
            preds = logits.detach().argmax(dim=-1).cpu().tolist()
            pred_store.update(preds, labels.cpu().tolist())

            global_step += 1
            if global_step % self.t_cfg.log_every_n_steps == 0:
                pbar.set_postfix(loss=f"{loss_meter.avg:.4f}")

        metrics = compute_metrics(pred_store.preds, pred_store.labels, self.class_names)
        return loss_meter.avg, metrics, global_step

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> Tuple[float, Dict]:
        self.model.eval()
        loss_meter = RunningMeter("loss")
        pred_store = PredictionStore()

        for batch in tqdm(self.val_loader, desc=f"  val   {epoch}", leave=False, dynamic_ncols=True):
            input_values = batch["input_values"].to(self.device)
            labels       = batch["labels"].to(self.device)

            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(input_values)
                loss   = self.criterion(logits, labels)

            loss_meter.update(loss.item(), labels.size(0))
            preds = logits.argmax(dim=-1).cpu().tolist()
            pred_store.update(preds, labels.cpu().tolist())

        metrics = compute_metrics(pred_store.preds, pred_store.labels, self.class_names)

        # Print full classification report at the end of each val epoch
        report = classification_report_str(
            pred_store.preds, pred_store.labels, self.class_names
        )
        print(f"\n{report}")

        return loss_meter.avg, metrics

    # ── optimiser / scheduler factory ─────────────────────────────────────────

    def _build_optimizer(
        self,
        head_lr: float,
        backbone_lr: float,
        num_epochs: int,
    ) -> Tuple[AdamW, CosineAnnealingLR]:
        param_groups = self.model.trainable_parameter_groups(
            head_lr=head_lr,
            backbone_lr=backbone_lr,
        )
        optimizer = AdamW(
            param_groups,
            weight_decay=self.t_cfg.weight_decay,
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=1e-7,
        )
        return optimizer, scheduler

    # ── logging helpers ───────────────────────────────────────────────────────

    def _log_params(self) -> None:
        mlflow.log_params({
            "pretrained_model":      self.cfg.model.pretrained_name,
            "num_classes":           self.cfg.model.num_classes,
            "dropout":               self.cfg.model.dropout,
            "unfreeze_last_n":       self.cfg.model.unfreeze_last_n_layers,
            "phase1_epochs":         self.t_cfg.phase1_epochs,
            "phase2_epochs":         self.t_cfg.phase2_epochs,
            "phase1_lr":             self.t_cfg.phase1_lr,
            "phase2_lr":             self.t_cfg.phase2_lr,
            "batch_size":            self.t_cfg.batch_size,
            "weight_decay":          self.t_cfg.weight_decay,
            "grad_clip":             self.t_cfg.grad_clip,
            "mixed_precision":       self.t_cfg.mixed_precision,
            "sample_rate":           self.cfg.data.sample_rate,
            "max_duration_s":        self.cfg.data.max_duration,
            "augmentation_enabled":  self.cfg.augmentation.enabled,
            "device":                str(self.device),
        })

    @staticmethod
    def _print_epoch(
        phase, epoch, total, train_loss, val_loss,
        train_m, val_m, elapsed
    ) -> None:
        print(
            f"  P{phase} | Epoch {epoch:>3}/{total}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"train_acc={train_m['accuracy']:.4f}  val_acc={val_m['accuracy']:.4f}  "
            f"val_f1={val_m['f1_macro']:.4f}  "
            f"({elapsed:.0f}s)"
        )
