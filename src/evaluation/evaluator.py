"""
Test-set evaluation for SonicSense.

Produces four artefacts in outputs/plots/ and outputs/reports/:
  1. classification_report.txt  — sklearn text report
  2. confusion_matrix.png       — normalised heatmap
  3. per_class_accuracy.png     — horizontal bar chart
  4. worst_misclassified.txt    — top-N wrong predictions sorted by confidence
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless — safe on Colab and servers

import numpy as np
import seaborn as sns
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from src.model.wav2vec2_emotion import SonicSenseModel
from src.training.metrics import (
    classification_report_str,
    compute_confusion_matrix,
    compute_metrics,
)


class Evaluator:
    """
    Args:
        model:       Trained SonicSenseModel
        test_loader: DataLoader for the held-out test split
        cfg:         global Config
    """

    def __init__(
        self,
        model: SonicSenseModel,
        test_loader: DataLoader,
        cfg: Config,
    ):
        self.model       = model
        self.loader      = test_loader
        self.cfg         = cfg
        self.class_names = cfg.data.EMOTIONS
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cfg.eval.plots_dir.mkdir(parents=True, exist_ok=True)
        cfg.eval.reports_dir.mkdir(parents=True, exist_ok=True)

        self.model.to(self.device)

    # ── public entry point ────────────────────────────────────────────────────

    def run(self) -> Dict:
        """Run full evaluation pipeline. Returns the metrics dict."""
        print("\n" + "="*56)
        print("  EVALUATION — held-out test set")
        print("="*56)

        preds, labels, probs, paths = self._run_inference()

        metrics = compute_metrics(preds, labels, self.class_names)
        self._print_metrics(metrics)

        report = classification_report_str(preds, labels, self.class_names)
        self._save_report(report, metrics)

        cm = compute_confusion_matrix(preds, labels, self.class_names)
        self._plot_confusion_matrix(cm)
        self._plot_per_class_accuracy(cm)
        self._save_worst_misclassified(preds, labels, probs, paths)

        print(f"\n  Plots   → {self.cfg.eval.plots_dir}")
        print(f"  Reports → {self.cfg.eval.reports_dir}")
        return metrics

    # ── inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(
        self,
    ) -> Tuple[List[int], List[int], List[List[float]], List[str]]:
        self.model.eval()
        all_preds:  List[int]         = []
        all_labels: List[int]         = []
        all_probs:  List[List[float]] = []
        all_paths:  List[str]         = []

        use_amp = self.device.type == "cuda"

        for batch in tqdm(self.loader, desc="  inference", dynamic_ncols=True):
            input_values = batch["input_values"].to(self.device)
            labels       = batch["labels"].to(self.device)

            with autocast(enabled=use_amp):
                logits = self.model(input_values)

            probs  = torch.softmax(logits, dim=-1)
            preds  = probs.argmax(dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_paths.extend(batch.get("paths", [""] * len(labels)))

        return all_preds, all_labels, all_probs, all_paths

    # ── report ────────────────────────────────────────────────────────────────

    def _save_report(self, report_str: str, metrics: Dict) -> None:
        path = self.cfg.eval.reports_dir / "classification_report.txt"
        with open(path, "w") as f:
            f.write("SonicSense — Test Set Evaluation\n")
            f.write("="*56 + "\n\n")
            f.write(report_str)
            f.write("\n\nSummary metrics\n" + "-"*32 + "\n")
            for k, v in metrics.items():
                f.write(f"  {k:<20} {v:.4f}\n")
        print(f"  Report saved → {path}")

    def _print_metrics(self, metrics: Dict) -> None:
        print(f"\n  accuracy    : {metrics['accuracy']:.4f}")
        print(f"  f1_macro    : {metrics['f1_macro']:.4f}")
        print(f"  f1_weighted : {metrics['f1_weighted']:.4f}")
        print()
        header = f"  {'Emotion':<12}  {'F1':>6}"
        print(header)
        print("  " + "-"*20)
        for name in self.class_names:
            print(f"  {name:<12}  {metrics[f'f1_{name}']:>6.4f}")

    # ── confusion matrix ──────────────────────────────────────────────────────

    def _plot_confusion_matrix(self, cm: np.ndarray) -> None:
        # Normalise rows → recall per class
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            linewidths=0.5,
            vmin=0.0,
            vmax=1.0,
            ax=ax,
        )
        # Overlay raw counts in small text
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                ax.text(
                    j + 0.5, i + 0.72,
                    f"({cm[i, j]})",
                    ha="center", va="center",
                    fontsize=7, color="grey",
                )

        ax.set_xlabel("Predicted emotion", fontsize=12)
        ax.set_ylabel("True emotion", fontsize=12)
        ax.set_title("SonicSense — Normalised Confusion Matrix\n(cell = recall, bracket = count)", fontsize=13)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        path = self.cfg.eval.plots_dir / "confusion_matrix.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Confusion matrix saved → {path}")

    # ── per-class accuracy bar chart ──────────────────────────────────────────

    def _plot_per_class_accuracy(self, cm: np.ndarray) -> None:
        per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
        overall_acc   = per_class_acc.mean()

        # Sort ascending so worst classes appear at the top of the chart
        order = np.argsort(per_class_acc)
        sorted_names = [self.class_names[i] for i in order]
        sorted_acc   = per_class_acc[order]

        colours = [
            "#d73027" if a < 0.5 else
            "#fee090" if a < 0.75 else
            "#1a9850"
            for a in sorted_acc
        ]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(sorted_names, sorted_acc, color=colours, edgecolor="white")

        for bar, acc in zip(bars, sorted_acc):
            ax.text(
                min(acc + 0.01, 0.97), bar.get_y() + bar.get_height() / 2,
                f"{acc:.1%}", va="center", fontsize=10,
            )

        ax.axvline(overall_acc, color="steelblue", linestyle="--", linewidth=1.5,
                   label=f"mean {overall_acc:.1%}")
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Accuracy (recall)", fontsize=11)
        ax.set_title("SonicSense — Per-Class Accuracy on Test Set", fontsize=13)
        ax.legend(fontsize=10)
        plt.tight_layout()

        path = self.cfg.eval.plots_dir / "per_class_accuracy.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Per-class accuracy saved → {path}")

    # ── worst misclassified samples ───────────────────────────────────────────

    def _save_worst_misclassified(
        self,
        preds:  List[int],
        labels: List[int],
        probs:  List[List[float]],
        paths:  List[str],
    ) -> None:
        """
        Finds samples where the model was confidently wrong.
        Sorts by confidence in the (wrong) predicted class — descending.
        These are the most instructive failure cases.
        """
        wrong = [
            {
                "path":           paths[i],
                "true_emotion":   self.class_names[labels[i]],
                "pred_emotion":   self.class_names[preds[i]],
                "confidence":     probs[i][preds[i]],
                "true_prob":      probs[i][labels[i]],
                "all_probs":      {
                    self.class_names[j]: round(probs[i][j], 4)
                    for j in range(len(self.class_names))
                },
            }
            for i in range(len(preds))
            if preds[i] != labels[i]
        ]

        # Sort by model's (wrong) confidence — most confidently wrong first
        wrong.sort(key=lambda x: x["confidence"], reverse=True)
        top_n = wrong[: self.cfg.eval.n_worst_samples]

        # Save as human-readable text
        txt_path = self.cfg.eval.reports_dir / "worst_misclassified.txt"
        with open(txt_path, "w") as f:
            f.write(f"SonicSense — Top {len(top_n)} Most Confidently Misclassified Samples\n")
            f.write("="*64 + "\n\n")
            for rank, sample in enumerate(top_n, 1):
                f.write(f"#{rank:>2}  File      : {Path(sample['path']).name}\n")
                f.write(f"     True      : {sample['true_emotion']:<12}  (p={sample['true_prob']:.3f})\n")
                f.write(f"     Predicted : {sample['pred_emotion']:<12}  (p={sample['confidence']:.3f})\n")
                f.write("     All probs :\n")
                for emotion, prob in sorted(sample["all_probs"].items(), key=lambda x: -x[1]):
                    bar = "█" * int(prob * 20)
                    f.write(f"       {emotion:<12} {prob:.3f}  {bar}\n")
                f.write("\n")

        # Also save as JSON for programmatic access
        json_path = self.cfg.eval.reports_dir / "worst_misclassified.json"
        with open(json_path, "w") as f:
            json.dump(top_n, f, indent=2)

        print(f"  Worst misclassified saved → {txt_path}")
        print(f"  Total misclassified: {len(wrong)} / {len(preds)}  "
              f"({100*len(wrong)/max(len(preds),1):.1f}%)")
