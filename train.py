"""End-to-end PyTorch training, validation checkpointing, held-out test evaluation,
confusion matrix / classification metrics reporting, and Grad-CAM figure generation.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import random
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    CLASS_NAMES,
    DISPLAY_LABELS,
    IMAGE_SIZE,
    BrainMRIDataset,
    SampleRecord,
    build_transforms,
    generate_synthetic_mri_dataset,
    load_and_split_dataset,
)
from gradcam import GradCAM, analyze_pil_image
from model import BrainTumorCNN, export_browser_weights_js, load_checkpoint, save_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "synthetic_mri_benchmark"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "brain_tumor_cnn.pth"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "evaluation_metrics.json"
DEFAULT_SHOWCASE_PATH = PROJECT_ROOT / "static_model_showcase.json"
DEFAULT_STATIC_JS_PATH = PROJECT_ROOT / "static_data.js"
DEFAULT_WEIGHTS_JS_PATH = PROJECT_ROOT / "model_weights.js"
FIGURES_DIR = PROJECT_ROOT / "figures"
SAMPLES_DIR = PROJECT_ROOT / "samples"

MEDICAL_DISCLAIMER = (
    "EDUCATIONAL & RESEARCH PROTOTYPE ONLY: NeuroScan AI is not a medical device, "
    "has not undergone clinical validation or FDA/CE clearance, and must never be used "
    "for clinical diagnosis, prognosis, or treatment decisions."
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate_loader(
    model: BrainTumorCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    n_samples = len(all_targets)
    avg_loss = total_loss / max(n_samples, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "y_true": all_targets,
        "y_pred": all_preds,
    }


def _plot_training_curves(history: list[dict[str, float]], best_epoch: int, out_path: Path) -> None:
    epochs = [int(h["epoch"]) for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100.0 for h in history]
    val_acc = [h["val_acc"] * 100.0 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(epochs, train_loss, label="Train Loss", color="#3b82f6", linewidth=2)
    ax1.plot(epochs, val_loss, label="Validation Loss", color="#ef4444", linewidth=2)
    ax1.axvline(best_epoch, color="#10b981", linestyle="--", linewidth=1.4, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Cross-Entropy Loss (Train vs. Validation)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, train_acc, label="Train Accuracy", color="#3b82f6", linewidth=2)
    ax2.plot(epochs, val_acc, label="Validation Accuracy", color="#10b981", linewidth=2)
    ax2.axvline(best_epoch, color="#f59e0b", linestyle="--", linewidth=1.4, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Classification Accuracy (Train vs. Validation)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_confusion_and_metrics(
    cm_arr: np.ndarray,
    per_class: dict[str, dict[str, float]],
    test_acc: float,
    macro_f1: float,
    out_path: Path,
) -> None:
    labels = [DISPLAY_LABELS[c] for c in CLASS_NAMES]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))

    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax1,
    )
    ax1.set_title(f"Held-Out Test Confusion Matrix (Acc: {test_acc * 100:.2f}%)", fontweight="bold")
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")

    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    prec = [per_class[c]["precision"] * 100.0 for c in CLASS_NAMES]
    rec = [per_class[c]["recall"] * 100.0 for c in CLASS_NAMES]
    f1 = [per_class[c]["f1_score"] * 100.0 for c in CLASS_NAMES]

    ax2.bar(x - width, prec, width, label="Precision", color="#3b82f6")
    ax2.bar(x, rec, width, label="Recall", color="#10b981")
    ax2.bar(x + width, f1, width, label="F1-Score", color="#8b5cf6")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Score (%)")
    ax2.set_title(f"Per-Class Test Metrics (Macro F1: {macro_f1 * 100:.2f}%)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _export_test_samples_and_gradcam(
    model: BrainTumorCNN,
    test_records: list[SampleRecord],
    device: torch.device,
    samples_dir: Path,
    fig_path: Path,
    showcase_path: Path,
) -> None:
    """Export one held-out test MRI per class, run real Grad-CAM, save figure,
    and persist static_model_showcase.json for static UI mode.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    _, eval_tf = build_transforms(IMAGE_SIZE)
    gradcam = GradCAM(model)

    selected: dict[str, SampleRecord] = {}
    for cls in CLASS_NAMES:
        for rec in test_records:
            if rec.class_name == cls:
                selected[cls] = rec
                break

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    showcase: dict[str, Any] = {}

    try:
        for col, cls in enumerate(CLASS_NAMES):
            rec = selected[cls]
            dest_name = "healthy.png" if cls == "notumor" else f"{cls}.png"
            dest_path = samples_dir / dest_name
            shutil.copy2(rec.path, dest_path)

            with Image.open(rec.path) as img:
                rgb = img.convert("RGB")
                analysis = analyze_pil_image(model, gradcam, rgb, filename=dest_name, device=device)
                tensor = eval_tf(rgb).unsqueeze(0).to(device)
                cam_raw = gradcam.generate(tensor, output_size=(IMAGE_SIZE, IMAGE_SIZE))
                mri_np = np.asarray(rgb.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.uint8)
                src_buf = io.BytesIO()
                rgb.save(src_buf, format="PNG")
                source_b64 = base64.b64encode(src_buf.getvalue()).decode("ascii")

            sample_key = "healthy" if cls == "notumor" else cls
            analysis["sample_image_url"] = f"samples/{dest_name}"
            analysis["source_image_png"] = f"data:image/png;base64,{source_b64}"
            analysis["ground_truth"] = DISPLAY_LABELS[cls]
            analysis["inference_mode"] = "precomputed_pytorch_test_sample"
            showcase[sample_key] = analysis

            axes[0, col].imshow(mri_np)
            axes[0, col].set_title(f"Test MRI: {DISPLAY_LABELS[cls]}", fontweight="bold", fontsize=10)
            axes[0, col].axis("off")

            axes[1, col].imshow(mri_np)
            axes[1, col].imshow(cam_raw["heatmap"], cmap="jet", alpha=0.48)
            axes[1, col].set_title(
                f"Pred: {analysis['type']} ({analysis['confidence']:.1f}%)",
                fontsize=9.5,
                color="#111827",
            )
            axes[1, col].axis("off")
    finally:
        gradcam.remove_hooks()

    fig.suptitle(
        "Real PyTorch CNN Grad-CAM Explanations on Held-Out Test MRI Scans",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(hspace=0.22)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    showcase_path.write_text(json.dumps(showcase, indent=2), encoding="utf-8")


def train_and_evaluate(
    data_dir: Path | None = None,
    samples_per_class: int = 200,
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    seed: int = 42,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Train BrainTumorCNN with strict Train/Val/Test split and export all artifacts."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if data_dir is None:
        resolved_data_dir = generate_synthetic_mri_dataset(
            DEFAULT_DATA_DIR,
            samples_per_class=samples_per_class,
            seed=seed,
        )
        dataset_kind = "synthetic_t1_contrast_benchmark"
    else:
        resolved_data_dir = Path(data_dir)
        dataset_kind = "external_dataset"

    train_recs, val_recs, test_recs, source_desc = load_and_split_dataset(
        resolved_data_dir,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )

    train_tf, eval_tf = build_transforms(IMAGE_SIZE)
    train_loader = DataLoader(BrainMRIDataset(train_recs, transform=train_tf, preload=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(BrainMRIDataset(val_recs, transform=eval_tf, preload=True), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(BrainMRIDataset(test_recs, transform=eval_tf, preload=True), batch_size=batch_size, shuffle=False)

    model = BrainTumorCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 1

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_stats = _evaluate_loader(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_stats["loss"], 4),
                "val_acc": round(val_stats["accuracy"], 4),
                "val_macro_f1": round(val_stats["macro_f1"], 4),
            }
        )

        improved = (val_stats["macro_f1"] > best_val_f1 + 1e-4) or (
            abs(val_stats["macro_f1"] - best_val_f1) <= 1e-4 and val_stats["loss"] < best_val_loss
        )
        if improved:
            best_val_f1 = val_stats["macro_f1"]
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            save_checkpoint(
                model,
                model_path,
                metadata={
                    "best_epoch": best_epoch,
                    "val_accuracy": round(val_stats["accuracy"], 4),
                    "val_macro_f1": round(val_stats["macro_f1"], 4),
                    "dataset_kind": dataset_kind,
                    "source_desc": source_desc,
                    "seed": seed,
                },
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.1f}% | "
            f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['accuracy'] * 100:.1f}% "
            f"val_f1={val_stats['macro_f1'] * 100:.1f}%"
        )

    # Reload best validation checkpoint and evaluate strictly on untouched held-out test set
    best_model, _ = load_checkpoint(model_path, device=device)
    test_stats = _evaluate_loader(best_model, test_loader, criterion, device)

    y_true = test_stats["y_true"]
    y_pred = test_stats["y_pred"]
    cm_arr = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, f_wt, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    per_class_metrics = {
        cls: {
            "display_name": DISPLAY_LABELS[cls],
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cls in enumerate(CLASS_NAMES)
    }

    def _count_by_class(recs: list[SampleRecord]) -> dict[str, int]:
        return {cls: sum(1 for r in recs if r.class_name == cls) for cls in CLASS_NAMES}

    metrics_payload: dict[str, Any] = {
        "architecture": "BrainTumorCNN (4-block Conv2d + BatchNorm + ReLU + 3x3 AdaptiveAvgPool)",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "kind": dataset_kind,
            "description": source_desc,
            "image_size": IMAGE_SIZE,
            "total_images": len(train_recs) + len(val_recs) + len(test_recs),
            "splits": {
                "train": {"total": len(train_recs), "per_class": _count_by_class(train_recs)},
                "validation": {"total": len(val_recs), "per_class": _count_by_class(val_recs)},
                "test": {"total": len(test_recs), "per_class": _count_by_class(test_recs)},
            },
        },
        "training": {
            "epochs_run": epochs,
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "learning_rate": lr,
            "seed": seed,
            "best_val_macro_f1": round(best_val_f1, 4),
            "history": history,
        },
        "test_evaluation": {
            "test_loss": round(float(test_stats["loss"]), 4),
            "test_accuracy": round(float(test_stats["accuracy"]), 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(float(f_mac), 4),
            "weighted_precision": round(float(p_wt), 4),
            "weighted_recall": round(float(r_wt), 4),
            "weighted_f1": round(float(f_wt), 4),
            "per_class": per_class_metrics,
            "confusion_matrix": {
                "labels": [DISPLAY_LABELS[c] for c in CLASS_NAMES],
                "matrix": cm_arr.tolist(),
            },
        },
        "medical_disclaimer": MEDICAL_DISCLAIMER,
    }

    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _plot_training_curves(history, best_epoch, FIGURES_DIR / "01_training_curves.png")
    _plot_confusion_and_metrics(
        cm_arr,
        per_class_metrics,
        test_stats["accuracy"],
        float(f_mac),
        FIGURES_DIR / "02_confusion_matrix_and_metrics.png",
    )
    _export_test_samples_and_gradcam(
        best_model,
        test_recs,
        device,
        SAMPLES_DIR,
        FIGURES_DIR / "03_gradcam_examples.png",
        DEFAULT_SHOWCASE_PATH,
    )

    showcase_json = DEFAULT_SHOWCASE_PATH.read_text(encoding="utf-8")
    metrics_json = metrics_path.read_text(encoding="utf-8")
    DEFAULT_STATIC_JS_PATH.write_text(
        "// Auto-generated by train.py for zero-backend / file:// demo support\n"
        f"window.NEUROSCAN_METRICS = {metrics_json};\n"
        f"window.NEUROSCAN_SHOWCASE = {showcase_json};\n",
        encoding="utf-8",
    )
    export_browser_weights_js(best_model, DEFAULT_WEIGHTS_JS_PATH)

    print(
        f"\nHeld-out Test Accuracy: {test_stats['accuracy'] * 100:.2f}% | "
        f"Macro F1: {float(f_mac) * 100:.2f}% | Checkpoint saved to {model_path}"
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate BrainTumorCNN with Grad-CAM.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional external MRI dataset path (Kaggle format or class folders).")
    parser.add_argument("--samples-per-class", type=int, default=200, help="Samples per class when generating the synthetic MRI benchmark.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        samples_per_class=args.samples_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
