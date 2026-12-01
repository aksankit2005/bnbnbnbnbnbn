"""Visualization utilities for ARMET training, embeddings, and evaluation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def plot_training_loss_curves(history: Dict[str, list], save_path: Path) -> None:
    """1. Plot training loss curves (L_total, L_SC, L_DA, L_CA)."""
    epochs = history["epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    series = [
        ("loss_total", "Total Objective L", "tab:purple"),
        ("loss_sc", "Source One-Class Loss L_SC", "tab:blue"),
        ("loss_da", "Domain Classifier Loss L_DA", "tab:orange"),
        ("loss_ca", "Class Aligner Loss L_CA", "tab:green"),
    ]
    for ax, (key, title, color) in zip(axes.flat, series):
        ax.plot(epochs, history[key], color=color, linewidth=2.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    fig.suptitle("ARMET Training Loss Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_source_vs_target_embeddings(
    source_emb: np.ndarray,
    target_emb: np.ndarray,
    save_path: Path,
) -> None:
    """2. Plot 2D PCA projection comparing source and target domain embeddings."""
    combined = np.vstack([source_emb, target_emb])
    if combined.shape[1] > 2:
        coords = PCA(n_components=2, random_state=42).fit_transform(combined)
    else:
        coords = combined

    n_src = source_emb.shape[0]
    src_xy = coords[:n_src]
    tgt_xy = coords[n_src:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(src_xy[:, 0], src_xy[:, 1], c="tab:blue", alpha=0.65, s=30, label="Source Domain (Normal)")
    ax.scatter(tgt_xy[:, 0], tgt_xy[:, 1], c="tab:orange", alpha=0.60, s=30, marker="^", label="Target Domain (Unlabeled)")
    ax.set_title("Source vs Target Graph Embeddings (PCA)", fontsize=12, fontweight="bold")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_tsne_alignment(
    init_source_emb: Optional[np.ndarray],
    init_target_emb: Optional[np.ndarray],
    final_source_emb: np.ndarray,
    final_target_emb: np.ndarray,
    target_labels: np.ndarray,
    save_path: Path,
) -> None:
    """3. Plot t-SNE visualization (initial vs adapted embeddings, Fig. 3 style).

    Target labels are used strictly for post-training evaluation visualization.
    """
    panels = []
    if init_source_emb is not None and init_target_emb is not None:
        panels.append(("Epoch 0 (Before Adaptation)", init_source_emb, init_target_emb))
    panels.append(("Final Epoch (After ARMET)", final_source_emb, final_target_emb))

    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, src_e, tgt_e) in zip(axes, panels):
        combined = np.vstack([src_e, tgt_e])
        n_total = combined.shape[0]
        perplexity = min(30, max(2, (n_total - 1) // 3))
        coords = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=42,
        ).fit_transform(combined)

        n_src = src_e.shape[0]
        src_xy = coords[:n_src]
        tgt_xy = coords[n_src:]

        norm_mask = target_labels == 0
        anom_mask = target_labels == 1

        ax.scatter(src_xy[:, 0], src_xy[:, 1], c="royalblue", s=24, alpha=0.65, label="Source Normal")
        if norm_mask.any():
            ax.scatter(
                tgt_xy[norm_mask, 0],
                tgt_xy[norm_mask, 1],
                c="limegreen",
                s=26,
                alpha=0.75,
                label="Target Normal (Eval)",
            )
        if anom_mask.any():
            ax.scatter(
                tgt_xy[anom_mask, 0],
                tgt_xy[anom_mask, 1],
                c="crimson",
                marker="x",
                s=45,
                linewidths=1.8,
                label="Target Anomalous (Eval)",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("t-SNE Domain Alignment and Anomaly Separation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_normal_vs_anomaly_embeddings(
    target_emb: np.ndarray,
    target_labels: np.ndarray,
    center: Optional[np.ndarray],
    save_path: Path,
) -> None:
    """4. Plot Normal vs Anomaly embeddings in target domain (evaluation labels only)."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(target_emb) if target_emb.shape[1] > 2 else target_emb

    norm_mask = target_labels == 0
    anom_mask = target_labels == 1

    fig, ax = plt.subplots(figsize=(8, 6))
    if norm_mask.any():
        ax.scatter(
            coords[norm_mask, 0],
            coords[norm_mask, 1],
            c="seagreen",
            alpha=0.7,
            s=32,
            label="Target Normal (0)",
        )
    if anom_mask.any():
        ax.scatter(
            coords[anom_mask, 0],
            coords[anom_mask, 1],
            c="crimson",
            marker="x",
            s=52,
            linewidths=1.8,
            label="Target Anomaly (1)",
        )
    if center is not None:
        center_2d = pca.transform(center.reshape(1, -1)) if target_emb.shape[1] > 2 else center.reshape(1, -1)
        ax.scatter(
            center_2d[0, 0],
            center_2d[0, 1],
            c="gold",
            edgecolors="black",
            marker="*",
            s=220,
            zorder=5,
            label="Hypersphere Center o",
        )

    ax.set_title("Target Normal vs Anomaly Embeddings (Evaluation Labels)", fontsize=12, fontweight="bold")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, scores: np.ndarray, save_path: Path) -> None:
    """5. Plot ROC curve."""
    fig, ax = plt.subplots(figsize=(7, 6))
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, color="darkorange", lw=2.2, label=f"ARMET (ROC-AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.2, linestyle="--", label="Random Baseline")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_pr_curve(y_true: np.ndarray, scores: np.ndarray, save_path: Path) -> None:
    """6. Plot Precision-Recall curve."""
    fig, ax = plt.subplots(figsize=(7, 6))
    if len(np.unique(y_true)) >= 2:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
        ax.plot(recall, precision, color="teal", lw=2.2, label=f"ARMET (PR-AUC = {pr_auc:.4f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall (PR) Curve", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    """7. Plot 2x2 Confusion Matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Anomaly (1)"],
        yticklabels=["Normal (0)", "Anomaly (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix (Target Domain)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def generate_all_visualizations(
    output_dir: Path,
    history: Dict[str, list],
    source_emb: np.ndarray,
    target_emb: np.ndarray,
    target_labels: Optional[np.ndarray],
    target_scores: np.ndarray,
    y_pred: np.ndarray,
    cm: Optional[np.ndarray],
    center: Optional[np.ndarray] = None,
    init_source_emb: Optional[np.ndarray] = None,
    init_target_emb: Optional[np.ndarray] = None,
) -> Dict[str, str]:
    """Generate and save all ARMET visualizations into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    loss_path = output_dir / "loss_curves.png"
    plot_training_loss_curves(history, loss_path)
    saved["loss_curves"] = str(loss_path)

    dom_path = output_dir / "source_vs_target_embeddings.png"
    plot_source_vs_target_embeddings(source_emb, target_emb, dom_path)
    saved["source_vs_target_embeddings"] = str(dom_path)

    if target_labels is not None:
        tsne_path = output_dir / "tsne_visualization.png"
        plot_tsne_alignment(
            init_source_emb=init_source_emb,
            init_target_emb=init_target_emb,
            final_source_emb=source_emb,
            final_target_emb=target_emb,
            target_labels=target_labels,
            save_path=tsne_path,
        )
        saved["tsne_visualization"] = str(tsne_path)

        norm_anom_path = output_dir / "normal_vs_anomaly_embeddings.png"
        plot_normal_vs_anomaly_embeddings(target_emb, target_labels, center, norm_anom_path)
        saved["normal_vs_anomaly_embeddings"] = str(norm_anom_path)

        roc_path = output_dir / "roc_curve.png"
        plot_roc_curve(target_labels, target_scores, roc_path)
        saved["roc_curve"] = str(roc_path)

        pr_path = output_dir / "pr_curve.png"
        plot_pr_curve(target_labels, target_scores, pr_path)
        saved["pr_curve"] = str(pr_path)

        if cm is not None:
            cm_path = output_dir / "confusion_matrix.png"
            plot_confusion_matrix(cm, cm_path)
            saved["confusion_matrix"] = str(cm_path)

    return saved
