"""Configuration management for ARMET (Adversarial Cross-Domain Graph Level Anomaly Detection)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional
import json
import torch


@dataclass
class ARMETConfig:
    """Hyperparameters and runtime configuration for ARMET.

    Default values follow Table II and Section VII-D of:
    Li et al., "Cross-Domain Graph Level Anomaly Detection," IEEE TKDE, 2024.
    Note: Hyperparameters are dataset-dependent and should be tuned per transfer task.
    """

    # Project paths
    base_dir: str = str(Path(__file__).resolve().parent)
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    output_dir: str = "output"

    # Data & feature dimensions
    in_dim: Optional[int] = None
    target_in_dim: Optional[int] = None
    use_feature_mapper: bool = False
    mapped_in_dim: int = 32
    handle_missing_features: str = "zero"  # "zero", "mean", or "error"

    # Component A: Parameters-Shared Feature Extractor
    gin_hidden_dim: int = 64
    gin_layers: int = 2
    semantic_out_dim: int = 32
    structure_out_dim: int = 32
    embedding_dim: int = 64  # Must equal semantic_out_dim + structure_out_dim
    readout: str = "mean"  # "mean", "sum", or "max"
    knn_k: int = 5
    structure_gin_layers: int = 2
    dropout: float = 0.0

    # Component B: One-Class Classifier (Deep SVDD)
    center_mode: str = "init_mean"  # "init_mean", "ema", or "learnable"
    center_ema_decay: float = 0.9
    pseudo_label_method: str = "source_quantile"  # "source_quantile", "source_std", "target_quantile"
    pseudo_label_quantile: float = 0.90
    pseudo_label_std_k: float = 2.0
    prediction_threshold: Optional[float] = None
    prediction_quantile: float = 0.95

    # Component C: Adversarial Domain Classifier
    domain_hidden_dim: int = 64
    adv_mode: str = "alternating"  # "alternating" (Algorithm 1 / Eq. 9) or "grl"

    # Component D: Class Aligner & Overall Objective (Eq. 2)
    # L = lambda1 * L_SC - lambda2 * L_DA + lambda3 * L_CA
    # Per Section VII-D, weights should keep L_SC, L_DA, and L_CA at comparable magnitudes.
    lambda1: float = 1.0
    lambda2: float = 0.1
    lambda3: float = 0.1
    pseudo_warmup_epochs: int = 0

    # Optimization & Training
    lr: float = 0.01
    weight_decay: float = 0.0001
    batch_size: int = 128
    epochs: int = 100
    max_iters_per_epoch: Optional[int] = None
    grad_clip_norm: Optional[float] = 5.0
    optimizer_name: str = "adam"

    # Reproducibility & Evaluation
    seed: int = 42
    num_runs: int = 10
    device: str = "auto"
    save_plots: bool = True

    # Synthetic dataset defaults (for testing / demo)
    synthetic_source_num_graphs: int = 200
    synthetic_target_normal_graphs: int = 180
    synthetic_target_anomaly_graphs: int = 40
    synthetic_node_feat_dim: int = 16

    def __post_init__(self) -> None:
        if self.embedding_dim != self.semantic_out_dim + self.structure_out_dim:
            half = self.embedding_dim // 2
            self.semantic_out_dim = half
            self.structure_out_dim = self.embedding_dim - half

        if self.gin_layers < 1:
            raise ValueError(f"gin_layers must be >= 1, got {self.gin_layers}")
        if self.structure_gin_layers < 1:
            raise ValueError(f"structure_gin_layers must be >= 1, got {self.structure_gin_layers}")
        if self.knn_k < 1:
            raise ValueError(f"knn_k must be >= 1, got {self.knn_k}")
        if self.readout not in {"mean", "sum", "max"}:
            raise ValueError(f"Unsupported readout '{self.readout}'. Choose from mean, sum, max.")
        if self.adv_mode not in {"alternating", "grl"}:
            raise ValueError(f"Unsupported adv_mode '{self.adv_mode}'. Choose from alternating, grl.")
        if self.center_mode not in {"init_mean", "ema", "learnable"}:
            raise ValueError(f"Unsupported center_mode '{self.center_mode}'.")
        if self.lambda1 <= 0 or self.lambda2 < 0 or self.lambda3 < 0:
            raise ValueError("Balance parameters must satisfy lambda1 > 0, lambda2 >= 0, lambda3 >= 0.")

    def get_device(self) -> torch.device:
        """Resolve compute device automatically (CUDA if available, else CPU)."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def resolve_dir(self, subdir: str) -> Path:
        """Return an absolute directory path inside base_dir and create it."""
        path = Path(subdir)
        if not path.is_absolute():
            path = Path(self.base_dir) / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def checkpoint_path(self) -> Path:
        return self.resolve_dir(self.checkpoint_dir)

    @property
    def results_path(self) -> Path:
        return self.resolve_dir(self.results_dir)

    @property
    def output_path(self) -> Path:
        return self.resolve_dir(self.output_dir)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, filepath: str | Path) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
