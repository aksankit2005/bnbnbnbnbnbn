"""Complete ARMET model integration and mini-batch adversarial training pipeline (Algorithm 1)."""

from __future__ import annotations

from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import ARMETConfig
from data.dataset_loader import create_domain_dataloaders
from models.class_aligner import ClassAligner
from models.domain_classifier import DomainClassifier
from models.feature_extractor import SharedFeatureExtractor
from models.one_class_classifier import OneClassClassifier
from utils.losses import armet_total_loss, domain_classification_loss
from utils.seed import set_seed


class ARMETModel(nn.Module):
    """End-to-end ARMET model integrating all four components:
    1. Parameters-Shared Feature Extractor h^{FE} (Semantic GIN + Structure KNN-GIN)
    2. One-Class Classifier h^s (Deep SVDD)
    3. Adversarial Domain Classifier h^d
    4. Class Aligner (centroid alignment using source labels + target pseudo-labels)
    """

    def __init__(
        self,
        source_in_dim: int,
        target_in_dim: int,
        config: ARMETConfig,
    ) -> None:
        super().__init__()
        self.source_in_dim = source_in_dim
        self.target_in_dim = target_in_dim
        self.config = config

        self.feature_extractor = SharedFeatureExtractor(
            source_in_dim=source_in_dim,
            target_in_dim=target_in_dim,
            config=config,
        )
        self.one_class_classifier = OneClassClassifier(
            embedding_dim=config.embedding_dim,
            center_mode=config.center_mode,
            ema_decay=config.center_ema_decay,
        )
        self.domain_classifier = DomainClassifier(
            embedding_dim=config.embedding_dim,
            hidden_dim=config.domain_hidden_dim,
            dropout=config.dropout,
        )
        self.class_aligner = ClassAligner()

    def extract_features(self, batch_data, domain: str) -> torch.Tensor:
        """Extract h^{FE}(G) for a batch from 'source' or 'target'."""
        return self.feature_extractor.forward_domain(batch_data, domain=domain)

    @torch.no_grad()
    def initialize_center(self, source_loader: DataLoader, device: torch.device) -> None:
        """Initialize hypersphere center o using an initial pass over source graphs."""
        self.eval()
        embeddings: List[torch.Tensor] = []
        for batch in source_loader:
            batch = batch.to(device)
            h_s = self.extract_features(batch, domain="source")
            embeddings.append(h_s)
        all_h_s = torch.cat(embeddings, dim=0)
        self.one_class_classifier.initialize_center(all_h_s)

    @torch.no_grad()
    def collect_embeddings(
        self,
        loader: DataLoader,
        domain: str,
        device: torch.device,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Extract embeddings, anomaly scores, graph IDs, and (if present) labels."""
        self.eval()
        all_emb: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_ids: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        has_labels = True

        for batch in loader:
            batch = batch.to(device)
            h = self.extract_features(batch, domain=domain)
            scores = self.one_class_classifier.compute_squared_distances(h)
            all_emb.append(h.cpu().numpy())
            all_scores.append(scores.cpu().numpy())

            if hasattr(batch, "graph_id") and batch.graph_id is not None:
                all_ids.append(batch.graph_id.view(-1).cpu().numpy())
            else:
                all_ids.append(np.arange(h.size(0)))

            if hasattr(batch, "y") and batch.y is not None:
                all_labels.append(batch.y.view(-1).cpu().numpy())
            else:
                has_labels = False

        emb_np = np.concatenate(all_emb, axis=0)
        scores_np = np.concatenate(all_scores, axis=0)
        ids_np = np.concatenate(all_ids, axis=0)
        labels_np = np.concatenate(all_labels, axis=0) if has_labels and all_labels else None
        return emb_np, scores_np, ids_np, labels_np


def _build_optimizer(params, config: ARMETConfig) -> torch.optim.Optimizer:
    name = config.optimizer_name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=config.lr, momentum=0.9, weight_decay=config.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer '{config.optimizer_name}'.")


class ARMETTrainer:
    """Mini-batch adversarial trainer implementing Algorithm 1 of ARMET."""

    def __init__(self, config: ARMETConfig) -> None:
        self.config = config
        self.device = config.get_device()

    def train(
        self,
        source_graphs: List[Data],
        target_graphs: List[Data],
        checkpoint_name: str = "armet_checkpoint.pt",
        verbose: bool = True,
    ) -> Dict:
        """Train ARMET on source (normal only) and unlabeled target graphs.

        Target ground-truth labels are strictly stripped before training.
        """
        set_seed(self.config.seed)

        (
            source_loader,
            target_train_loader,
            target_eval_loader,
            src_dim,
            tgt_dim,
        ) = create_domain_dataloaders(source_graphs, target_graphs, self.config)

        model = ARMETModel(
            source_in_dim=src_dim,
            target_in_dim=tgt_dim,
            config=self.config,
        ).to(self.device)

        # Initialize hypersphere center o on normal source graphs
        model.initialize_center(source_loader, self.device)

        # Capture epoch-0 embeddings for alignment visualization (Fig. 3 style)
        init_src_emb, _, _, _ = model.collect_embeddings(source_loader, "source", self.device)
        init_tgt_emb, _, _, init_tgt_labels = model.collect_embeddings(
            target_eval_loader, "target", self.device
        )

        # Separate optimizers for alternating min-max optimization (Eq. 9)
        fe_params = list(model.feature_extractor.parameters())
        if self.config.center_mode == "learnable":
            fe_params.append(model.one_class_classifier.center)
        d_params = list(model.domain_classifier.parameters())

        optimizer_fe = _build_optimizer(fe_params, self.config)
        optimizer_d = _build_optimizer(d_params, self.config)

        num_iters = self.config.max_iters_per_epoch or max(
            len(source_loader), len(target_train_loader)
        )

        history: Dict[str, List[float]] = {
            "epoch": [],
            "loss_total": [],
            "loss_sc": [],
            "loss_da": [],
            "loss_ca": [],
            "pseudo_anomaly_ratio": [],
        }

        for epoch in range(1, self.config.epochs + 1):
            model.train()

            src_iter = cycle(source_loader) if len(source_loader) < num_iters else iter(source_loader)
            tgt_iter = (
                cycle(target_train_loader)
                if len(target_train_loader) < num_iters
                else iter(target_train_loader)
            )

            epoch_total, epoch_sc, epoch_da, epoch_ca = 0.0, 0.0, 0.0, 0.0
            total_tgt_count, total_pseudo_anom = 0, 0

            for _ in range(num_iters):
                b_s = next(src_iter).to(self.device)
                b_t = next(tgt_iter).to(self.device)

                # Step 5: Extract shared representations h^{FE} for source & target batches
                h_s, h_t = model.feature_extractor(b_s, b_t)

                if self.config.adv_mode == "alternating":
                    # Step 7-8 (Eq. 9a): Update Theta^d by minimizing L_DA (maximizing -L_DA)
                    for p in model.domain_classifier.parameters():
                        p.requires_grad_(True)
                    optimizer_d.zero_grad()
                    d_logits_s = model.domain_classifier(h_s.detach(), use_grl=False)
                    d_logits_t = model.domain_classifier(h_t.detach(), use_grl=False)
                    loss_da_d = domain_classification_loss(d_logits_s, d_logits_t)
                    loss_da_d.backward()
                    if self.config.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(d_params, self.config.grad_clip_norm)
                    optimizer_d.step()

                    # Freeze Theta^d while updating Theta^{FE}
                    for p in model.domain_classifier.parameters():
                        p.requires_grad_(False)

                    # Step 6: Source one-class SVDD loss L_SC (Eq. 5)
                    loss_sc = model.one_class_classifier.compute_loss(h_s)

                    # Re-evaluate L_DA w.r.t. Theta^{FE}
                    fe_logits_s = model.domain_classifier(h_s, use_grl=False)
                    fe_logits_t = model.domain_classifier(h_t, use_grl=False)
                    loss_da_fe = domain_classification_loss(fe_logits_s, fe_logits_t)

                    # Step 9: Progressive target pseudo-labels + Class Aligner loss L_CA (Eq. 7)
                    pseudo_labels, _ = model.one_class_classifier.generate_pseudo_labels(
                        target_embeddings=h_t.detach(),
                        source_embeddings=h_s.detach(),
                        method=self.config.pseudo_label_method,
                        quantile=self.config.pseudo_label_quantile,
                        std_k=self.config.pseudo_label_std_k,
                    )
                    if epoch > self.config.pseudo_warmup_epochs:
                        loss_ca, counts = model.class_aligner(h_s, h_t, pseudo_labels)
                    else:
                        loss_ca = (h_s.sum() + h_t.sum()) * 0.0
                        counts = {
                            "target_pseudo_normal": int((pseudo_labels == 0).sum().item()),
                            "target_pseudo_anomaly": int((pseudo_labels == 1).sum().item()),
                        }

                    # Step 10-11 (Eq. 2 & Eq. 9b): L = lambda1*L_SC - lambda2*L_DA + lambda3*L_CA
                    total_loss = armet_total_loss(
                        loss_sc=loss_sc,
                        loss_da=loss_da_fe,
                        loss_ca=loss_ca,
                        lambda1=self.config.lambda1,
                        lambda2=self.config.lambda2,
                        lambda3=self.config.lambda3,
                    )

                    optimizer_fe.zero_grad()
                    total_loss.backward()
                    if self.config.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(fe_params, self.config.grad_clip_norm)
                    optimizer_fe.step()

                    for p in model.domain_classifier.parameters():
                        p.requires_grad_(True)

                    da_val = float(loss_da_fe.item())

                else:
                    # Single-step Gradient Reversal Layer (GRL) mode
                    for p in model.domain_classifier.parameters():
                        p.requires_grad_(True)
                    optimizer_fe.zero_grad()
                    optimizer_d.zero_grad()

                    loss_sc = model.one_class_classifier.compute_loss(h_s)
                    fe_logits_s = model.domain_classifier(
                        h_s, use_grl=True, grl_alpha=self.config.lambda2
                    )
                    fe_logits_t = model.domain_classifier(
                        h_t, use_grl=True, grl_alpha=self.config.lambda2
                    )
                    loss_da_grl = domain_classification_loss(fe_logits_s, fe_logits_t)

                    pseudo_labels, _ = model.one_class_classifier.generate_pseudo_labels(
                        target_embeddings=h_t.detach(),
                        source_embeddings=h_s.detach(),
                        method=self.config.pseudo_label_method,
                        quantile=self.config.pseudo_label_quantile,
                        std_k=self.config.pseudo_label_std_k,
                    )
                    if epoch > self.config.pseudo_warmup_epochs:
                        loss_ca, counts = model.class_aligner(h_s, h_t, pseudo_labels)
                    else:
                        loss_ca = (h_s.sum() + h_t.sum()) * 0.0
                        counts = {
                            "target_pseudo_normal": int((pseudo_labels == 0).sum().item()),
                            "target_pseudo_anomaly": int((pseudo_labels == 1).sum().item()),
                        }

                    # GRL flips gradient sign on Theta^{FE} by -lambda2 while keeping +1 on Theta^d
                    joint_loss = self.config.lambda1 * loss_sc + loss_da_grl + self.config.lambda3 * loss_ca
                    joint_loss.backward()
                    if self.config.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(fe_params + d_params, self.config.grad_clip_norm)
                    optimizer_fe.step()
                    optimizer_d.step()

                    total_loss = armet_total_loss(
                        loss_sc=loss_sc,
                        loss_da=loss_da_grl,
                        loss_ca=loss_ca,
                        lambda1=self.config.lambda1,
                        lambda2=self.config.lambda2,
                        lambda3=self.config.lambda3,
                    )
                    da_val = float(loss_da_grl.item())

                model.one_class_classifier.maybe_update_center_ema(h_s.detach())

                epoch_total += float(total_loss.item())
                epoch_sc += float(loss_sc.item())
                epoch_da += da_val
                epoch_ca += float(loss_ca.item())
                total_tgt_count += counts["target_pseudo_normal"] + counts["target_pseudo_anomaly"]
                total_pseudo_anom += counts["target_pseudo_anomaly"]

            history["epoch"].append(epoch)
            history["loss_total"].append(epoch_total / num_iters)
            history["loss_sc"].append(epoch_sc / num_iters)
            history["loss_da"].append(epoch_da / num_iters)
            history["loss_ca"].append(epoch_ca / num_iters)
            history["pseudo_anomaly_ratio"].append(
                total_pseudo_anom / max(1, total_tgt_count)
            )

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == self.config.epochs):
                print(
                    f"[Epoch {epoch:03d}/{self.config.epochs:03d}] "
                    f"L_total={history['loss_total'][-1]:.4f} | "
                    f"L_SC={history['loss_sc'][-1]:.4f} | "
                    f"L_DA={history['loss_da'][-1]:.4f} | "
                    f"L_CA={history['loss_ca'][-1]:.4f} | "
                    f"PseudoAnom={history['pseudo_anomaly_ratio'][-1]:.2%}"
                )

        # Calibrate final decision threshold on normal source graphs only
        src_emb_np, _, _, _ = model.collect_embeddings(source_loader, "source", self.device)
        src_emb_t = torch.tensor(src_emb_np, dtype=torch.float32, device=self.device)
        calibrated_tau = model.one_class_classifier.calibrate_threshold(
            source_embeddings=src_emb_t,
            method=self.config.pseudo_label_method,
            quantile=self.config.prediction_quantile,
            std_k=self.config.pseudo_label_std_k,
        )

        # Final target embeddings & scores (evaluation labels collected separately if present)
        tgt_emb_np, tgt_scores_np, tgt_ids_np, tgt_labels_np = model.collect_embeddings(
            target_eval_loader, "target", self.device
        )

        # Save model checkpoint
        ckpt_path = self.config.checkpoint_path / checkpoint_name
        save_checkpoint(
            model=model,
            config=self.config,
            filepath=ckpt_path,
            history=history,
        )

        return {
            "model": model,
            "checkpoint_path": str(ckpt_path),
            "calibrated_threshold": calibrated_tau,
            "history": history,
            "init_source_embeddings": init_src_emb,
            "init_target_embeddings": init_tgt_emb,
            "init_target_labels": init_tgt_labels,
            "source_embeddings": src_emb_np,
            "target_embeddings": tgt_emb_np,
            "target_scores": tgt_scores_np,
            "target_ids": tgt_ids_np,
            "target_labels": tgt_labels_np,
        }


def save_checkpoint(
    model: ARMETModel,
    config: ARMETConfig,
    filepath: str | Path,
    history: Optional[Dict] = None,
) -> None:
    """Save trained ARMET model weights, architecture dims, and config."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "source_in_dim": model.source_in_dim,
            "target_in_dim": model.target_in_dim,
            "config": config.to_dict(),
            "history": history,
        },
        path,
    )


def load_checkpoint(
    filepath: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[ARMETModel, ARMETConfig, Optional[Dict]]:
    """Load an ARMETModel and its ARMETConfig from a saved checkpoint."""
    payload = torch.load(filepath, map_location="cpu", weights_only=False)
    cfg_dict = payload["config"]
    config = ARMETConfig(**cfg_dict)
    dev = device or config.get_device()

    model = ARMETModel(
        source_in_dim=payload["source_in_dim"],
        target_in_dim=payload["target_in_dim"],
        config=config,
    ).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config, payload.get("history")
