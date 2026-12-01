"""Evaluation pipeline for ARMET (single-run and multi-seed evaluation)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import ARMETConfig
from data.preprocessing import preprocess_graph
from train import ARMETModel, ARMETTrainer
from utils.metrics import aggregate_run_metrics, compute_anomaly_metrics
from utils.visualization import generate_all_visualizations


@torch.no_grad()
def evaluate_model(
    model: ARMETModel,
    target_graphs: List[Data],
    config: ARMETConfig,
    threshold: Optional[float] = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Evaluate trained ARMET model using target ground-truth labels (evaluation ONLY)."""
    device = config.get_device()
    model.to(device)
    model.eval()

    clean_target = [
        preprocess_graph(g, default_graph_id=i, handle_missing=config.handle_missing_features)
        for i, g in enumerate(target_graphs)
    ]
    if not clean_target:
        raise ValueError("target_graphs cannot be empty.")
    for idx, g in enumerate(clean_target):
        if g.x.size(1) != model.target_in_dim:
            raise ValueError(
                f"Target graph {idx} has node feature dim {g.x.size(1)}, "
                f"expected {model.target_in_dim} from trained model."
            )
        if not hasattr(g, "y") or g.y is None:
            raise ValueError(
                f"Target graph at index {idx} lacks ground-truth label `y` required for evaluation."
            )

    loader = DataLoader(
        clean_target,
        batch_size=min(config.batch_size, len(clean_target)),
        shuffle=False,
        drop_last=False,
    )

    all_emb: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    tau = threshold if threshold is not None else config.prediction_threshold

    for batch in loader:
        batch = batch.to(device)
        h_t = model.extract_features(batch, domain="target")
        scores, preds = model.one_class_classifier.predict(h_t, threshold=tau)
        all_emb.append(h_t.cpu().numpy())
        all_scores.append(scores.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch.y.view(-1).cpu().numpy())

    emb_np = np.concatenate(all_emb, axis=0)
    scores_np = np.concatenate(all_scores, axis=0)
    preds_np = np.concatenate(all_preds, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    metrics = compute_anomaly_metrics(y_true=labels_np, y_pred=preds_np, scores=scores_np)
    arrays = {
        "embeddings": emb_np,
        "scores": scores_np,
        "y_pred": preds_np,
        "y_true": labels_np,
    }
    return metrics, arrays


def run_multi_seed_experiment(
    source_graphs: List[Data],
    target_graphs: List[Data],
    config: ARMETConfig,
    num_runs: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    """Run multiple independent seeds (default 10) and report mean +/- std metrics."""
    total_runs = num_runs if num_runs is not None else config.num_runs
    run_metrics: List[Dict[str, object]] = []
    last_train_out: Optional[Dict] = None
    last_eval_arrays: Optional[Dict[str, np.ndarray]] = None
    last_metrics: Optional[Dict[str, object]] = None

    for run_idx in range(total_runs):
        run_seed = config.seed + run_idx
        run_cfg = replace(config, seed=run_seed)
        if verbose:
            print(f"\n--- Independent Run {run_idx + 1}/{total_runs} (seed={run_seed}) ---")

        trainer = ARMETTrainer(run_cfg)
        train_out = trainer.train(
            source_graphs=source_graphs,
            target_graphs=target_graphs,
            checkpoint_name=f"armet_seed_{run_seed}.pt",
            verbose=verbose and (run_idx == 0),
        )
        metrics, arrays = evaluate_model(
            model=train_out["model"],
            target_graphs=target_graphs,
            config=run_cfg,
        )
        run_metrics.append(metrics)
        last_train_out = train_out
        last_eval_arrays = arrays
        last_metrics = metrics

        if verbose:
            print(
                f"Run {run_idx + 1}: ROC-AUC={metrics['roc_auc']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f} | F1={metrics['f1']:.4f} | "
                f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f}"
            )

    summary = aggregate_run_metrics(run_metrics)

    # Save summary JSON & CSV
    summary_json_path = config.results_path / "multi_run_metrics.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump({"num_runs": total_runs, "summary": summary, "runs": run_metrics}, f, indent=2)

    rows = [
        {"metric": k, "mean": v["mean"], "std": v["std"]}
        for k, v in summary.items()
    ]
    summary_csv_path = config.results_path / "multi_run_summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv_path, index=False)

    saved_plots: Dict[str, str] = {}
    if config.save_plots and last_train_out is not None and last_eval_arrays is not None and last_metrics is not None:
        center_np = last_train_out["model"].one_class_classifier.center.detach().cpu().numpy()
        cm_np = np.array(last_metrics["confusion_matrix"], dtype=int)
        saved_plots = generate_all_visualizations(
            output_dir=config.output_path,
            history=last_train_out["history"],
            source_emb=last_train_out["source_embeddings"],
            target_emb=last_eval_arrays["embeddings"],
            target_labels=last_eval_arrays["y_true"],
            target_scores=last_eval_arrays["scores"],
            y_pred=last_eval_arrays["y_pred"],
            cm=cm_np,
            center=center_np,
            init_source_emb=last_train_out["init_source_embeddings"],
            init_target_emb=last_train_out["init_target_embeddings"],
        )

    return {
        "summary": summary,
        "runs": run_metrics,
        "summary_json": str(summary_json_path),
        "summary_csv": str(summary_csv_path),
        "plots": saved_plots,
    }
