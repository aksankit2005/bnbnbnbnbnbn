"""CLI entrypoint for training, evaluating, and predicting with ARMET."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np
from torch_geometric.data import Data

from config import ARMETConfig
from data.dataset_loader import (
    generate_synthetic_cross_domain_dataset,
    load_graph_dataset_json,
    load_graph_dataset_pt,
    save_graph_dataset_pt,
)
from evaluate import evaluate_model, run_multi_seed_experiment
from predict import predict_from_checkpoint, predict_target_graphs
from train import ARMETTrainer, load_checkpoint
from utils.visualization import generate_all_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ARMET: Adversarial Cross-Domain Graph Level Anomaly Detection"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "train", "evaluate", "predict", "multi_run"],
        help="Execution mode.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "pt", "json"],
        help="Dataset source type.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to .pt or .json dataset file when --dataset is pt or json.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="armet_checkpoint.pt",
        help="Checkpoint filename (inside checkpoints/) or full path.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--gin-hidden-dim", type=int, default=64)
    parser.add_argument("--gin-layers", type=int, default=2)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=0.1)
    parser.add_argument("--lambda3", type=float, default=0.1)
    parser.add_argument("--adv-mode", type=str, default="alternating", choices=["alternating", "grl"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def _load_or_generate_dataset(args: argparse.Namespace, config: ARMETConfig) -> Tuple[List[Data], List[Data]]:
    if args.dataset == "synthetic":
        source_graphs, target_graphs = generate_synthetic_cross_domain_dataset(
            num_source_normal=config.synthetic_source_num_graphs,
            num_target_normal=config.synthetic_target_normal_graphs,
            num_target_anomaly=config.synthetic_target_anomaly_graphs,
            feat_dim=config.synthetic_node_feat_dim,
            seed=config.seed,
        )
        sample_path = Path(config.base_dir) / "data" / "sample_dataset.pt"
        save_graph_dataset_pt(source_graphs, target_graphs, sample_path)
        return source_graphs, target_graphs

    if not args.data_path:
        raise ValueError(f"--data-path is required when --dataset={args.dataset}.")
    if args.dataset == "pt":
        return load_graph_dataset_pt(args.data_path)
    return load_graph_dataset_json(args.data_path)


def _resolve_checkpoint(checkpoint_arg: str, config: ARMETConfig) -> Path:
    p = Path(checkpoint_arg)
    if p.is_absolute() or p.exists():
        return p
    return config.checkpoint_path / checkpoint_arg


def main() -> None:
    args = parse_args()
    config = ARMETConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        embedding_dim=args.embedding_dim,
        gin_hidden_dim=args.gin_hidden_dim,
        gin_layers=args.gin_layers,
        knn_k=args.knn_k,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
        adv_mode=args.adv_mode,
        prediction_threshold=args.threshold,
        num_runs=args.num_runs,
        seed=args.seed,
        save_plots=not args.no_plots,
    )

    print(f"Running ARMET on device: {config.get_device()}")
    source_graphs, target_graphs = _load_or_generate_dataset(args, config)
    print(f"Loaded {len(source_graphs)} source graphs (normal) and {len(target_graphs)} target graphs.")

    if args.mode == "train":
        trainer = ARMETTrainer(config)
        out = trainer.train(source_graphs, target_graphs, checkpoint_name=args.checkpoint)
        print(f"Training complete. Checkpoint saved to: {out['checkpoint_path']}")
        print(f"Calibrated prediction threshold: {out['calibrated_threshold']:.6f}")
        return

    if args.mode == "predict":
        ckpt_path = _resolve_checkpoint(args.checkpoint, config)
        pred_csv = config.results_path / "predictions.csv"
        df = predict_from_checkpoint(
            checkpoint_path=ckpt_path,
            target_graphs=target_graphs,
            threshold=args.threshold,
            save_csv_path=pred_csv,
        )
        print("\nSample Predictions (0 = Normal, 1 = Anomaly):")
        print(df.head(15).to_string(index=False))
        print(f"\nFull predictions saved to: {pred_csv}")
        return

    if args.mode == "evaluate":
        ckpt_path = _resolve_checkpoint(args.checkpoint, config)
        model, ckpt_cfg, _ = load_checkpoint(ckpt_path)
        metrics, _ = evaluate_model(model, target_graphs, ckpt_cfg, threshold=args.threshold)
        print("\nEvaluation Metrics:")
        print(json.dumps(metrics, indent=2))
        return

    if args.mode == "multi_run":
        res = run_multi_seed_experiment(
            source_graphs=source_graphs,
            target_graphs=target_graphs,
            config=config,
            num_runs=args.num_runs,
        )
        print(f"\n=== Summary Across {args.num_runs} Independent Runs ===")
        for metric_name, stats in res["summary"].items():
            print(f"{metric_name.upper():<10}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
        print(f"Saved summary to: {res['summary_csv']}")
        return

    # Default: "full" end-to-end pipeline
    trainer = ARMETTrainer(config)
    train_out = trainer.train(source_graphs, target_graphs, checkpoint_name=args.checkpoint)
    model = train_out["model"]

    pred_csv = config.results_path / "predictions.csv"
    df_pred = predict_target_graphs(
        model=model,
        target_graphs=target_graphs,
        config=config,
        threshold=args.threshold,
        save_csv_path=pred_csv,
    )
    print("\nTarget Predictions (first 15 rows, 0 = Normal, 1 = Anomaly):")
    print(df_pred.head(15).to_string(index=False))
    print(f"Saved full predictions table to: {pred_csv}")

    if all(hasattr(g, "y") and g.y is not None for g in target_graphs):
        metrics, eval_arrays = evaluate_model(model, target_graphs, config, threshold=args.threshold)
        eval_json = config.results_path / "evaluation_metrics.json"
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print("\nSingle-Run Target Evaluation Metrics:")
        print(json.dumps(metrics, indent=2))

        if config.save_plots:
            center_np = model.one_class_classifier.center.detach().cpu().numpy()
            cm_np = np.array(metrics["confusion_matrix"], dtype=int)
            plots = generate_all_visualizations(
                output_dir=config.output_path,
                history=train_out["history"],
                source_emb=train_out["source_embeddings"],
                target_emb=eval_arrays["embeddings"],
                target_labels=eval_arrays["y_true"],
                target_scores=eval_arrays["scores"],
                y_pred=eval_arrays["y_pred"],
                cm=cm_np,
                center=center_np,
                init_source_emb=train_out["init_source_embeddings"],
                init_target_emb=train_out["init_target_embeddings"],
            )
            print("\nSaved Visualizations:")
            for name, path in plots.items():
                print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
