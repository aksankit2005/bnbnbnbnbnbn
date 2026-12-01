"""Target-domain graph anomaly prediction module."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import ARMETConfig
from data.preprocessing import preprocess_graph, strip_target_labels
from train import ARMETModel, load_checkpoint


@torch.no_grad()
def predict_target_graphs(
    model: ARMETModel,
    target_graphs: List[Data],
    config: ARMETConfig,
    threshold: Optional[float] = None,
    save_csv_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compute anomaly scores and binary predictions (0=Normal, 1=Anomaly) for target graphs.

    Target ground-truth labels are stripped before inference to ensure clean prediction.
    """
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
                f"expected {model.target_in_dim} from trained checkpoint."
            )
    unlabeled_target = strip_target_labels(clean_target)

    loader = DataLoader(
        unlabeled_target,
        batch_size=min(config.batch_size, len(unlabeled_target)),
        shuffle=False,
        drop_last=False,
    )

    all_ids: List[int] = []
    all_scores: List[float] = []
    all_preds: List[int] = []

    tau = threshold if threshold is not None else config.prediction_threshold

    for batch in loader:
        batch = batch.to(device)
        h_t = model.extract_features(batch, domain="target")
        scores, preds = model.one_class_classifier.predict(h_t, threshold=tau)

        ids = batch.graph_id.view(-1).cpu().tolist()
        all_ids.extend(int(i) for i in ids)
        all_scores.extend(float(s) for s in scores.cpu().tolist())
        all_preds.extend(int(p) for p in preds.cpu().tolist())

    df = pd.DataFrame(
        {
            "Graph ID": all_ids,
            "Anomaly Score": np.round(all_scores, 6),
            "Predicted Label": all_preds,
        }
    )

    if save_csv_path is not None:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def predict_from_checkpoint(
    checkpoint_path: str | Path,
    target_graphs: List[Data],
    threshold: Optional[float] = None,
    save_csv_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Load a saved checkpoint and generate predictions on target_graphs."""
    model, config, _ = load_checkpoint(checkpoint_path)
    return predict_target_graphs(
        model=model,
        target_graphs=target_graphs,
        config=config,
        threshold=threshold,
        save_csv_path=save_csv_path,
    )
