"""Interactive Local Web Dashboard for ARMET."""

from __future__ import annotations

import json
import math
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch

from config import ARMETConfig
from data.dataset_loader import (
    generate_synthetic_cross_domain_dataset,
    load_graph_dataset_pt,
)
from data.preprocessing import preprocess_graph
from evaluate import evaluate_model
from predict import predict_target_graphs
from train import ARMETModel, ARMETTrainer, load_checkpoint
from utils.metrics import compute_anomaly_metrics
from utils.visualization import generate_all_visualizations


BASE_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()

APP_STATE: Dict[str, Any] = {
    "config": None,
    "model": None,
    "source_graphs": [],
    "target_graphs": [],
    "records": [],
    "metrics": {},
    "calibrated_threshold": 0.0,
    "multi_run_summary": None,
    "last_train_log": [],
    "training_in_progress": False,
}


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _load_initial_state() -> None:
    cfg = ARMETConfig()
    sample_pt = BASE_DIR / "data" / "sample_dataset.pt"
    ckpt_pt = cfg.checkpoint_path / "armet_checkpoint.pt"

    if sample_pt.exists():
        src_graphs, tgt_graphs = load_graph_dataset_pt(sample_pt)
    else:
        src_graphs, tgt_graphs = generate_synthetic_cross_domain_dataset(
            num_source_normal=cfg.synthetic_source_num_graphs,
            num_target_normal=cfg.synthetic_target_normal_graphs,
            num_target_anomaly=cfg.synthetic_target_anomaly_graphs,
            feat_dim=cfg.synthetic_node_feat_dim,
            seed=cfg.seed,
        )

    if ckpt_pt.exists():
        model, ckpt_cfg, _ = load_checkpoint(ckpt_pt)
        cfg = ckpt_cfg
        _refresh_predictions_and_metrics(model, cfg, src_graphs, tgt_graphs)
    else:
        trainer = ARMETTrainer(cfg)
        out = trainer.train(src_graphs, tgt_graphs, checkpoint_name="armet_checkpoint.pt", verbose=False)
        model = out["model"]
        _refresh_predictions_and_metrics(model, cfg, src_graphs, tgt_graphs, train_out=out)


def _refresh_predictions_and_metrics(
    model: ARMETModel,
    cfg: ARMETConfig,
    src_graphs: List,
    tgt_graphs: List,
    train_out: Optional[Dict[str, Any]] = None,
) -> None:
    df_pred = predict_target_graphs(model, tgt_graphs, cfg)
    has_labels = all(hasattr(g, "y") and g.y is not None for g in tgt_graphs)

    metrics: Dict[str, Any] = {}
    eval_arrays: Optional[Dict[str, np.ndarray]] = None
    if has_labels:
        metrics, eval_arrays = evaluate_model(model, tgt_graphs, cfg)
        if train_out is not None and cfg.save_plots:
            center_np = model.one_class_classifier.center.detach().cpu().numpy()
            cm_np = np.array(metrics["confusion_matrix"], dtype=int)
            generate_all_visualizations(
                output_dir=cfg.output_path,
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

    records = []
    for idx, g in enumerate(tgt_graphs):
        row = df_pred.iloc[idx]
        num_edges = int(g.edge_index.size(1) // 2) if g.edge_index is not None else 0
        true_lbl = int(g.y.view(-1)[0].item()) if hasattr(g, "y") and g.y is not None else None
        records.append(
            {
                "index": idx,
                "graph_id": int(row["Graph ID"]),
                "num_nodes": int(g.num_nodes),
                "num_edges": num_edges,
                "anomaly_score": float(row["Anomaly Score"]),
                "predicted_label": int(row["Predicted Label"]),
                "true_label": true_lbl,
            }
        )

    multi_summary = None
    multi_csv = cfg.results_path / "multi_run_summary.csv"
    if multi_csv.exists():
        multi_summary = pd.read_csv(multi_csv).to_dict(orient="records")

    tau = float(model.one_class_classifier.calibrated_threshold.item())
    APP_STATE.update(
        {
            "config": cfg,
            "model": model,
            "source_graphs": src_graphs,
            "target_graphs": tgt_graphs,
            "records": records,
            "metrics": metrics,
            "calibrated_threshold": tau,
            "multi_run_summary": multi_summary,
        }
    )


def _get_overview_payload() -> Dict[str, Any]:
    with STATE_LOCK:
        cfg: ARMETConfig = APP_STATE["config"]
        model: ARMETModel = APP_STATE["model"]
        records = APP_STATE["records"]
        scores = [r["anomaly_score"] for r in records]
        sorted_scores = sorted(scores)
        min_s = float(sorted_scores[0]) if sorted_scores else 0.0
        max_s = float(sorted_scores[-1]) if sorted_scores else 1.0
        p90_s = float(np.percentile(sorted_scores, 90)) if sorted_scores else 1.0

        plots = sorted(
            p.name for p in cfg.output_path.glob("*.png")
        )
        return {
            "device": str(cfg.get_device()),
            "source_count": len(APP_STATE["source_graphs"]),
            "target_count": len(APP_STATE["target_graphs"]),
            "calibrated_threshold": APP_STATE["calibrated_threshold"],
            "score_stats": {
                "min": min_s,
                "max": max_s,
                "p90": p90_s,
            },
            "config": {
                "embedding_dim": cfg.embedding_dim,
                "gin_hidden_dim": cfg.gin_hidden_dim,
                "gin_layers": cfg.gin_layers,
                "knn_k": cfg.knn_k,
                "lr": cfg.lr,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "lambda1": cfg.lambda1,
                "lambda2": cfg.lambda2,
                "lambda3": cfg.lambda3,
                "adv_mode": cfg.adv_mode,
            },
            "param_counts": {
                "semantic_gin": _count_params(model.feature_extractor.semantic_extractor),
                "structure_gin": _count_params(model.feature_extractor.structure_extractor),
                "domain_classifier": _count_params(model.domain_classifier),
                "total": _count_params(model),
            },
            "metrics": APP_STATE["metrics"],
            "multi_run_summary": APP_STATE["multi_run_summary"],
            "records": records,
            "plots": plots,
            "last_train_log": APP_STATE["last_train_log"],
            "training_in_progress": APP_STATE["training_in_progress"],
        }


def _get_graph_detail(graph_id: int) -> Optional[Dict[str, Any]]:
    with STATE_LOCK:
        records = APP_STATE["records"]
        tgt_graphs = APP_STATE["target_graphs"]
        for rec in records:
            if rec["graph_id"] == graph_id:
                g = tgt_graphs[rec["index"]]
                n = int(g.num_nodes)
                edges_raw = g.edge_index.t().tolist() if g.edge_index is not None else []
                seen = set()
                edges = []
                deg = [0] * n
                for u, v in edges_raw:
                    key = (min(u, v), max(u, v))
                    if key not in seen and u != v:
                        seen.add(key)
                        edges.append([int(u), int(v)])
                        deg[u] += 1
                        deg[v] += 1
                feat_mean = g.x.mean(dim=0).round(decimals=3).tolist() if g.x is not None else []
                return {
                    **rec,
                    "nodes": [{"id": i, "degree": deg[i]} for i in range(n)],
                    "edges": edges,
                    "feature_mean": feat_mean[:8],
                    "feature_dim": int(g.x.size(1)) if g.x is not None else 0,
                }
        return None


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ARMET Studio — Cross-Domain Graph Level Anomaly Detection</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #162032;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
      border-bottom: 1px solid var(--border);
      padding: 16px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.25rem; letter-spacing: 0.2px; }
    header p { margin: 2px 0 0; color: var(--muted); font-size: 0.85rem; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 12px;
      font-size: 0.78rem;
      color: var(--accent);
    }
    nav {
      display: flex;
      gap: 6px;
      padding: 12px 28px 0;
      border-bottom: 1px solid var(--border);
      background: var(--panel-alt);
      flex-wrap: wrap;
    }
    .tab-btn {
      background: transparent;
      border: 1px solid transparent;
      border-bottom: none;
      color: var(--muted);
      padding: 10px 16px;
      cursor: pointer;
      font-size: 0.9rem;
      border-radius: 8px 8px 0 0;
      font-weight: 600;
    }
    .tab-btn.active {
      background: var(--bg);
      color: var(--accent);
      border-color: var(--border);
    }
    main { max-width: 1320px; margin: 0 auto; padding: 22px 28px 48px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-4 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
    }
    .card h3 { margin: 0 0 8px; font-size: 0.85rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-val { font-size: 1.6rem; font-weight: 700; color: #fff; }
    .metric-sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
    .arch-flow {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
      margin: 16px 0;
    }
    .arch-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 10px;
      padding: 14px;
    }
    .arch-box h4 { margin: 0 0 6px; color: var(--accent); font-size: 0.96rem; }
    .arch-box code {
      display: inline-block;
      margin-top: 6px;
      background: #0b1220;
      padding: 3px 7px;
      border-radius: 5px;
      font-size: 0.78rem;
      color: #cbd5e1;
    }
    .split-2 {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 960px) { .split-2 { grid-template-columns: 1fr; } }
    .controls {
      display: flex;
      gap: 12px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    input[type="range"] { width: 240px; accent-color: var(--accent); }
    select, input[type="number"], input[type="text"], textarea {
      background: #0b1220;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 10px;
      font-size: 0.88rem;
    }
    button.primary {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 9px 16px;
      font-weight: 700;
      cursor: pointer;
    }
    button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
    button.secondary {
      background: #0b1220;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      cursor: pointer;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }
    tbody tr { cursor: pointer; }
    tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
    tbody tr.selected { background: rgba(56, 189, 248, 0.16); }
    .table-wrap { max-height: 460px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }
    .pill {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }
    .pill.norm { background: rgba(34, 197, 94, 0.16); color: var(--ok); }
    .pill.anom { background: rgba(239, 68, 68, 0.18); color: var(--danger); }
    .plot-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 18px;
    }
    .plot-card img { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; }
    svg.graph-svg { width: 100%; height: 320px; background: #0b1220; border-radius: 10px; border: 1px solid var(--border); }
    pre.log-box {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      max-height: 260px;
      overflow-y: auto;
      font-size: 0.8rem;
      color: #cbd5e1;
      white-space: pre-wrap;
    }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    label { display: flex; flex-direction: column; gap: 5px; font-size: 0.82rem; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ARMET Studio — Cross-Domain Graph Level Anomaly Detection</h1>
      <p>Interactive explorer for Li et al. (IEEE TKDE 2024) | Source Normal-Only &rarr; Unlabeled Target</p>
    </div>
    <div class="badges" id="headerBadges"></div>
  </header>

  <nav>
    <button class="tab-btn active" data-tab="tab-how">1. How ARMET Works</button>
    <button class="tab-btn" data-tab="tab-inspect">2. Live Predictions &amp; Graph Inspector</button>
    <button class="tab-btn" data-tab="tab-plots">3. Visualizations &amp; Metrics</button>
    <button class="tab-btn" data-tab="tab-train">4. Train / Tune ARMET</button>
  </nav>

  <main>
    <!-- TAB 1: ARCHITECTURE -->
    <section id="tab-how" class="tab-panel active">
      <div class="grid-4" id="summaryCards"></div>
      <div class="card">
        <h3>End-to-End Architecture Pipeline (Figure 1 &amp; Algorithm 1)</h3>
        <div class="arch-flow" id="archFlow"></div>
        <p style="color: var(--muted); font-size: 0.88rem; margin-bottom: 0;">
          <strong>Combined Objective (Eq. 2):</strong>
          <code>L = &lambda;1 &middot; L_SC - &lambda;2 &middot; L_DA + &lambda;3 &middot; L_CA</code>
          &nbsp;|&nbsp; Target ground-truth labels are <strong>never</strong> used during training or pseudo-labeling; they are used strictly in Tab 3 for post-hoc evaluation.
        </p>
      </div>
    </section>

    <!-- TAB 2: PREDICTIONS & GRAPH INSPECTOR -->
    <section id="tab-inspect" class="tab-panel">
      <div class="card" style="margin-bottom: 16px;">
        <div class="controls">
          <div>
            <strong>Decision Threshold (&tau;):</strong>
            <span id="tauLabel" style="color: var(--accent); font-weight: 700;"></span>
          </div>
          <input type="range" id="tauSlider" min="0" max="1000" value="500" />
          <button class="secondary" id="resetTauBtn">Reset to Calibrated Source &tau;</button>
          <select id="filterSelect">
            <option value="all">Show All Target Graphs</option>
            <option value="1">Predicted Anomalies (1)</option>
            <option value="0">Predicted Normal (0)</option>
          </select>
          <input type="text" id="searchId" placeholder="Filter Graph ID..." style="width: 150px;" />
        </div>
        <div id="liveMetricStrip" style="font-size: 0.88rem; color: var(--muted);"></div>
      </div>

      <div class="split-2">
        <div class="card">
          <h3>Target Graph Predictions (Click a Row to Inspect Graph)</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Graph ID</th>
                  <th>Nodes</th>
                  <th>Edges</th>
                  <th>Anomaly Score</th>
                  <th>Predicted</th>
                  <th>True (Eval)</th>
                </tr>
              </thead>
              <tbody id="predBody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h3>Graph Structure Inspector</h3>
          <div id="graphMeta" style="color: var(--muted); font-size: 0.85rem; margin-bottom: 10px;">
            Select any graph row on the left to inspect its topology and score.
          </div>
          <svg id="graphSvg" class="graph-svg" viewBox="0 0 420 320"></svg>
          <div id="graphStats" style="margin-top: 10px; font-size: 0.82rem; color: var(--muted);"></div>
        </div>
      </div>
    </section>

    <!-- TAB 3: PLOTS & EVALUATION -->
    <section id="tab-plots" class="tab-panel">
      <div class="card" style="margin-bottom: 18px;" id="multiRunCard"></div>
      <div class="plot-grid" id="plotGrid"></div>
    </section>

    <!-- TAB 4: TRAIN / TUNE -->
    <section id="tab-train" class="tab-panel">
      <div class="card" style="margin-bottom: 18px;">
        <h3>Retrain ARMET with Custom Hyperparameters or JSON Dataset</h3>
        <div class="form-grid">
          <label>Epochs <input type="number" id="inEpochs" value="60" min="5" max="400" /></label>
          <label>KNN Neighbors (k) <input type="number" id="inKnn" value="5" min="1" max="20" /></label>
          <label>Learning Rate <input type="number" id="inLr" value="0.01" step="0.001" /></label>
          <label>&lambda;1 (L_SC) <input type="number" id="inL1" value="1.0" step="0.1" /></label>
          <label>&lambda;2 (L_DA) <input type="number" id="inL2" value="0.1" step="0.05" /></label>
          <label>&lambda;3 (L_CA) <input type="number" id="inL3" value="0.1" step="0.05" /></label>
          <label>Adversarial Mode
            <select id="inAdv">
              <option value="alternating">alternating (Algorithm 1)</option>
              <option value="grl">grl (Gradient Reversal)</option>
            </select>
          </label>
        </div>
        <label style="margin-bottom: 12px;">
          Optional Custom JSON Dataset File (leave empty to use synthetic cross-domain dataset):
          <input type="file" id="inJsonFile" accept=".json" />
        </label>
        <button class="primary" id="runTrainBtn">Run ARMET Training &amp; Refresh Dashboard</button>
      </div>
      <div class="card">
        <h3>Training Console Output</h3>
        <pre class="log-box" id="trainLogBox">Ready. Click "Run ARMET Training" to execute a live run.</pre>
      </div>
    </section>
  </main>

  <script>
    let STATE = null;
    let currentRecords = [];
    let selectedGraphId = null;

    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(btn.dataset.tab).classList.add('active');
      });
    });

    function fmtScore(s) {
      if (s === null || s === undefined) return '-';
      return (s >= 1000 || (s > 0 && s < 0.001)) ? s.toExponential(3) : s.toFixed(4);
    }

    // Logarithmic slider mapping for wide anomaly score ranges
    function sliderToTau(val, minS, maxS) {
      const lo = Math.log10(Math.max(minS, 1e-6));
      const hi = Math.log10(Math.max(maxS, 1e-3));
      return Math.pow(10, lo + (val / 1000) * (hi - lo));
    }

    function tauToSlider(tau, minS, maxS) {
      const lo = Math.log10(Math.max(minS, 1e-6));
      const hi = Math.log10(Math.max(maxS, 1e-3));
      const t = Math.log10(Math.max(tau, 1e-6));
      if (hi <= lo) return 500;
      return Math.max(0, Math.min(1000, Math.round(((t - lo) / (hi - lo)) * 1000)));
    }

    async function loadOverview() {
      const res = await fetch('/api/overview');
      STATE = await res.json();
      currentRecords = STATE.records;

      document.getElementById('headerBadges').innerHTML = `
        <span class="badge">Device: ${STATE.device.toUpperCase()}</span>
        <span class="badge">Source Normal: ${STATE.source_count}</span>
        <span class="badge">Target Unlabeled: ${STATE.target_count}</span>
        <span class="badge">Params: ${STATE.param_counts.total.toLocaleString()}</span>
      `;

      const m = STATE.metrics || {};
      const cm = m.confusion_matrix || [[0,0],[0,0]];
      document.getElementById('summaryCards').innerHTML = `
        <div class="card"><h3>ROC-AUC</h3><div class="metric-val">${m.roc_auc !== undefined ? m.roc_auc.toFixed(4) : 'N/A'}</div><div class="metric-sub">Target anomaly ranking</div></div>
        <div class="card"><h3>PR-AUC</h3><div class="metric-val">${m.pr_auc !== undefined ? m.pr_auc.toFixed(4) : 'N/A'}</div><div class="metric-sub">Imbalanced detection</div></div>
        <div class="card"><h3>F1-Score</h3><div class="metric-val">${m.f1 !== undefined ? m.f1.toFixed(4) : 'N/A'}</div><div class="metric-sub">P=${m.precision?.toFixed(3) ?? '-'} | R=${m.recall?.toFixed(3) ?? '-'}</div></div>
        <div class="card"><h3>Confusion Matrix</h3><div class="metric-val">[${cm[0][0]}, ${cm[0][1]}] / [${cm[1][0]}, ${cm[1][1]}]</div><div class="metric-sub">TN, FP / FN, TP</div></div>
      `;

      const pc = STATE.param_counts;
      const cfg = STATE.config;
      document.getElementById('archFlow').innerHTML = `
        <div class="arch-box">
          <h4>A1. Semantic GIN (h^SE)</h4>
          <div>${cfg.gin_layers}-layer GINConv + LayerNorm + ReLU + ${cfg.readout || 'mean'} READOUT.</div>
          <code>Params: ${pc.semantic_gin.toLocaleString()}</code>
        </div>
        <div class="arch-box">
          <h4>A2. Structure KNN-GIN (h^ST)</h4>
          <div>Symmetric KNN graph (k=${cfg.knn_k}) over graph embeddings + GIN (no READOUT).</div>
          <code>Params: ${pc.structure_gin.toLocaleString()}</code>
        </div>
        <div class="arch-box">
          <h4>B. One-Class Classifier (h^s)</h4>
          <div>Deep SVDD hypersphere center o minimizing L_SC on source normal graphs.</div>
          <code>Threshold &tau;: ${fmtScore(STATE.calibrated_threshold)}</code>
        </div>
        <div class="arch-box">
          <h4>C &amp; D. Domain &amp; Class Aligner</h4>
          <div>Adversarial (${cfg.adv_mode}) domain discriminator h^d + centroid alignment L_CA.</div>
          <code>h^d Params: ${pc.domain_classifier.toLocaleString()}</code>
        </div>
      `;

      // Configure threshold slider
      const slider = document.getElementById('tauSlider');
      slider.value = tauToSlider(STATE.calibrated_threshold, STATE.score_stats.min, STATE.score_stats.max);
      updateThresholdLabel(STATE.calibrated_threshold, m, currentRecords);
      renderPredictions();
      renderPlots();

      if (currentRecords.length > 0) {
        inspectGraph(selectedGraphId || currentRecords[0].graph_id);
      }
      if (STATE.last_train_log && STATE.last_train_log.length > 0) {
        document.getElementById('trainLogBox').textContent = STATE.last_train_log.join('\n');
      }
    }

    function updateThresholdLabel(tau, metrics, records) {
      document.getElementById('tauLabel').textContent = fmtScore(tau);
      const anomCount = records.filter(r => r.predicted_label === 1).length;
      const normCount = records.length - anomCount;
      const mText = metrics && metrics.f1 !== undefined
        ? ` | Eval Metrics at &tau;: F1 = <strong>${metrics.f1.toFixed(4)}</strong>, Precision = <strong>${metrics.precision.toFixed(4)}</strong>, Recall = <strong>${metrics.recall.toFixed(4)}</strong>`
        : '';
      document.getElementById('liveMetricStrip').innerHTML =
        `Predicted Normal: <strong>${normCount}</strong> | Predicted Anomalies: <strong>${anomCount}</strong>${mText}`;
    }

    function renderPredictions() {
      const filt = document.getElementById('filterSelect').value;
      const query = document.getElementById('searchId').value.trim();
      const body = document.getElementById('predBody');
      const filtered = currentRecords.filter(r => {
        if (filt !== 'all' && String(r.predicted_label) !== filt) return false;
        if (query && !String(r.graph_id).includes(query)) return false;
        return true;
      });
      body.innerHTML = filtered.map(r => {
        const predPill = r.predicted_label === 1
          ? '<span class="pill anom">1 (Anomaly)</span>'
          : '<span class="pill norm">0 (Normal)</span>';
        const truePill = r.true_label === null ? '-' : (r.true_label === 1 ? '1 (Anom)' : '0 (Norm)');
        const sel = r.graph_id === selectedGraphId ? 'selected' : '';
        return `<tr class="${sel}" onclick="inspectGraph(${r.graph_id})">
          <td><strong>${r.graph_id}</strong></td>
          <td>${r.num_nodes}</td>
          <td>${r.num_edges}</td>
          <td>${fmtScore(r.anomaly_score)}</td>
          <td>${predPill}</td>
          <td>${truePill}</td>
        </tr>`;
      }).join('');
    }

    async function inspectGraph(graphId) {
      selectedGraphId = graphId;
      renderPredictions();
      const res = await fetch('/api/graph?id=' + graphId);
      const g = await res.json();
      const svg = document.getElementById('graphSvg');
      const W = 420, H = 320, cx = W / 2, cy = H / 2, R = 115;
      const n = g.nodes.length;
      const pos = g.nodes.map((_, i) => {
        const ang = (2 * Math.PI * i) / Math.max(1, n) - Math.PI / 2;
        return { x: cx + R * Math.cos(ang), y: cy + R * Math.sin(ang) };
      });
      const color = g.predicted_label === 1 ? '#ef4444' : '#22c55e';
      let html = '';
      g.edges.forEach(([u, v]) => {
        html += `<line x1="${pos[u].x}" y1="${pos[u].y}" x2="${pos[v].x}" y2="${pos[v].y}" stroke="#475569" stroke-width="1.4" />`;
      });
      g.nodes.forEach((nd, i) => {
        const r = Math.min(13, 6 + nd.degree * 0.8);
        html += `<circle cx="${pos[i].x}" cy="${pos[i].y}" r="${r}" fill="${color}" stroke="#0f172a" stroke-width="1.5" />`;
        html += `<text x="${pos[i].x}" y="${pos[i].y + 3}" fill="#0f172a" font-size="9" font-weight="bold" text-anchor="middle">${nd.id}</text>`;
      });
      svg.innerHTML = html;

      document.getElementById('graphMeta').innerHTML =
        `<strong>Graph ID ${g.graph_id}</strong> &mdash; Score: <strong>${fmtScore(g.anomaly_score)}</strong> | ` +
        `Predicted: <strong>${g.predicted_label === 1 ? 'Anomaly (1)' : 'Normal (0)'}</strong>` +
        (g.true_label !== null ? ` | True (Eval): <strong>${g.true_label}</strong>` : '');
      document.getElementById('graphStats').innerHTML =
        `Nodes: ${g.num_nodes} | Edges: ${g.num_edges} | Node Feature Dim: ${g.feature_dim}<br>` +
        `Mean Node Features (first 8 dims): <code>[${g.feature_mean.join(', ')}]</code>`;
    }

    function renderPlots() {
      const mr = STATE.multi_run_summary;
      const mrCard = document.getElementById('multiRunCard');
      if (mr && mr.length > 0) {
        mrCard.innerHTML = `<h3>10-Seed Multi-Run Summary (results/multi_run_summary.csv)</h3><div style="display:flex;gap:18px;flex-wrap:wrap;">` +
          mr.map(r => `<div><strong style="color:var(--accent);">${r.metric.toUpperCase()}</strong>: ${Number(r.mean).toFixed(4)} &plusmn; ${Number(r.std).toFixed(4)}</div>`).join('') +
          `</div>`;
      } else {
        mrCard.innerHTML = `<h3>Evaluation Plots (output/)</h3><div style="color:var(--muted);font-size:0.86rem;">Run <code>python main.py --mode multi_run</code> to populate 10-seed summary statistics.</div>`;
      }

      const titles = {
        'loss_curves.png': '1. Training Loss Curves',
        'tsne_visualization.png': '2. t-SNE Domain Alignment (Before vs After)',
        'source_vs_target_embeddings.png': '3. Source vs Target Embeddings (PCA)',
        'normal_vs_anomaly_embeddings.png': '4. Target Normal vs Anomaly Embeddings',
        'roc_curve.png': '5. ROC Curve',
        'pr_curve.png': '6. Precision-Recall Curve',
        'confusion_matrix.png': '7. Confusion Matrix'
      };
      const ts = Date.now();
      document.getElementById('plotGrid').innerHTML = STATE.plots.map(name => `
        <div class="card plot-card">
          <h3>${titles[name] || name}</h3>
          <img src="/output/${name}?t=${ts}" alt="${name}" />
        </div>
      `).join('');
    }

    let sliderTimer = null;
    document.getElementById('tauSlider').addEventListener('input', (e) => {
      if (!STATE) return;
      const tau = sliderToTau(Number(e.target.value), STATE.score_stats.min, STATE.score_stats.max);
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(async () => {
        const res = await fetch('/api/rethreshold', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ threshold: tau })
        });
        const data = await res.json();
        currentRecords = data.records;
        updateThresholdLabel(tau, data.metrics, currentRecords);
        renderPredictions();
      }, 80);
    });

    document.getElementById('resetTauBtn').addEventListener('click', async () => {
      if (!STATE) return;
      const tau = STATE.calibrated_threshold;
      document.getElementById('tauSlider').value = tauToSlider(tau, STATE.score_stats.min, STATE.score_stats.max);
      const res = await fetch('/api/rethreshold', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold: tau })
      });
      const data = await res.json();
      currentRecords = data.records;
      updateThresholdLabel(tau, data.metrics, currentRecords);
      renderPredictions();
    });

    document.getElementById('filterSelect').addEventListener('change', renderPredictions);
    document.getElementById('searchId').addEventListener('input', renderPredictions);

    document.getElementById('runTrainBtn').addEventListener('click', async () => {
      const btn = document.getElementById('runTrainBtn');
      const logBox = document.getElementById('trainLogBox');
      btn.disabled = true;
      logBox.textContent = 'Training ARMET... please wait (running on ' + (STATE?.device || 'cpu') + ').';

      let customJson = null;
      const fileInput = document.getElementById('inJsonFile');
      if (fileInput.files && fileInput.files[0]) {
        customJson = await fileInput.files[0].text();
      }

      const payload = {
        epochs: Number(document.getElementById('inEpochs').value),
        knn_k: Number(document.getElementById('inKnn').value),
        lr: Number(document.getElementById('inLr').value),
        lambda1: Number(document.getElementById('inL1').value),
        lambda2: Number(document.getElementById('inL2').value),
        lambda3: Number(document.getElementById('inL3').value),
        adv_mode: document.getElementById('inAdv').value,
        custom_json: customJson,
      };

      try {
        const res = await fetch('/api/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
          logBox.textContent = 'Error: ' + (data.error || 'Training failed');
        } else {
          await loadOverview();
          logBox.textContent = data.logs.join('\n');
        }
      } catch (err) {
        logBox.textContent = 'Request failed: ' + err;
      } finally {
        btn.disabled = false;
      }
    });

    loadOverview();
  </script>
</body>
</html>
"""


class ARMETDashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the ARMET interactive dashboard and API."""

    def log_message(self, format: str, *args) -> None:
        return  # Keep console clean

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/overview":
            self._send_json(_get_overview_payload())
            return

        if parsed.path == "/api/graph":
            qs = parse_qs(parsed.query)
            gid_vals = qs.get("id", [])
            if not gid_vals:
                self._send_json({"error": "Missing id query parameter"}, status=400)
                return
            detail = _get_graph_detail(int(gid_vals[0]))
            if detail is None:
                self._send_json({"error": "Graph ID not found"}, status=404)
                return
            self._send_json(detail)
            return

        if parsed.path.startswith("/output/"):
            cfg: ARMETConfig = APP_STATE["config"]
            filename = Path(parsed.path).name
            img_path = cfg.output_path / filename
            if not img_path.exists() or not img_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                return
            ctype, _ = mimetypes.guess_type(str(img_path))
            data = img_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/rethreshold":
            body = self._read_json_body()
            tau = float(body["threshold"])
            with STATE_LOCK:
                updated_records = []
                y_true, y_pred, scores = [], [], []
                has_eval = True
                for r in APP_STATE["records"]:
                    pred = 1 if r["anomaly_score"] > tau else 0
                    updated = {**r, "predicted_label": pred}
                    updated_records.append(updated)
                    if r["true_label"] is None:
                        has_eval = False
                    else:
                        y_true.append(r["true_label"])
                        y_pred.append(pred)
                        scores.append(r["anomaly_score"])
                metrics = (
                    compute_anomaly_metrics(np.array(y_true), np.array(y_pred), np.array(scores))
                    if has_eval and y_true
                    else {}
                )
            self._send_json({"threshold": tau, "records": updated_records, "metrics": metrics})
            return

        if parsed.path == "/api/train":
            try:
                body = self._read_json_body()
                with STATE_LOCK:
                    if APP_STATE["training_in_progress"]:
                        self._send_json({"error": "Training already in progress."}, status=409)
                        return
                    APP_STATE["training_in_progress"] = True

                try:
                    base_cfg: ARMETConfig = APP_STATE["config"]
                    new_cfg = ARMETConfig(
                        epochs=int(body.get("epochs", base_cfg.epochs)),
                        knn_k=int(body.get("knn_k", base_cfg.knn_k)),
                        lr=float(body.get("lr", base_cfg.lr)),
                        lambda1=float(body.get("lambda1", base_cfg.lambda1)),
                        lambda2=float(body.get("lambda2", base_cfg.lambda2)),
                        lambda3=float(body.get("lambda3", base_cfg.lambda3)),
                        adv_mode=str(body.get("adv_mode", base_cfg.adv_mode)),
                    )

                    if body.get("custom_json"):
                        from torch_geometric.data import Data

                        raw_json = json.loads(body["custom_json"])

                        def _parse_list(items):
                            out = []
                            for idx, rec in enumerate(items):
                                x = torch.tensor(rec["x"], dtype=torch.float32)
                                ei = torch.tensor(rec["edge_index"], dtype=torch.long)
                                d = Data(x=x, edge_index=ei, num_nodes=x.size(0))
                                d.graph_id = torch.tensor([int(rec.get("graph_id", idx))], dtype=torch.long)
                                if "y" in rec and rec["y"] is not None:
                                    d.y = torch.tensor([int(rec["y"])], dtype=torch.long)
                                out.append(preprocess_graph(d, default_graph_id=idx))
                            return out

                        src_graphs = _parse_list(raw_json["source"])
                        tgt_graphs = _parse_list(raw_json["target"])
                    else:
                        src_graphs = APP_STATE["source_graphs"]
                        tgt_graphs = APP_STATE["target_graphs"]

                    t0 = time.time()
                    trainer = ARMETTrainer(new_cfg)
                    out = trainer.train(
                        src_graphs,
                        tgt_graphs,
                        checkpoint_name="armet_checkpoint.pt",
                        verbose=False,
                    )
                    elapsed = time.time() - t0
                    hist = out["history"]
                    logs = [
                        f"Completed {new_cfg.epochs} epochs in {elapsed:.2f}s "
                        f"(device={new_cfg.get_device()}, adv_mode={new_cfg.adv_mode}, k={new_cfg.knn_k})"
                    ]
                    for idx_e, ep in enumerate(hist["epoch"]):
                        if ep == 1 or ep % max(1, new_cfg.epochs // 10) == 0 or ep == new_cfg.epochs:
                            logs.append(
                                f"[Epoch {ep:03d}/{new_cfg.epochs:03d}] "
                                f"L_total={hist['loss_total'][idx_e]:.4f} | "
                                f"L_SC={hist['loss_sc'][idx_e]:.4f} | "
                                f"L_DA={hist['loss_da'][idx_e]:.4f} | "
                                f"L_CA={hist['loss_ca'][idx_e]:.4f} | "
                                f"PseudoAnom={hist['pseudo_anomaly_ratio'][idx_e]:.2%}"
                            )

                    with STATE_LOCK:
                        APP_STATE["last_train_log"] = logs
                        _refresh_predictions_and_metrics(
                            out["model"], new_cfg, src_graphs, tgt_graphs, train_out=out
                        )
                finally:
                    with STATE_LOCK:
                        APP_STATE["training_in_progress"] = False

                self._send_json({"status": "ok", "logs": logs})
                return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def main(host: str = "127.0.0.1", port: int = 8050) -> None:
    _load_initial_state()
    server = ThreadingHTTPServer((host, port), ARMETDashboardHandler)
    print(f"ARMET Web Dashboard running at http://localhost:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
