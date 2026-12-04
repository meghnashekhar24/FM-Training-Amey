"""Figures for the write-up, drawn from the run's own outputs.

    W=/opt/dlami/nvme/$USER python results/make_figures.py

Reads $W/downstream_cut_results.json, $W/oof_scores_cut.parquet and the two runs'
metrics.jsonl; writes results/figures/*.png and results/summary.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("W", f"/opt/dlami/nvme/{os.environ.get('USER', 'user')}"))
OUT = HERE / "figures"
# reference palette, categorical slots 1-3 (validated all-pairs, light mode)
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TXT, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def auc_by_model(res: dict) -> None:
    feats = ["emb+raw", "raw-feature", "embeddings"]
    labels = {"emb+raw": "Embeddings + raw features", "raw-feature": "Raw features only",
              "embeddings": "Embeddings only"}
    models = [("Logistic regression", S1), ("GBDT (LightGBM)", S2), ("MLP", S3)]
    rows = {(r["features"], r["model"]): r for r in res["results"]}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for j, (m, c) in enumerate(models):
        ys = np.arange(len(feats)) + (j - 1) * 0.22
        mean = [rows[(f, m)]["roc_auc_seed_mean"] for f in feats]
        sd = [rows[(f, m)]["roc_auc_seed_sd"] for f in feats]
        ax.errorbar(mean, ys, xerr=sd, fmt="o", ms=7, color=c, ecolor=c, elinewidth=2, capsize=0,
                    label=m, markeredgecolor="white", markeredgewidth=1.5)
        if m == "Logistic regression":
            for x, y in zip(mean, ys):
                ax.annotate(f"{x:.3f}", (x, y), xytext=(8, -2), textcoords="offset points",
                            color=TXT, fontsize=9, va="center")
    ax.axvline(0.5, color=TXT2, lw=1, ls=(0, (3, 3)))
    ax.text(0.508, len(feats) - 0.62, "chance", color=TXT2, fontsize=8, va="center")
    ax.set_yticks(range(len(feats)), [labels[f] for f in feats], color=TXT)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("ROC-AUC (mean ± SD over 5 cross-validation seeds)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Default within 12 months: ROC-AUC by features and model")
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.38))
    fig.savefig(OUT / "auc_by_model.png")
    plt.close(fig)


def roc_curves() -> None:
    oof = pl.read_parquet(W / "oof_scores_cut.parquet")
    y = oof["label"].to_numpy()
    series = [("emb+raw|Logistic_regression", "Embeddings + raw, logistic regression", S1),
              ("raw-feature|GBDT_(LightGBM)", "Raw features, LightGBM", S2),
              ("embeddings|Logistic_regression", "Embeddings only, logistic regression", S3)]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for col, name, c in series:
        fpr, tpr, _ = roc_curve(y, oof[col].to_numpy())
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} ({roc_auc_score(y, oof[col].to_numpy()):.3f})")
    ax.plot([0, 1], [0, 1], color=TXT2, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_title("ROC curves, out-of-fold scores (seed 0)")
    ax.legend(loc="lower right", fontsize=8.5, title="ROC-AUC in brackets", title_fontsize=8.5)
    fig.savefig(OUT / "roc_curves.png")
    plt.close(fig)


def pretraining() -> None:
    def load(run: str):
        rows = [json.loads(l) for l in open(W / "runs" / run / "metrics.jsonl") if l.startswith("{")]
        rows = [r for r in rows if "step" in r]
        return (np.array([r["step"] for r in rows]), np.array([r["loss"] for r in rows]),
                np.array([r["mlm_acc"] for r in rows]))
    runs = [("run_cut", "run_cut: 1 epoch (750 steps)", S1), ("run_cut2", "run_cut2: 3 epochs (2,250 steps)", S2)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for run, name, c in runs:
        s, loss, acc = load(run)
        axes[0].plot(s, loss, color=c, lw=2, label=name)
        axes[1].plot(s, acc, color=c, lw=2, label=name)
    axes[0].set_title("Pretraining loss"); axes[0].set_xlabel("step")
    axes[1].set_title("Masked-token accuracy"); axes[1].set_xlabel("step")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "pretraining.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = json.loads((W / "downstream_cut_results.json").read_text())
    res2 = json.loads((W / "downstream_cut2_results.json").read_text())
    auc_by_model(res)
    roc_curves()
    pretraining()
    (HERE / "summary.json").write_text(json.dumps({"run_cut": res, "run_cut2": res2}, indent=2, default=str))
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")), "summary.json")


if __name__ == "__main__":
    main()
