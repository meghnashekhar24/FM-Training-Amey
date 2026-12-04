"""Downstream task: will a customer reach 90+ days past due in the 12 months after the cut?

    python downstream_cut.py [--cut 2027-10-01] [--seeds 0] [--work $W]

Label  : 1 if any product has days_delinquent >= 90 in product_snapshot with
         cut <= snapshot_date < cut + 12 months.
Drop   : customers already 90+ DPD on any snapshot before the cut (the task is who
         *starts* defaulting).
Inputs : embeddings_cut.parquet (pragmatiq embed on data cut at --cut, so no event in
         the window was ever seen by tokenizer, pretraining or embedding).
Eval   : stratified 5-fold CV, each customer scored by a model that never saw it;
         pooled out-of-fold scores -> ROC-AUC, PR-AUC, recall in top 5%, with 95%
         ranges from 1,000 bootstrap resamples of customers.

Also writes $W/labels/default_12m.parquet in pragmatiq's label contract
(user_id, eval_ts, label) so `pragmatiq probe` can be run on the same task, and
evaluates a hand-crafted raw-table feature baseline (pre-cut only) for reference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
W_DEFAULT = os.environ.get("W", f"/opt/dlami/nvme/{os.environ.get('USER', 'user')}")


# ---------------------------------------------------------------- labels
def build_labels(raw: Path, cut: dt.datetime) -> tuple[pl.DataFrame, dict]:
    end = cut.replace(year=cut.year + 1)
    ps = pl.scan_parquet(raw / "product_snapshot" / "*.parquet").select(
        "customer_id", pl.col("snapshot_date").cast(pl.Datetime("us")), "days_delinquent")
    bad = ps.filter(pl.col("days_delinquent") >= 90)
    window = set(bad.filter((pl.col("snapshot_date") >= cut) & (pl.col("snapshot_date") < end))
                 .select("customer_id").unique().collect().to_series().to_list())
    prior = set(bad.filter(pl.col("snapshot_date") < cut)
                .select("customer_id").unique().collect().to_series().to_list())
    cust = pl.read_parquet(raw / "customer_profile" / "*.parquet", columns=["customer_id"]).to_series().to_list()
    lab = pl.DataFrame({"user_id": cust}).with_columns(
        pl.col("user_id").is_in(list(window)).cast(pl.Int8).alias("label"),
        pl.col("user_id").is_in(list(prior)).alias("prior_delinquent"),
    )
    counts = {"window_90dpd": len(window), "prior_90dpd": len(prior),
              "both": len(window & prior), "new_defaulters": len(window - prior)}
    return lab, counts


# ---------------------------------------------------------------- features
def load_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    t = pq.read_table(path)
    uids = t.column("user_id").to_pylist()
    emb_cols = [c for c in t.column_names if c != "user_id"]
    if len(emb_cols) == 1:  # one list/fixed-size-list column
        X = np.asarray(t.column(emb_cols[0]).to_pylist(), dtype=np.float32)
    else:                   # wide e_0..e_n columns
        X = np.column_stack([t.column(c).to_numpy() for c in emb_cols]).astype(np.float32)
    return uids, X


def raw_baseline_features(raw: Path, cut: dt.datetime) -> pl.DataFrame:
    """Simple pre-cut features from the raw tables (reference for the embeddings)."""
    c = pl.lit(cut)
    ps = (pl.scan_parquet(raw / "product_snapshot" / "*.parquet")
          .with_columns(pl.col("snapshot_date").cast(pl.Datetime("us")))
          .filter(pl.col("snapshot_date") < c))
    recent = ps.filter(pl.col("snapshot_date") >= c - pl.duration(days=182))
    f_ps = ps.group_by("customer_id").agg(
        pl.col("days_delinquent").max().alias("max_dpd"),
        (pl.col("days_delinquent") > 0).mean().alias("frac_snap_dpd"),
        pl.col("instalments_missed_count").max().alias("max_missed"),
        pl.col("overdue_amount").cast(pl.Float64).max().alias("max_overdue"),
        pl.col("product_id").n_unique().alias("n_products"),
        (pl.col("product_type") == "CREDIT_CARD").any().cast(pl.Int8).alias("has_cc"),
    )
    f_rc = recent.group_by("customer_id").agg(
        pl.col("days_delinquent").max().alias("max_dpd_6m"),
        (pl.col("current_balance").cast(pl.Float64) / pl.col("credit_limit").cast(pl.Float64)).max().alias("max_util_6m"),
    )
    cs = (pl.scan_parquet(raw / "customer_snapshot" / "*.parquet")
          .with_columns(pl.col("snapshot_date").cast(pl.Datetime("us")))
          .filter(pl.col("snapshot_date") < c).sort("snapshot_date")
          .group_by("customer_id").agg(
              pl.col("credit_score_bureau").last().alias("bureau"),
              pl.col("credit_score_internal").cast(pl.Float64).last().alias("internal_score"),
              pl.col("total_aum").cast(pl.Float64).last().alias("aum")))
    tx = (pl.scan_parquet(raw / "txn_event" / "*.parquet")
          .filter(pl.col("event_timestamp") < c)
          .group_by("customer_id").agg(
              pl.len().alias("n_txn"),
              (pl.col("decision") == "DECLINED").mean().alias("decline_rate"),
              (pl.col("decline_category") == "INSUFFICIENT_FUNDS").sum().alias("n_nsf")))
    out = f_ps.join(f_rc, on="customer_id", how="left").join(cs, on="customer_id", how="left") \
              .join(tx, on="customer_id", how="left")
    return out.rename({"customer_id": "user_id"}).collect()


# ---------------------------------------------------------------- models
def models(pos_weight: float, seed: int) -> dict:
    return {
        "Logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)),
        "GBDT (LightGBM)": lambda: lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.02, num_leaves=7, max_depth=3, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
            scale_pos_weight=pos_weight, random_state=seed, verbose=-1),
        "MLP": lambda: make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True,
                                            validation_fraction=0.15, max_iter=300, random_state=seed)),
    }


def oof_scores(X: np.ndarray, y: np.ndarray, make, seed: int) -> np.ndarray:
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = make()
        m.fit(np.nan_to_num(X[tr]), y[tr])
        s[te] = m.predict_proba(np.nan_to_num(X[te]))[:, 1]
    return s


def recall_top(y: np.ndarray, s: np.ndarray, frac: float = 0.05) -> float:
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-s, kind="stable")[:k]
    return y[top].sum() / max(y.sum(), 1)


def metrics(y, s):
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s), "recall_top5": recall_top(y, s)}


def bootstrap(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in ("roc_auc", "pr_auc", "recall_top5")}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        for k, v in metrics(y[i], s[i]).items():
            vals[k].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def evaluate(name: str, X, y, seeds, results, oof_store, uids):
    pw = (len(y) - y.sum()) / max(y.sum(), 1)
    for mname, make in models(pw, seeds[0]).items():
        per_seed = []
        for sd in seeds:
            mk = models(pw, sd)[mname]
            s = oof_scores(X, y, mk, sd)
            per_seed.append(metrics(y, s))
            if sd == seeds[0]:
                oof_store[f"{name}|{mname}"] = s
                ci = bootstrap(y, s)
                point = per_seed[0]
        row = {"features": name, "model": mname, **{k: float(v) for k, v in point.items()},
               **{f"{k}_ci": v for k, v in ci.items()}}
        if len(seeds) > 1:
            for k in ("roc_auc", "pr_auc", "recall_top5"):
                arr = np.array([p[k] for p in per_seed])
                row[f"{k}_seed_mean"], row[f"{k}_seed_sd"] = float(arr.mean()), float(arr.std())
        results.append(row)
        print(fmt_row(row), flush=True)


def fmt_row(r):
    f = lambda k: f"{r[k]:.3f} [{r[k+'_ci'][0]:.3f}-{r[k+'_ci'][1]:.3f}]"
    extra = f"  (ROC-AUC over seeds {r['roc_auc_seed_mean']:.3f} ± {r['roc_auc_seed_sd']:.3f})" if "roc_auc_seed_mean" in r else ""
    return f"{r['features']:<11} {r['model']:<20} ROC-AUC {f('roc_auc')}  PR-AUC {f('pr_auc')}  recall@5% {f('recall_top5')}{extra}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(Path.home() / "project" / "raw"))
    ap.add_argument("--work", default=W_DEFAULT)
    ap.add_argument("--emb", default=None, help="default: $work/embeddings_cut.parquet")
    ap.add_argument("--cut", default="2027-10-01")
    ap.add_argument("--seeds", default="0", help="comma list of CV seeds, e.g. 0,1,2,3,4")
    ap.add_argument("--tag", default="cut")
    a = ap.parse_args()
    raw, work, cut = Path(a.raw), Path(a.work), dt.datetime.fromisoformat(a.cut)
    seeds = [int(s) for s in a.seeds.split(",")]

    lab, counts = build_labels(raw, cut)
    print("label counts:", counts)
    uids, X = load_embeddings(Path(a.emb or work / f"embeddings_{a.tag}.parquet"))
    emb = pl.DataFrame({"user_id": uids, "_row": np.arange(len(uids))})
    task = emb.join(lab, on="user_id", how="inner")
    n_emb_prior = int(task["prior_delinquent"].sum())
    task = task.filter(~pl.col("prior_delinquent"))
    y = task["label"].to_numpy().astype(int)
    Xe = X[task["_row"].to_numpy()]
    print(f"embeddings: {X.shape[0]:,} x {X.shape[1]}; dropped {n_emb_prior} already-delinquent")
    print(f"task population: {len(y):,} customers, {y.sum()} defaulters ({y.mean():.2%}); PR-AUC chance {y.mean():.4f}")

    # Persist labels (ours + pragmatiq contract for `pragmatiq probe`).
    task.select("user_id", "label").write_parquet(work / f"labels_{a.tag}.parquet")
    (work / "labels").mkdir(exist_ok=True)
    pq.write_table(pa.table({
        "user_id": pa.array(task["user_id"].to_list(), pa.string()),
        "eval_ts": pa.array([cut] * len(y), pa.timestamp("us")),
        "label": pa.array(y, pa.int8())}), work / "labels" / "default_12m.parquet")

    results, oof = [], {}
    evaluate("embeddings", Xe, y, seeds, results, oof, task["user_id"])

    base = task.select("user_id").join(raw_baseline_features(raw, cut), on="user_id", how="left")
    Xb = base.drop("user_id").to_numpy().astype(np.float64)
    evaluate("raw-feature", Xb, y, seeds, results, oof, task["user_id"])
    # Does the foundation model add anything on top of the hand-made features?
    evaluate("emb+raw", np.hstack([Xe, np.nan_to_num(Xb)]), y, seeds, results, oof, task["user_id"])

    pl.DataFrame({"user_id": task["user_id"], "label": y,
                  **{k.replace(" ", "_"): v for k, v in oof.items()}}).write_parquet(work / f"oof_scores_{a.tag}.parquet")
    summary = {"cut": a.cut, "label_counts": counts, "embeddings": list(X.shape),
               "dropped_prior_delinquent": n_emb_prior, "n_task": int(len(y)), "n_pos": int(y.sum()),
               "seeds": seeds, "results": results}
    (work / f"downstream_{a.tag}_results.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {work}/labels_{a.tag}.parquet, oof_scores_{a.tag}.parquet, downstream_{a.tag}_results.json, labels/default_12m.parquet")


if __name__ == "__main__":
    main()
