#!/usr/bin/env python3
# coding: utf-8

from collections import Counter
from itertools import combinations
from pathlib import Path
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


warnings.filterwarnings("ignore", category=UserWarning)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"

OUT_POOL = DATA_DIR / "xgb_used_union_raw_knn_subset_101_105_feature_pool.csv"
OUT_SUMMARY = DATA_DIR / "xgb_used_union_raw_knn_subset_101_105_summary.csv"
OUT_FOLDS = DATA_DIR / "xgb_used_union_raw_knn_subset_101_105_folds.csv"
OUT_REPORT = DATA_DIR / "xgb_used_union_raw_knn_subset_101_105_report.txt"

LABELS = [101, 105]
N_SPLITS = 5
RANDOM_STATE = 1234
SUBSET_SIZES = range(2, 8)
EXHAUSTIVE_MAX_SIZE = 4
BEAM_WIDTH = 300
FINAL_KEEP_PER_LABEL_SIZE = 200
KNN_K = 3
BATCH_SIZE = 512


def load_base_module():
    spec = importlib.util.spec_from_file_location("raw_leaf_meta_base", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_data_path():
    preferred = SOURCE_DIR / "filled3_总表.xlsx"
    if preferred.exists():
        return preferred
    paths = [p for p in SOURCE_DIR.glob("filled3_*.xlsx") if "leaf" not in p.name.lower()]
    if not paths:
        raise FileNotFoundError("No filled3_*.xlsx found under ASD_DATA_DIR")
    if len(paths) > 1:
        raise FileNotFoundError("Multiple filled3_*.xlsx files found and filled3_总表.xlsx is missing.")
    return paths[0]


def xgb_split_features(model, feat_cols):
    tree_df = model.get_booster().trees_to_dataframe()
    out = []
    for feature in tree_df.loc[tree_df["Feature"] != "Leaf", "Feature"]:
        if isinstance(feature, str) and feature.startswith("f") and feature[1:].isdigit():
            idx = int(feature[1:])
            if 0 <= idx < len(feat_cols):
                out.append(int(feat_cols[idx]))
    return out


def scale_train_val(train, val):
    train = train.astype(float)
    val = val.astype(float)
    med = np.nanmedian(train, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    train = np.where(np.isnan(train), med, train)
    val = np.where(np.isnan(val), med, val)
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (train - mean) / std, (val - mean) / std


def precompute_fold_distances(X, y_bin, pool_indices, folds):
    parts = []
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train, X_val = scale_train_val(X[train_idx][:, pool_indices], X[val_idx][:, pool_indices])
        per_feature_dist = np.abs(X_val[:, None, :] - X_train[None, :, :]).transpose(2, 0, 1)
        parts.append({
            "fold": fold,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "y_train": y_bin[train_idx],
            "y_val": y_bin[val_idx],
            "dist": per_feature_dist,
        })
    return parts


def knn_score_from_dist(dist, y_train, k=KNN_K):
    order = np.argsort(dist, axis=1, kind="mergesort")[:, :k]
    d = np.take_along_axis(dist, order, axis=1)
    yy = y_train[order]
    zero_rows = (d == 0).any(axis=1)
    score = np.zeros(dist.shape[0], dtype=float)
    if zero_rows.any():
        zm = d[zero_rows] == 0
        score[zero_rows] = (yy[zero_rows] * zm).sum(axis=1) / zm.sum(axis=1)
    nz = ~zero_rows
    if nz.any():
        weights = 1.0 / np.maximum(d[nz], 1e-12)
        score[nz] = (weights * yy[nz]).sum(axis=1) / weights.sum(axis=1)
    return score


def knn_scores_from_dist_batch(dist_batch, y_train, k=KNN_K):
    order = np.argpartition(dist_batch, kth=k - 1, axis=2)[:, :, :k]
    d = np.take_along_axis(dist_batch, order, axis=2)
    yy = y_train[order]
    weights = 1.0 / np.maximum(d, 1e-12)
    score = (weights * yy).sum(axis=2) / weights.sum(axis=2)

    zero_mask = d == 0
    zero_rows = zero_mask.any(axis=2)
    if zero_rows.any():
        zero_score = (yy * zero_mask).sum(axis=2) / np.maximum(zero_mask.sum(axis=2), 1)
        score = np.where(zero_rows, zero_score, score)
    return score


def best_f1_threshold(y_true, score):
    uniq = np.unique(score)
    if len(uniq) <= 1:
        return float(uniq[0]) if len(uniq) else 0.5
    best_thr = 0.5
    best_f1 = -1.0
    for thr in uniq:
        pred = (score >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def evaluate_subset(label, subset_pos, fold_parts):
    fold_rows = []
    for part in fold_parts:
        dist = part["dist"][list(subset_pos)].sum(axis=0)
        score = knn_score_from_dist(dist, part["y_train"])
        y_val = part["y_val"]
        thr = best_f1_threshold(y_val, score)
        pred = (score >= thr).astype(int)
        fold_rows.append({
            "positive_label": label,
            "fold": part["fold"],
            "threshold": thr,
            "auc": roc_auc_score(y_val, score),
            "acc": accuracy_score(y_val, pred),
            "f1": f1_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
        })
    return fold_rows


def summarize_candidate(rows):
    aucs = np.array([r["auc"] for r in rows], dtype=float)
    return {
        "auc": float(aucs.mean()),
        "auc_std": float(aucs.std(ddof=1)),
        "auc_min": float(aucs.min()),
        "stability_score": float(aucs.mean() - 0.3 * aucs.std(ddof=1) + 0.2 * aucs.min()),
        "fold1_auc": float(aucs[0]),
        "fold2_auc": float(aucs[1]),
        "fold3_auc": float(aucs[2]),
        "fold4_auc": float(aucs[3]),
        "fold5_auc": float(aucs[4]),
    }


def summarize_auc_values(aucs):
    aucs = np.asarray(aucs, dtype=float)
    return {
        "auc": float(aucs.mean()),
        "auc_std": float(aucs.std(ddof=1)),
        "auc_min": float(aucs.min()),
        "stability_score": float(aucs.mean() - 0.3 * aucs.std(ddof=1) + 0.2 * aucs.min()),
        "fold1_auc": float(aucs[0]),
        "fold2_auc": float(aucs[1]),
        "fold3_auc": float(aucs[2]),
        "fold4_auc": float(aucs[3]),
        "fold5_auc": float(aucs[4]),
    }


def evaluate_candidate_batch(label, candidates, fold_parts, pool_cols, subset_size, start_id):
    rows = []
    candidates = list(candidates)
    for batch_start in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[batch_start: batch_start + BATCH_SIZE]
        aucs = np.zeros((len(batch), len(fold_parts)), dtype=float)
        for fold_col, part in enumerate(fold_parts):
            dist_batch = np.empty((len(batch), part["dist"].shape[1], part["dist"].shape[2]), dtype=float)
            for i, subset_pos in enumerate(batch):
                dist_batch[i] = part["dist"][list(subset_pos)].sum(axis=0)
            score_batch = knn_scores_from_dist_batch(dist_batch, part["y_train"])
            for i in range(len(batch)):
                aucs[i, fold_col] = roc_auc_score(part["y_val"], score_batch[i])

        for i, subset_pos in enumerate(batch):
            feature_subset = "|".join(str(pool_cols[j]) for j in subset_pos)
            candidate_id = f"{label}_xgbunion_s{subset_size}_{start_id + batch_start + i:06d}"
            rows.append({
                "positive_label": label,
                "candidate_id": candidate_id,
                "subset_size": subset_size,
                "feature_subset": feature_subset,
                "k": KNN_K,
                "p": 1,
                "weights": "distance",
                **summarize_auc_values(aucs[i]),
            })
    return rows


def search_label(label, pool_cols, fold_parts):
    summary_rows = []
    previous_top = []
    n_features = len(pool_cols)

    for size in SUBSET_SIZES:
        if size <= EXHAUSTIVE_MAX_SIZE:
            candidates = combinations(range(n_features), size)
        else:
            expanded = set()
            for prev in previous_top:
                base = set(prev)
                for add in range(n_features):
                    if add not in base:
                        expanded.add(tuple(sorted((*prev, add))))
            candidates = sorted(expanded)

        candidates = list(candidates)
        size_rows = evaluate_candidate_batch(label, candidates, fold_parts, pool_cols, size, 1)

        size_rows = sorted(size_rows, key=lambda r: (r["auc"], r["stability_score"], r["auc_min"]), reverse=True)
        summary_rows.extend(size_rows[:FINAL_KEEP_PER_LABEL_SIZE])
        previous_top = [
            tuple(pool_cols.index(int(c)) for c in row["feature_subset"].split("|"))
            for row in size_rows[:BEAM_WIDTH]
        ]
        print(f"{label} size={size}: searched={len(size_rows)} best_auc={size_rows[0]['auc']:.6f}", flush=True)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["auc", "stability_score", "auc_min"],
        ascending=[False, False, False],
    )

    fold_rows = []
    for _, row in summary_df.head(FINAL_KEEP_PER_LABEL_SIZE).iterrows():
        subset_pos = tuple(pool_cols.index(int(c)) for c in row["feature_subset"].split("|"))
        for fr in evaluate_subset(label, subset_pos, fold_parts):
            fold_rows.append({
                "candidate_id": row["candidate_id"],
                "feature_subset": row["feature_subset"],
                "subset_size": int(row["subset_size"]),
                **fr,
            })

    return summary_df, pd.DataFrame(fold_rows)


def main():
    base = load_base_module()
    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_cols = [int(c) for c in X_df.columns]
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    y3 = base.to_3class_label(y_multi)
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y3))

    per_label_counts = {}
    union_counts = Counter()
    for label in LABELS:
        counts = Counter()
        y_bin = (y_multi == label).astype(int)
        for train_idx, _ in folds:
            model = base.fit_xgb(label, X[train_idx], y_bin[train_idx])
            counts.update(xgb_split_features(model, feat_cols))
        per_label_counts[label] = counts
        union_counts.update(counts)

    pool_rows = []
    for feature, total_count in sorted(union_counts.items(), key=lambda x: (-x[1], x[0])):
        pool_rows.append({
            "feature": feature,
            "total_split_count": total_count,
            "split_count_101": per_label_counts[101].get(feature, 0),
            "split_count_105": per_label_counts[105].get(feature, 0),
        })
    pool_df = pd.DataFrame(pool_rows)
    pool_cols = pool_df["feature"].astype(int).tolist()
    pool_indices = np.array([col_to_idx[c] for c in pool_cols], dtype=int)

    all_summary = []
    all_folds = []
    for label in LABELS:
        y_bin = (y_multi == label).astype(int)
        fold_parts = precompute_fold_distances(X, y_bin, pool_indices, folds)
        summary, fold_df = search_label(label, pool_cols, fold_parts)
        all_summary.append(summary)
        all_folds.append(fold_df)

    summary_df = pd.concat(all_summary, ignore_index=True).sort_values(
        ["positive_label", "auc", "stability_score", "auc_min"],
        ascending=[True, False, False, False],
    )
    folds_df = pd.concat(all_folds, ignore_index=True)

    pool_df.to_csv(OUT_POOL, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    folds_df.to_csv(OUT_FOLDS, index=False, encoding="utf-8-sig")

    lines = [
        "=== KNN raw subset search from union of 101/105 XGB-used features ===",
        f"data_path: {data_path}",
        f"target_col: {target_col}",
        f"outer_folds: StratifiedKFold n={N_SPLITS}, random_state={RANDOM_STATE}",
        f"feature_pool_size: {len(pool_cols)}",
        "feature_pool:",
        pool_df.to_string(index=False),
        "",
        f"subset_sizes: {list(SUBSET_SIZES)}",
        f"exhaustive_sizes: <= {EXHAUSTIVE_MAX_SIZE}",
        f"beam_width_for_larger_sizes: {BEAM_WIDTH}",
        f"batch_size: {BATCH_SIZE}",
        "KNN: raw only, p=1, weights=distance, no leaf features and no leaf weight.",
        "",
        "Top results:",
        summary_df.groupby("positive_label", group_keys=False).head(20).to_string(index=False),
        "",
        "Saved:",
        str(OUT_POOL),
        str(OUT_SUMMARY),
        str(OUT_FOLDS),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
