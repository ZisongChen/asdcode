#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


warnings.filterwarnings("ignore", category=UserWarning)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()

TARGET_COLUMN = os.environ.get("ASD_TARGET_COLUMN", "label")
LABELS = [101, 105]
N_SPLITS = 5
RANDOM_STATE = 1234
TOP_RAW_CSV = DATA_DIR / "selected_raw_feature_subset_101_105_top.csv"

OUT_SUMMARY = DATA_DIR / "raw_knn_leaf_meta_only_101_105_summary.csv"
OUT_FOLDS = DATA_DIR / "raw_knn_leaf_meta_only_101_105_folds.csv"
OUT_CANDIDATES = DATA_DIR / "raw_knn_leaf_meta_only_101_105_candidates.csv"
OUT_REPORT = DATA_DIR / "raw_knn_leaf_meta_only_101_105_report.txt"

TOP_UNIQUE_SUBSETS = 8
META_THRESHOLDS = np.round(np.arange(0.08, 0.83, 0.05), 2)
LEAF_MIN_COUNT = 3

XGB_PARAMS = {
    101: {
        "objective": "binary:logistic",
        "max_depth": 2,
        "n_estimators": 3,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.3,
        "gamma": 0.5,
        "min_child_weight": 5.0,
        "reg_alpha": 0.5,
        "reg_lambda": 0.3,
        "scale_pos_weight": 5.0,
        "max_delta_step": 1,
        "random_state": 7,
        "eval_metric": "logloss",
        "verbosity": 0,
        "n_jobs": 1,
    },
    105: {
        "objective": "binary:logistic",
        "max_depth": 2,
        "n_estimators": 3,
        "learning_rate": 0.02,
        "subsample": 0.35,
        "colsample_bytree": 0.3,
        "gamma": 5.0,
        "min_child_weight": 1.0,
        "reg_alpha": 0.5,
        "reg_lambda": 0.05,
        "scale_pos_weight": 1.25,
        "max_delta_step": 3,
        "random_state": 2024,
        "eval_metric": "logloss",
        "verbosity": 0,
        "n_jobs": 1,
    },
}


def find_data_path():
    paths = [p for p in SOURCE_DIR.glob("filled3_*.xlsx") if "leaf" not in p.name.lower()]
    if not paths:
        raise FileNotFoundError("No filled3_*.xlsx found under ASD_DATA_DIR")
    return paths[0]


def find_target_column(df):
    if TARGET_COLUMN in df.columns:
        return TARGET_COLUMN
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        labels = set(values.astype(int).unique().tolist())
        if {101, 105}.issubset(labels) and labels.issubset({101, 102, 103, 104, 105}):
            return col
    raise KeyError("Could not find target label column.")


def to_3class_label(y):
    return np.where(np.isin(y, [101, 105]), y, 0).astype(int)


def fit_xgb(label, X_train, y_train):
    model = XGBClassifier(**XGB_PARAMS[label])
    model.fit(X_train, y_train, verbose=False)
    return model


def leaf_onehot(model, X_part):
    leaf_ids = model.apply(X_part).astype(int)
    tree_df = model.get_booster().trees_to_dataframe()
    blocks = []
    names = []
    for tree_idx in range(leaf_ids.shape[1]):
        nodes = (
            tree_df[(tree_df["Tree"] == tree_idx) & (tree_df["Feature"] == "Leaf")]["Node"]
            .astype(int)
            .sort_values()
            .tolist()
        )
        for node in nodes:
            blocks.append((leaf_ids[:, tree_idx] == node).astype(float))
            names.append(f"tree{tree_idx}_node{node}")
    mat = np.vstack(blocks).T if blocks else np.empty((len(X_part), 0))
    return mat, names


def leaf_stats_features(leaf_train, leaf_val, xgb_wrong_train, switch_good_train):
    features = []
    global_wrong = float(xgb_wrong_train.mean())
    global_switch = float(switch_good_train.mean())
    for leaf_col in range(leaf_train.shape[1]):
        mask = leaf_train[:, leaf_col] > 0.5
        count = int(mask.sum())
        if count >= LEAF_MIN_COUNT:
            wrong_rate = float(xgb_wrong_train[mask].mean())
            switch_rate = float(switch_good_train[mask].mean())
        else:
            wrong_rate = global_wrong
            switch_rate = global_switch
        active = leaf_val[:, leaf_col]
        features.append(active * wrong_rate)
        features.append(active * switch_rate)
        features.append(active * np.log1p(count))
    return np.vstack(features).T if features else np.empty((leaf_val.shape[0], 0))


def leaf_meta_features(leaf_train, leaf_val, xgb_wrong_train, switch_good_train):
    stats = leaf_stats_features(leaf_train, leaf_val, xgb_wrong_train, switch_good_train)
    return np.hstack([stats, leaf_val])


def scale_subset(train, val):
    train = train.astype(float).copy()
    val = val.astype(float).copy()
    med = np.nanmedian(train, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    train = np.where(np.isnan(train), med, train)
    val = np.where(np.isnan(val), med, val)
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (train - mean) / std, (val - mean) / std


def knn_predict_with_diag(X_train, y_train, X_val, k, p, weights):
    probs = np.zeros(X_val.shape[0], dtype=float)
    mean_dist = np.zeros(X_val.shape[0], dtype=float)
    min_dist = np.zeros(X_val.shape[0], dtype=float)
    agreement = np.zeros(X_val.shape[0], dtype=float)
    for i, row in enumerate(X_val):
        diff = np.abs(X_train - row)
        dist = diff.sum(axis=1) if p == 1 else np.sqrt((diff ** 2).sum(axis=1))
        order = np.argsort(dist, kind="mergesort")[:k]
        d = dist[order]
        yy = y_train[order]
        if weights == "uniform":
            probs[i] = float(yy.mean())
        else:
            zero = d == 0
            if zero.any():
                probs[i] = float(yy[zero].mean())
            else:
                ww = 1.0 / np.maximum(d, 1e-12)
                probs[i] = float(np.dot(ww, yy) / ww.sum())
        mean_dist[i] = float(d.mean())
        min_dist[i] = float(d.min())
        agreement[i] = float(max(yy.mean(), 1.0 - yy.mean()))
    return probs, {"knn_mean_dist": mean_dist, "knn_min_dist": min_dist, "knn_agreement": agreement}


def best_f1_threshold(y_true, score):
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-16)
    return float(thresholds[int(np.nanargmax(f1_scores))])


def fold_metric_row(model, label, candidate_id, fold, y_true, score):
    thr = best_f1_threshold(y_true, score)
    pred = (score >= thr).astype(int)
    return {
        "model": model,
        "positive_label": label,
        "candidate_id": candidate_id,
        "fold": fold,
        "threshold": thr,
        "auc": roc_auc_score(y_true, score),
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }


def summarize(fold_df):
    return (
        fold_df.groupby(["positive_label", "candidate_id", "model"], as_index=False)
        .agg(
            auc=("auc", "mean"),
            acc=("acc", "mean"),
            f1=("f1", "mean"),
            recall=("recall", "mean"),
            auc_std=("auc", "std"),
            auc_min=("auc", "min"),
            mean_threshold=("threshold", "mean"),
        )
        .sort_values(["positive_label", "auc", "f1"], ascending=[True, False, False])
    )


def meta_features(p_xgb, p_knn, diag):
    diff = p_xgb - p_knn
    return np.vstack([
        p_xgb,
        p_knn,
        diff,
        np.abs(diff),
        0.5 * (p_xgb + p_knn),
        np.abs(p_xgb - 0.5),
        np.abs(p_knn - 0.5),
        diag["knn_mean_dist"],
        diag["knn_min_dist"],
        diag["knn_agreement"],
    ]).T


def build_meta_models():
    return {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("meta", LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "xgb_d1_n5": XGBClassifier(
            objective="binary:logistic",
            max_depth=1,
            n_estimators=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.2,
            reg_lambda=1.0,
            eval_metric="logloss",
            verbosity=0,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }


def positive_probability(model, X):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X), dtype=float)


def load_candidates(label, x_columns):
    top = pd.read_csv(TOP_RAW_CSV)
    part = top[top["positive_label"].astype(int) == label].copy()
    rows = []
    seen = set()
    for _, row in part.iterrows():
        key = (row["feature_subset"], int(row["k"]), int(row["p"]), row["weights"])
        if key in seen:
            continue
        seen.add(key)
        cols = [c for c in str(row["feature_subset"]).split("|") if c]
        if not all(int(c) in x_columns for c in cols):
            continue
        rows.append({
            "positive_label": label,
            "candidate_id": f"{label}_raw_{len(rows) + 1}",
            "feature_subset": row["feature_subset"],
            "k": int(row["k"]),
            "p": int(row["p"]),
            "weights": row["weights"],
            "source_auc": float(row["auc"]),
        })
        if len(rows) >= TOP_UNIQUE_SUBSETS:
            break
    return rows


def run_label(label, X, col_to_idx, y_multi, outer_folds):
    y_bin = (y_multi == label).astype(int)
    candidates = load_candidates(label, set(col_to_idx))
    fold_rows = []
    candidate_rows = []

    for cand in candidates:
        candidate_rows.append(cand)
        subset_idx = np.array([col_to_idx[int(c)] for c in cand["feature_subset"].split("|")], dtype=int)
        k, p, weights = cand["k"], cand["p"], cand["weights"]
        for fold, (train_idx, val_idx) in enumerate(outer_folds, start=1):
            y_train = y_bin[train_idx]
            y_val = y_bin[val_idx]
            xgb = fit_xgb(label, X[train_idx], y_train)
            p_xgb_val = xgb.predict_proba(X[val_idx])[:, 1]
            leaf_train, _ = leaf_onehot(xgb, X[train_idx])
            leaf_val, _ = leaf_onehot(xgb, X[val_idx])
            raw_train, raw_val = scale_subset(X[train_idx][:, subset_idx], X[val_idx][:, subset_idx])
            p_knn_val, diag_val = knn_predict_with_diag(raw_train, y_train, raw_val, k, p, weights)
            fold_rows.append(fold_metric_row("xgb_only", label, cand["candidate_id"], fold, y_val, p_xgb_val))
            fold_rows.append(fold_metric_row("knn_raw_subset", label, cand["candidate_id"], fold, y_val, p_knn_val))

            inner_folds = list(
                StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold + label)
                .split(X[train_idx], to_3class_label(y_multi[train_idx]))
            )
            p_xgb_oof = np.zeros(len(train_idx), dtype=float)
            p_knn_oof = np.zeros(len(train_idx), dtype=float)
            diag_oof = {
                "knn_mean_dist": np.zeros(len(train_idx), dtype=float),
                "knn_min_dist": np.zeros(len(train_idx), dtype=float),
                "knn_agreement": np.zeros(len(train_idx), dtype=float),
            }
            for inner_train_rel, inner_val_rel in inner_folds:
                inner_train_idx = train_idx[inner_train_rel]
                inner_val_idx = train_idx[inner_val_rel]
                inner_xgb = fit_xgb(label, X[inner_train_idx], y_bin[inner_train_idx])
                p_xgb_oof[inner_val_rel] = inner_xgb.predict_proba(X[inner_val_idx])[:, 1]
                inner_raw_train, inner_raw_val = scale_subset(
                    X[inner_train_idx][:, subset_idx],
                    X[inner_val_idx][:, subset_idx],
                )
                p_oof, diag = knn_predict_with_diag(inner_raw_train, y_bin[inner_train_idx], inner_raw_val, k, p, weights)
                p_knn_oof[inner_val_rel] = p_oof
                for key, arr in diag.items():
                    diag_oof[key][inner_val_rel] = arr

            xgb_thr = best_f1_threshold(y_train, p_xgb_oof)
            knn_thr = best_f1_threshold(y_train, p_knn_oof)
            xgb_pred = (p_xgb_oof >= xgb_thr).astype(int)
            knn_pred = (p_knn_oof >= knn_thr).astype(int)
            xgb_wrong = (xgb_pred != y_train).astype(int)
            switch_good = ((xgb_pred != y_train) & (knn_pred == y_train)).astype(int)
            xgb_loss = np.abs(y_train - p_xgb_oof)
            knn_loss = np.abs(y_train - p_knn_oof)
            targets = {
                "xgb_wrong": xgb_wrong,
                "switch_good": switch_good,
                "gain_good": (knn_loss < xgb_loss).astype(int),
                "gain_big": ((xgb_loss - knn_loss) > 0.05).astype(int),
            }
            leaf_meta_train = leaf_meta_features(leaf_train, leaf_train, xgb_wrong, switch_good)
            leaf_meta_val = leaf_meta_features(leaf_train, leaf_val, xgb_wrong, switch_good)
            X_meta_train = np.hstack([meta_features(p_xgb_oof, p_knn_oof, diag_oof), leaf_meta_train])
            X_meta_val = np.hstack([meta_features(p_xgb_val, p_knn_val, diag_val), leaf_meta_val])
            for target_name, target in targets.items():
                if len(np.unique(target)) < 2:
                    continue
                for meta_name, meta in build_meta_models().items():
                    meta.fit(X_meta_train, target)
                    switch_prob = positive_probability(meta, X_meta_val)
                    for thr in META_THRESHOLDS:
                        final = np.where(switch_prob >= thr, p_knn_val, p_xgb_val)
                        fold_rows.append(fold_metric_row(
                            f"cascade_{target_name}_{meta_name}_thr{thr:.2f}",
                            label,
                            cand["candidate_id"],
                            fold,
                            y_val,
                            final,
                        ))
    return pd.DataFrame(fold_rows), pd.DataFrame(candidate_rows)


def main():
    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_cols = [int(c) for c in X_df.columns]
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    outer_folds = list(
        StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        .split(X, to_3class_label(y_multi))
    )

    fold_parts = []
    candidate_parts = []
    for label in LABELS:
        print(f"Run raw subset switch meta for {label}", flush=True)
        fd, cd = run_label(label, X, col_to_idx, y_multi, outer_folds)
        fold_parts.append(fd)
        candidate_parts.append(cd)

    fold_df = pd.concat(fold_parts, ignore_index=True)
    cand_df = pd.concat(candidate_parts, ignore_index=True)
    summary = summarize(fold_df)
    summary = summary.merge(cand_df, on=["positive_label", "candidate_id"], how="left")

    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    fold_df.to_csv(OUT_FOLDS, index=False, encoding="utf-8-sig")
    cand_df.to_csv(OUT_CANDIDATES, index=False, encoding="utf-8-sig")

    lines = [
        "=== Raw KNN + leaf meta-only switch/gain meta for 101/105 ===",
        f"data_path: {data_path}",
        f"top_unique_subsets_per_label: {TOP_UNIQUE_SUBSETS}",
        "KNN distance: raw subset only",
        "meta extras: fold-aware leaf one-hot + leaf xgb_wrong/switch_good rates",
        "meta targets: xgb_wrong, switch_good, gain_good, gain_big",
        "",
        summary.groupby("positive_label", group_keys=False).head(20).to_string(index=False),
        "",
        "Saved:",
        str(OUT_SUMMARY),
        str(OUT_FOLDS),
        str(OUT_CANDIDATES),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
