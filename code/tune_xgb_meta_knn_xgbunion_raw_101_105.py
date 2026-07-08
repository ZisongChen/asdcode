#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd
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
BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"

OUT_SUMMARY = DATA_DIR / "xgb_meta_knn_xgbunion_raw_101_105_summary.csv"
OUT_FOLDS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_101_105_folds.csv"
OUT_CONFIGS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_101_105_configs.csv"
OUT_REPORT = DATA_DIR / "xgb_meta_knn_xgbunion_raw_101_105_report.txt"

N_SPLITS = 5
RANDOM_STATE = 1234
LABEL_CONFIGS = {
    101: {
        "raw_subset": "5023|2063|3043|4021|5017",
        "k": 3,
    },
    105: {
        "raw_subset": "3023|5041|3020|5019|3015|4020|5029",
        "k": 3,
    },
}
KNN_WEIGHT_MODES = ["uniform", "distance"]
META_TARGETS = ["xgb_wrong", "switch_good", "gain_good", "gain_big"]
LEAF_META_OPTIONS = ["none", "rate"]
META_THRESHOLDS = np.round(np.arange(0.10, 0.81, 0.02), 2)
LEAF_MIN_COUNT = 3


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


def best_f1_threshold(y_true, score):
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-16)
    return float(thresholds[int(np.nanargmax(f1_scores))])


def metric_row(label, variant, model_name, fold, y_true, score):
    thr = best_f1_threshold(y_true, score)
    pred = (score >= thr).astype(int)
    return {
        "positive_label": label,
        "variant": variant,
        "model": model_name,
        "fold": fold,
        "threshold": thr,
        "auc": roc_auc_score(y_true, score),
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }


def summarize(fold_df):
    summary = (
        fold_df.groupby(["positive_label", "variant", "model"], as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            auc=("auc", "mean"),
            acc=("acc", "mean"),
            f1=("f1", "mean"),
            recall=("recall", "mean"),
            auc_std=("auc", "std"),
            auc_min=("auc", "min"),
            mean_threshold=("threshold", "mean"),
        )
    )
    summary["stability_score"] = summary["auc"] - 0.3 * summary["auc_std"].fillna(0.0) + 0.2 * summary["auc_min"]
    return summary.sort_values(["positive_label", "auc", "stability_score", "f1"], ascending=[True, False, False, False])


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


def knn_predict_with_diag(X_train, y_train, X_val, k, weights):
    dist = np.abs(X_val[:, None, :] - X_train[None, :, :]).sum(axis=2)
    order = np.argsort(dist, axis=1, kind="mergesort")[:, :k]
    d = np.take_along_axis(dist, order, axis=1)
    yy = y_train[order]
    if weights == "uniform":
        probs = yy.mean(axis=1)
    else:
        probs = np.zeros(X_val.shape[0], dtype=float)
        zero_rows = (d == 0).any(axis=1)
        if zero_rows.any():
            zero_mask = d[zero_rows] == 0
            probs[zero_rows] = (yy[zero_rows] * zero_mask).sum(axis=1) / zero_mask.sum(axis=1)
        nonzero_rows = ~zero_rows
        if nonzero_rows.any():
            ww = 1.0 / np.maximum(d[nonzero_rows], 1e-12)
            probs[nonzero_rows] = (ww * yy[nonzero_rows]).sum(axis=1) / ww.sum(axis=1)
    neighbor_mean = yy.mean(axis=1)
    return probs, {
        "knn_mean_dist": d.mean(axis=1),
        "knn_min_dist": d.min(axis=1),
        "knn_agreement": np.maximum(neighbor_mean, 1.0 - neighbor_mean),
    }


def leaf_onehot(model, X_part):
    leaf_ids = model.apply(X_part).astype(int)
    tree_df = model.get_booster().trees_to_dataframe()
    blocks = []
    for tree_idx in range(leaf_ids.shape[1]):
        nodes = (
            tree_df[(tree_df["Tree"] == tree_idx) & (tree_df["Feature"] == "Leaf")]["Node"]
            .astype(int)
            .sort_values()
            .tolist()
        )
        for node in nodes:
            blocks.append((leaf_ids[:, tree_idx] == node).astype(float))
    return np.vstack(blocks).T if blocks else np.empty((len(X_part), 0))


def meta_scalar_features(p_xgb, p_knn, diag):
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


def leaf_rate_features(leaf_train, leaf_part, xgb_wrong, switch_good):
    blocks = []
    global_wrong = float(xgb_wrong.mean())
    global_switch = float(switch_good.mean())
    for col in range(leaf_train.shape[1]):
        mask = leaf_train[:, col] > 0.5
        count = int(mask.sum())
        if count >= LEAF_MIN_COUNT:
            wrong_rate = float(xgb_wrong[mask].mean())
            switch_rate = float(switch_good[mask].mean())
        else:
            wrong_rate = global_wrong
            switch_rate = global_switch
        active = leaf_part[:, col]
        blocks.append(active * wrong_rate)
        blocks.append(active * switch_rate)
        blocks.append(active * np.log1p(count))
    return np.vstack(blocks).T if blocks else np.empty((leaf_part.shape[0], 0))


def make_meta_matrix(p_xgb, p_knn, diag, leaf_train, leaf_part, xgb_wrong, switch_good, leaf_option):
    mats = [meta_scalar_features(p_xgb, p_knn, diag)]
    if leaf_option == "rate":
        mats.append(leaf_rate_features(leaf_train, leaf_part, xgb_wrong, switch_good))
    return np.hstack(mats)


def meta_models():
    return {
        "logreg_c0p2": Pipeline([
            ("scaler", StandardScaler()),
            ("meta", LogisticRegression(C=0.2, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "logreg_c1": Pipeline([
            ("scaler", StandardScaler()),
            ("meta", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "xgb_d1_n10": XGBClassifier(
            objective="binary:logistic",
            max_depth=1,
            n_estimators=10,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.5,
            reg_lambda=2.0,
            eval_metric="logloss",
            verbosity=0,
            random_state=RANDOM_STATE + 1,
            n_jobs=1,
        ),
    }


def positive_probability(model, X):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X), dtype=float)


def run_label(label, X, y_multi, feat_cols, outer_folds, base):
    cfg = LABEL_CONFIGS[label]
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    raw_idx = np.array([col_to_idx[int(c)] for c in cfg["raw_subset"].split("|")], dtype=int)
    k = int(cfg["k"])
    y_bin = (y_multi == label).astype(int)

    fold_rows = []
    config_rows = []
    for weights in KNN_WEIGHT_MODES:
        for leaf_option in LEAF_META_OPTIONS:
            variant_base = f"raw_{cfg['raw_subset']}_k{k}_{weights}_leafmeta_{leaf_option}"
            config_rows.append({
                "positive_label": label,
                "variant_base": variant_base,
                "raw_subset": cfg["raw_subset"],
                "k": k,
                "p": 1,
                "weights": weights,
                "leaf_meta_option": leaf_option,
                "knn_distance_features": "raw_only",
                "manual_leaf_weight": "none",
            })
            for fold, (train_idx, val_idx) in enumerate(outer_folds, start=1):
                y_train = y_bin[train_idx]
                y_val = y_bin[val_idx]

                xgb = base.fit_xgb(label, X[train_idx], y_train)
                p_xgb_val = xgb.predict_proba(X[val_idx])[:, 1]
                leaf_train = leaf_onehot(xgb, X[train_idx])
                leaf_val = leaf_onehot(xgb, X[val_idx])

                raw_train, raw_val = scale_subset(X[train_idx][:, raw_idx], X[val_idx][:, raw_idx])
                p_knn_val, diag_val = knn_predict_with_diag(raw_train, y_train, raw_val, k, weights)

                inner_folds = list(
                    StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold + label)
                    .split(X[train_idx], base.to_3class_label(y_multi[train_idx]))
                )
                p_xgb_oof = np.zeros(len(train_idx), dtype=float)
                p_knn_oof = np.zeros(len(train_idx), dtype=float)
                diag_oof = {
                    "knn_mean_dist": np.zeros(len(train_idx), dtype=float),
                    "knn_min_dist": np.zeros(len(train_idx), dtype=float),
                    "knn_agreement": np.zeros(len(train_idx), dtype=float),
                }

                for tr_rel, va_rel in inner_folds:
                    tr_idx = train_idx[tr_rel]
                    va_idx = train_idx[va_rel]
                    inner_xgb = base.fit_xgb(label, X[tr_idx], y_bin[tr_idx])
                    p_xgb_oof[va_rel] = inner_xgb.predict_proba(X[va_idx])[:, 1]
                    inner_raw_train, inner_raw_val = scale_subset(X[tr_idx][:, raw_idx], X[va_idx][:, raw_idx])
                    p_i, diag_i = knn_predict_with_diag(inner_raw_train, y_bin[tr_idx], inner_raw_val, k, weights)
                    p_knn_oof[va_rel] = p_i
                    for key in diag_oof:
                        diag_oof[key][va_rel] = diag_i[key]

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

                fold_rows.append(metric_row(label, variant_base, "xgb_only", fold, y_val, p_xgb_val))
                fold_rows.append(metric_row(label, variant_base, "knn_only", fold, y_val, p_knn_val))

                for target_name in META_TARGETS:
                    target = targets[target_name]
                    if len(np.unique(target)) < 2:
                        continue
                    X_meta_train = make_meta_matrix(
                        p_xgb_oof,
                        p_knn_oof,
                        diag_oof,
                        leaf_train,
                        leaf_train,
                        xgb_wrong,
                        switch_good,
                        leaf_option,
                    )
                    X_meta_val = make_meta_matrix(
                        p_xgb_val,
                        p_knn_val,
                        diag_val,
                        leaf_train,
                        leaf_val,
                        xgb_wrong,
                        switch_good,
                        leaf_option,
                    )
                    for meta_name, meta in meta_models().items():
                        meta.fit(X_meta_train, target)
                        switch_prob = positive_probability(meta, X_meta_val)
                        for thr in META_THRESHOLDS:
                            final = np.where(switch_prob >= thr, p_knn_val, p_xgb_val)
                            model_name = f"hard_{target_name}_{meta_name}_thr{thr:.2f}".replace(".", "p")
                            fold_rows.append(metric_row(label, variant_base, model_name, fold, y_val, final))

    return pd.DataFrame(fold_rows), pd.DataFrame(config_rows)


def main():
    base = load_base_module()
    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_cols = [int(c) for c in X_df.columns]
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    outer_folds = list(
        StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        .split(X, base.to_3class_label(y_multi))
    )

    fold_parts = []
    config_parts = []
    for label in LABEL_CONFIGS:
        print(f"Run XGB -> meta -> KNN for {label}", flush=True)
        fd, cd = run_label(label, X, y_multi, feat_cols, outer_folds, base)
        fold_parts.append(fd)
        config_parts.append(cd)

    fold_df = pd.concat(fold_parts, ignore_index=True)
    config_df = pd.concat(config_parts, ignore_index=True)
    summary = summarize(fold_df)
    summary = summary.merge(config_df, on=["positive_label"], how="left")
    summary = summary[summary["variant"] == summary["variant_base"]].drop(columns=["variant_base"])
    summary = summary.sort_values(["positive_label", "auc", "stability_score"], ascending=[True, False, False])

    fold_df.to_csv(OUT_FOLDS, index=False, encoding="utf-8-sig")
    config_df.to_csv(OUT_CONFIGS, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    lines = [
        "=== XGB -> meta -> KNN using XGB-union raw KNN subsets ===",
        f"data_path: {data_path}",
        f"target_col: {target_col}",
        "Structure: base XGB score, meta decides hard switch, KNN score used only when switched.",
        "KNN distance: raw subset only. No leaf in KNN distance. No manual leaf weight such as *0.08.",
        f"label_configs: {LABEL_CONFIGS}",
        f"knn_weight_modes: {KNN_WEIGHT_MODES}",
        f"leaf_meta_options: {LEAF_META_OPTIONS}",
        f"meta_targets: {META_TARGETS}",
        "",
        summary.groupby("positive_label", group_keys=False).head(30).to_string(index=False),
        "",
        "Saved:",
        str(OUT_SUMMARY),
        str(OUT_FOLDS),
        str(OUT_CONFIGS),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
