#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import importlib.util
import json
import pickle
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
CASCADE_SCRIPT = CODE_DIR / "tune_xgb_meta_knn_xgbunion_raw_101_105.py"
SELECTED_CONFIGS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_selected_configs.csv"

MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
OUT_MANIFEST = MODEL_DIR / "manifest.json"
OUT_FOLDS = MODEL_DIR / "cv5_saved_model_folds.csv"
OUT_PREDS = MODEL_DIR / "cv5_saved_model_predictions.csv"
OUT_REPORT = MODEL_DIR / "cv5_saved_model_report.txt"

N_SPLITS = 5
RANDOM_STATE = 1234
CLASS_ORDER = [0, 101, 105]
COMBINE_METHOD = "logit_softmax"
DECISION_RULE = "mild_first_score_threshold_0p5"
MILD_FIRST_THRESHOLD_101 = 0.5
MILD_FIRST_THRESHOLD_105 = 0.5


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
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


def fit_scaler(train):
    train = train.astype(float).copy()
    med = np.nanmedian(train, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = np.where(np.isnan(train), med, train)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return {"median": med, "mean": mean, "std": std}


def apply_scaler(X, scaler):
    X = X.astype(float).copy()
    X = np.where(np.isnan(X), scaler["median"], X)
    return (X - scaler["mean"]) / scaler["std"]


def build_binary_fold_package(label, config, fold, train_idx, val_idx, X, y_multi, feat_cols, base, cas):
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    raw_cols = [int(c) for c in str(config["raw_subset"]).split("|")]
    raw_idx = np.array([col_to_idx[c] for c in raw_cols], dtype=int)
    k = int(config["k"])
    weights = str(config["weights"])
    leaf_option = str(config["leaf_meta_option"])
    target_name = str(config["target_name"])
    meta_name = str(config["meta_name"])
    meta_thr = float(config["meta_thr"])
    y_bin = (y_multi == label).astype(int)
    y_train = y_bin[train_idx]
    y_val = y_bin[val_idx]

    xgb = base.fit_xgb(label, X[train_idx], y_train)
    p_xgb_val = xgb.predict_proba(X[val_idx])[:, 1]
    leaf_train = cas.leaf_onehot(xgb, X[train_idx])
    leaf_val = cas.leaf_onehot(xgb, X[val_idx])

    scaler = fit_scaler(X[train_idx][:, raw_idx])
    raw_train = apply_scaler(X[train_idx][:, raw_idx], scaler)
    raw_val = apply_scaler(X[val_idx][:, raw_idx], scaler)
    p_knn_val, diag_val = cas.knn_predict_with_diag(raw_train, y_train, raw_val, k, weights)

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

        inner_scaler = fit_scaler(X[tr_idx][:, raw_idx])
        inner_raw_train = apply_scaler(X[tr_idx][:, raw_idx], inner_scaler)
        inner_raw_val = apply_scaler(X[va_idx][:, raw_idx], inner_scaler)
        p_i, diag_i = cas.knn_predict_with_diag(inner_raw_train, y_bin[tr_idx], inner_raw_val, k, weights)
        p_knn_oof[va_rel] = p_i
        for key in diag_oof:
            diag_oof[key][va_rel] = diag_i[key]

    xgb_thr = cas.best_f1_threshold(y_train, p_xgb_oof)
    knn_thr = cas.best_f1_threshold(y_train, p_knn_oof)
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
    target = targets[target_name]
    if len(np.unique(target)) < 2:
        raise RuntimeError(f"Selected config target is single-class: label={label} fold={fold}")

    X_meta_train = cas.make_meta_matrix(
        p_xgb_oof, p_knn_oof, diag_oof, leaf_train, leaf_train, xgb_wrong, switch_good, leaf_option
    )
    X_meta_val = cas.make_meta_matrix(
        p_xgb_val, p_knn_val, diag_val, leaf_train, leaf_val, xgb_wrong, switch_good, leaf_option
    )
    meta = cas.meta_models()[meta_name]
    meta.fit(X_meta_train, target)
    switch_prob = cas.positive_probability(meta, X_meta_val)
    final = np.where(switch_prob >= meta_thr, p_knn_val, p_xgb_val)

    package = {
        "label": label,
        "fold": fold,
        "config": {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(config).items()},
        "raw_cols": raw_cols,
        "raw_idx": raw_idx,
        "knn_k": k,
        "knn_weights": weights,
        "leaf_meta_option": leaf_option,
        "target_name": target_name,
        "meta_name": meta_name,
        "meta_threshold": meta_thr,
        "xgb_model": xgb,
        "meta_model": meta,
        "knn_scaler": scaler,
        "knn_train_raw_scaled": raw_train,
        "knn_train_y": y_train,
        "leaf_train": leaf_train,
        "xgb_wrong": xgb_wrong,
        "switch_good": switch_good,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "xgb_threshold_f1_inner": xgb_thr,
        "knn_threshold_f1_inner": knn_thr,
    }
    metrics = {
        "positive_label": label,
        "fold": fold,
        "auc": roc_auc_score(y_val, final),
        "xgb_auc": roc_auc_score(y_val, p_xgb_val),
        "knn_auc": roc_auc_score(y_val, p_knn_val),
        "acc": accuracy_score(y_val, (final >= cas.best_f1_threshold(y_val, final)).astype(int)),
        "f1": f1_score(y_val, (final >= cas.best_f1_threshold(y_val, final)).astype(int), zero_division=0),
        "recall": recall_score(y_val, (final >= cas.best_f1_threshold(y_val, final)).astype(int), zero_division=0),
    }
    return package, final, metrics


def logit_softmax(score101, score105):
    eps = 1e-6
    l101 = np.log(np.clip(score101, eps, 1 - eps) / np.clip(1 - score101, eps, 1 - eps))
    l105 = np.log(np.clip(score105, eps, 1 - eps) / np.clip(1 - score105, eps, 1 - eps))
    logits = np.column_stack([np.zeros_like(l101), l101, l105])
    logits -= logits.max(axis=1, keepdims=True)
    proba = np.exp(logits)
    return proba / proba.sum(axis=1, keepdims=True)


def mild_first_pred(score101, score105, thr101=MILD_FIRST_THRESHOLD_101, thr105=MILD_FIRST_THRESHOLD_105):
    pred = np.zeros(len(score101), dtype=int)
    pred[score101 >= thr101] = 101
    pred[(pred == 0) & (score105 >= thr105)] = 105
    return pred


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    cas = load_module("cas_xgb_meta_knn", CASCADE_SCRIPT)
    configs = pd.read_csv(SELECTED_CONFIGS)

    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_cols = [int(c) for c in X_df.columns]
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    y3 = base.to_3class_label(y_multi)
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y3))

    score_by_label = {101: np.zeros(len(y3), dtype=float), 105: np.zeros(len(y3), dtype=float)}
    fold_metric_rows = []
    model_files = []

    for _, config in configs.iterrows():
        label = int(config["positive_label"])
        for fold, (train_idx, val_idx) in enumerate(folds, start=1):
            print(f"Save label={label} fold={fold}", flush=True)
            package, score, metrics = build_binary_fold_package(
                label, config, fold, train_idx, val_idx, X, y_multi, feat_cols, base, cas
            )
            score_by_label[label][val_idx] = score
            filename = f"label_{label}_fold_{fold}.pkl"
            path = MODEL_DIR / filename
            with path.open("wb") as f:
                pickle.dump(package, f, protocol=pickle.HIGHEST_PROTOCOL)
            model_files.append({"label": label, "fold": fold, "file": filename})
            fold_metric_rows.append(metrics)

    proba = logit_softmax(score_by_label[101], score_by_label[105])
    pred = mild_first_pred(score_by_label[101], score_by_label[105])
    pred_df = pd.DataFrame({
        "row_index0": np.arange(len(y3)),
        "excel_row": np.arange(len(y3)) + 2,
        "true_label": y_multi,
        "true_3class": y3,
        "score_101": score_by_label[101],
        "score_105": score_by_label[105],
        "p0": proba[:, 0],
        "p101": proba[:, 1],
        "p105": proba[:, 2],
        "pred": pred,
        "decision_rule": DECISION_RULE,
    })
    multiclass = {
        "macro_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="macro"),
        "weighted_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="weighted"),
        "macro_ovo_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovo", average="macro"),
        "accuracy": accuracy_score(y3, pred),
        "decision_rule": DECISION_RULE,
        "mild_first_threshold_101": MILD_FIRST_THRESHOLD_101,
        "mild_first_threshold_105": MILD_FIRST_THRESHOLD_105,
    }

    manifest = {
        "data_path": str(data_path),
        "target_col": str(target_col),
        "created_by": "save_xgb_meta_knn_xgbunion_raw_3class_cv5_models.py",
        "structure": "per-fold binary cascades for 101 and 105; XGB -> meta -> KNN hard switch; logit_softmax 3-class proba with mild-first threshold decision",
        "class_order": CLASS_ORDER,
        "combine_method": COMBINE_METHOD,
        "decision_rule": DECISION_RULE,
        "decision_thresholds": {
            "score_101": MILD_FIRST_THRESHOLD_101,
            "score_105": MILD_FIRST_THRESHOLD_105,
        },
        "outer_cv": {"n_splits": N_SPLITS, "shuffle": True, "random_state": RANDOM_STATE},
        "manual_leaf_weight": "none",
        "knn_distance_features": "raw_only",
        "selected_configs": configs.drop(columns=[c for c in configs.columns if c.startswith("Unnamed")], errors="ignore").to_dict(orient="records"),
        "model_files": model_files,
        "multiclass_oof": multiclass,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(fold_metric_rows).to_csv(OUT_FOLDS, index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_PREDS, index=False, encoding="utf-8-sig")

    lines = [
        "=== Saved CV5 models for XGB -> meta -> KNN 3-class cascade ===",
        f"model_dir: {MODEL_DIR}",
        f"data_path: {data_path}",
        "Saved 10 pickle files: labels 101/105 x folds 1..5.",
        "These are fold-specific models that reproduce OOF evaluation; for new data, use them as a 5fold ensemble or train a final full-data model separately.",
        "No leaf * 0.08. KNN distance uses raw subset only.",
        "",
        "Binary fold metrics:",
        pd.DataFrame(fold_metric_rows).to_string(index=False),
        "",
        "3-class OOF metrics:",
        json.dumps(multiclass, ensure_ascii=False, indent=2),
        "",
        "Saved:",
        str(OUT_MANIFEST),
        str(OUT_FOLDS),
        str(OUT_PREDS),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
