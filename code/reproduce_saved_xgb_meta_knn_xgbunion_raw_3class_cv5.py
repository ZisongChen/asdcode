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


warnings.filterwarnings("ignore", category=UserWarning)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
CASCADE_SCRIPT = CODE_DIR / "tune_xgb_meta_knn_xgbunion_raw_101_105.py"
BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"

MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
MANIFEST_PATH = MODEL_DIR / "manifest.json"

OUT_BINARY_FOLDS = MODEL_DIR / "reproduced_binary_folds.csv"
OUT_PREDICTIONS = MODEL_DIR / "reproduced_3class_predictions.csv"
OUT_SUMMARY = MODEL_DIR / "reproduced_3class_summary.csv"
OUT_REPORT = MODEL_DIR / "reproduced_report.txt"

CLASS_ORDER = [0, 101, 105]
LABELS = [101, 105]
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


def apply_scaler(X, scaler):
    X = X.astype(float).copy()
    X = np.where(np.isnan(X), scaler["median"], X)
    return (X - scaler["mean"]) / scaler["std"]


def load_package(label, fold):
    path = MODEL_DIR / f"label_{label}_fold_{fold}.pkl"
    with path.open("rb") as f:
        return pickle.load(f)


def reproduce_binary_fold(pkg, X, y_multi, cas):
    label = int(pkg["label"])
    val_idx = np.asarray(pkg["val_indices"], dtype=int)
    y_val = (y_multi[val_idx] == label).astype(int)

    xgb = pkg["xgb_model"]
    p_xgb = xgb.predict_proba(X[val_idx])[:, 1]

    raw_val = apply_scaler(X[val_idx][:, pkg["raw_idx"]], pkg["knn_scaler"])
    p_knn, diag = cas.knn_predict_with_diag(
        pkg["knn_train_raw_scaled"],
        pkg["knn_train_y"],
        raw_val,
        int(pkg["knn_k"]),
        str(pkg["knn_weights"]),
    )

    leaf_val = cas.leaf_onehot(xgb, X[val_idx])
    X_meta = cas.make_meta_matrix(
        p_xgb,
        p_knn,
        diag,
        pkg["leaf_train"],
        leaf_val,
        pkg["xgb_wrong"],
        pkg["switch_good"],
        pkg["leaf_meta_option"],
    )
    switch_prob = cas.positive_probability(pkg["meta_model"], X_meta)
    final = np.where(switch_prob >= float(pkg["meta_threshold"]), p_knn, p_xgb)

    thr = cas.best_f1_threshold(y_val, final)
    pred = (final >= thr).astype(int)
    metrics = {
        "positive_label": label,
        "fold": int(pkg["fold"]),
        "auc": roc_auc_score(y_val, final),
        "xgb_auc": roc_auc_score(y_val, p_xgb),
        "knn_auc": roc_auc_score(y_val, p_knn),
        "acc": accuracy_score(y_val, pred),
        "f1": f1_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "threshold": thr,
        "raw_cols": "|".join(str(x) for x in pkg["raw_cols"]),
        "knn_k": int(pkg["knn_k"]),
        "knn_weights": str(pkg["knn_weights"]),
        "leaf_meta_option": str(pkg["leaf_meta_option"]),
        "target_name": str(pkg["target_name"]),
        "meta_name": str(pkg["meta_name"]),
        "meta_threshold": float(pkg["meta_threshold"]),
    }
    return val_idx, final, p_xgb, p_knn, switch_prob, metrics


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
    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    cas = load_module("cas_xgb_meta_knn", CASCADE_SCRIPT)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X = df[feat_cols].dropna(axis=1, how="all").astype(float).to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    y3 = base.to_3class_label(y_multi)

    score_by_label = {101: np.zeros(len(y3), dtype=float), 105: np.zeros(len(y3), dtype=float)}
    detail_by_label = {}
    fold_rows = []

    for label in LABELS:
        detail_by_label[label] = {
            "xgb": np.zeros(len(y3), dtype=float),
            "knn": np.zeros(len(y3), dtype=float),
            "switch_prob": np.zeros(len(y3), dtype=float),
        }
        for fold in range(1, 6):
            pkg = load_package(label, fold)
            val_idx, final, p_xgb, p_knn, switch_prob, metrics = reproduce_binary_fold(pkg, X, y_multi, cas)
            score_by_label[label][val_idx] = final
            detail_by_label[label]["xgb"][val_idx] = p_xgb
            detail_by_label[label]["knn"][val_idx] = p_knn
            detail_by_label[label]["switch_prob"][val_idx] = switch_prob
            fold_rows.append(metrics)

    proba = logit_softmax(score_by_label[101], score_by_label[105])
    pred = mild_first_pred(score_by_label[101], score_by_label[105])
    summary = pd.DataFrame([{
        "combine_method": "logit_softmax",
        "decision_rule": DECISION_RULE,
        "mild_first_threshold_101": MILD_FIRST_THRESHOLD_101,
        "mild_first_threshold_105": MILD_FIRST_THRESHOLD_105,
        "macro_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="macro"),
        "weighted_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="weighted"),
        "macro_ovo_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovo", average="macro"),
        "accuracy": accuracy_score(y3, pred),
    }])

    pred_df = pd.DataFrame({
        "row_index0": np.arange(len(y3)),
        "excel_row": np.arange(len(y3)) + 2,
        "true_label": y_multi,
        "true_3class": y3,
        "score_101": score_by_label[101],
        "score_105": score_by_label[105],
        "xgb_101": detail_by_label[101]["xgb"],
        "knn_101": detail_by_label[101]["knn"],
        "meta_switch_101": detail_by_label[101]["switch_prob"],
        "xgb_105": detail_by_label[105]["xgb"],
        "knn_105": detail_by_label[105]["knn"],
        "meta_switch_105": detail_by_label[105]["switch_prob"],
        "p0": proba[:, 0],
        "p101": proba[:, 1],
        "p105": proba[:, 2],
        "pred": pred,
        "decision_rule": DECISION_RULE,
    })

    fold_df = pd.DataFrame(fold_rows).sort_values(["positive_label", "fold"])
    fold_df.to_csv(OUT_BINARY_FOLDS, index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    lines = [
        "=== Reproduce saved XGB -> meta -> KNN CV5 models ===",
        f"model_dir: {MODEL_DIR}",
        f"manifest: {MANIFEST_PATH}",
        f"data_path: {data_path}",
        f"target_col: {target_col}",
        f"structure: {manifest.get('structure')}",
        "",
        "Binary fold metrics:",
        fold_df.to_string(index=False),
        "",
        "3-class summary:",
        summary.to_string(index=False),
        "",
        "Saved:",
        str(OUT_BINARY_FOLDS),
        str(OUT_PREDICTIONS),
        str(OUT_SUMMARY),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
