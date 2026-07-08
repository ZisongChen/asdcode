#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import importlib.util
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


warnings.filterwarnings("ignore", category=UserWarning)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"
CASCADE_SCRIPT = CODE_DIR / "tune_xgb_meta_knn_xgbunion_raw_101_105.py"
SUMMARY_IN = DATA_DIR / "xgb_meta_knn_xgbunion_raw_101_105_summary.csv"

OUT_SUMMARY = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_summary.csv"
OUT_FOLDS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_folds.csv"
OUT_PREDS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_predictions.csv"
OUT_CONFIGS = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_selected_configs.csv"
OUT_REPORT = DATA_DIR / "xgb_meta_knn_xgbunion_raw_3class_auc_report.txt"

LABELS = [101, 105]
CLASS_ORDER = [0, 101, 105]
N_SPLITS = 5
RANDOM_STATE = 1234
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


def parse_model(model_name):
    m = re.fullmatch(r"hard_(.+)_(logreg_c0p2|logreg_c1|xgb_d1_n10)_thr([0-9]p[0-9]+)", model_name)
    if not m:
        raise ValueError(f"Unsupported model name: {model_name}")
    return m.group(1), m.group(2), float(m.group(3).replace("p", "."))


def select_configs():
    summary = pd.read_csv(SUMMARY_IN)
    rows = []
    for label in LABELS:
        part = summary[
            (summary["positive_label"].astype(int) == label)
            & (summary["n_folds"].astype(int) == N_SPLITS)
            & summary["model"].astype(str).str.startswith("hard_")
        ].copy()
        if part.empty:
            raise ValueError(f"No valid 5fold hard-switch row for {label}")
        row = part.sort_values(["auc", "stability_score", "auc_min"], ascending=False).iloc[0].to_dict()
        target_name, meta_name, meta_thr = parse_model(row["model"])
        row.update({"target_name": target_name, "meta_name": meta_name, "meta_thr": meta_thr})
        rows.append(row)
    return pd.DataFrame(rows)


def binary_oof(label, config, X, y_multi, feat_cols, outer_folds, base, cas):
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    raw_idx = np.array([col_to_idx[int(c)] for c in str(config["raw_subset"]).split("|")], dtype=int)
    k = int(config["k"])
    weights = str(config["weights"])
    leaf_option = str(config["leaf_meta_option"])
    target_name = str(config["target_name"])
    meta_name = str(config["meta_name"])
    meta_thr = float(config["meta_thr"])
    y_bin = (y_multi == label).astype(int)

    scores = np.zeros(len(y_multi), dtype=float)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(outer_folds, start=1):
        y_train = y_bin[train_idx]
        y_val = y_bin[val_idx]
        xgb = base.fit_xgb(label, X[train_idx], y_train)
        p_xgb_val = xgb.predict_proba(X[val_idx])[:, 1]
        leaf_train = cas.leaf_onehot(xgb, X[train_idx])
        leaf_val = cas.leaf_onehot(xgb, X[val_idx])
        raw_train, raw_val = cas.scale_subset(X[train_idx][:, raw_idx], X[val_idx][:, raw_idx])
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
            inner_raw_train, inner_raw_val = cas.scale_subset(X[tr_idx][:, raw_idx], X[va_idx][:, raw_idx])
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
            raise RuntimeError(f"Selected valid5 config became single-class in label={label} fold={fold}")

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
        scores[val_idx] = final
        rows.append({
            "positive_label": label,
            "fold": fold,
            "binary_auc": roc_auc_score(y_val, final),
            "xgb_auc": roc_auc_score(y_val, p_xgb_val),
            "knn_auc": roc_auc_score(y_val, p_knn_val),
            "selected_model": config["model"],
            "selected_variant": config["variant"],
        })
    return scores, rows


def normalize_rows(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)


def prob_sets(score101, score105):
    p_sum = normalize_rows(np.column_stack([
        np.clip(1.0 - score101 - score105, 0.0, 1.0),
        score101,
        score105,
    ]))
    p_max = normalize_rows(np.column_stack([
        np.clip(1.0 - np.maximum(score101, score105), 0.0, 1.0),
        score101,
        score105,
    ]))
    p_ind = normalize_rows(np.column_stack([
        (1.0 - score101) * (1.0 - score105),
        score101 * (1.0 - score105),
        score105 * (1.0 - score101),
    ]))
    eps = 1e-6
    l101 = np.log(np.clip(score101, eps, 1 - eps) / np.clip(1 - score101, eps, 1 - eps))
    l105 = np.log(np.clip(score105, eps, 1 - eps) / np.clip(1 - score105, eps, 1 - eps))
    logits = np.column_stack([np.zeros_like(l101), l101, l105])
    logits -= logits.max(axis=1, keepdims=True)
    p_soft = np.exp(logits)
    p_soft /= p_soft.sum(axis=1, keepdims=True)
    return {
        "one_minus_sum_norm": p_sum,
        "one_minus_max_norm": p_max,
        "independent_norm": p_ind,
        "logit_softmax": p_soft,
    }


def mild_first_pred(score101, score105, thr101=MILD_FIRST_THRESHOLD_101, thr105=MILD_FIRST_THRESHOLD_105):
    pred = np.zeros(len(score101), dtype=int)
    pred[score101 >= thr101] = 101
    pred[(pred == 0) & (score105 >= thr105)] = 105
    return pred


def multiclass_metrics(y3, proba, pred=None):
    if pred is None:
        pred = np.array(CLASS_ORDER)[np.argmax(proba, axis=1)]
    return {
        "macro_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="macro"),
        "weighted_ovr_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="weighted"),
        "macro_ovo_auc": roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovo", average="macro"),
        "accuracy": accuracy_score(y3, pred),
    }


def main():
    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    cas = load_module("cas_xgb_meta_knn", CASCADE_SCRIPT)
    configs = select_configs()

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
    outer_folds = list(
        StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y3)
    )

    scores = {}
    binary_rows = []
    for _, cfg in configs.iterrows():
        label = int(cfg["positive_label"])
        print(f"Recompute {label}: {cfg['model']}", flush=True)
        score, rows = binary_oof(label, cfg, X, y_multi, feat_cols, outer_folds, base, cas)
        scores[label] = score
        binary_rows.extend(rows)

    summary_rows = []
    fold_rows = []
    pred_df = pd.DataFrame({
        "row_index0": np.arange(len(y3)),
        "excel_row": np.arange(len(y3)) + 2,
        "true_label": y_multi,
        "true_3class": y3,
        "score_101": scores[101],
        "score_105": scores[105],
    })
    for method, proba in prob_sets(scores[101], scores[105]).items():
        if method == "logit_softmax":
            pred_all = mild_first_pred(scores[101], scores[105])
            decision_rule = "mild_first_score_threshold_0p5"
        else:
            pred_all = np.array(CLASS_ORDER)[np.argmax(proba, axis=1)]
            decision_rule = "argmax"
        summary_rows.append({
            "combine_method": method,
            "decision_rule": decision_rule,
            "scope": "all_oof",
            **multiclass_metrics(y3, proba, pred_all),
        })
        pred_df[f"{method}_p0"] = proba[:, 0]
        pred_df[f"{method}_p101"] = proba[:, 1]
        pred_df[f"{method}_p105"] = proba[:, 2]
        pred_df[f"{method}_pred"] = pred_all
        for fold, (_, val_idx) in enumerate(outer_folds, start=1):
            fold_rows.append({
                "combine_method": method,
                "decision_rule": decision_rule,
                "fold": fold,
                **multiclass_metrics(y3[val_idx], proba[val_idx], pred_all[val_idx]),
            })

    summary = pd.DataFrame(summary_rows).sort_values("macro_ovr_auc", ascending=False)
    folds = pd.DataFrame(fold_rows).sort_values(["combine_method", "fold"])
    binary_df = pd.DataFrame(binary_rows)

    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    folds.to_csv(OUT_FOLDS, index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_PREDS, index=False, encoding="utf-8-sig")
    configs.to_csv(OUT_CONFIGS, index=False, encoding="utf-8-sig")

    lines = [
        "=== 3-class AUC from XGB -> meta -> KNN binary cascades ===",
        f"data_path: {data_path}",
        f"target_col: {target_col}",
        "Only valid n_folds=5 binary configs are selected.",
        "KNN distance: raw only. No leaf in KNN distance. No manual leaf weight such as *0.08.",
        "",
        "Selected binary configs:",
        configs.to_string(index=False),
        "",
        "Binary folds:",
        binary_df.to_string(index=False),
        "",
        "3-class summary:",
        summary.to_string(index=False),
        "",
        "3-class folds:",
        folds.to_string(index=False),
        "",
        "Saved:",
        str(OUT_SUMMARY),
        str(OUT_FOLDS),
        str(OUT_PREDS),
        str(OUT_CONFIGS),
        str(OUT_REPORT),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
