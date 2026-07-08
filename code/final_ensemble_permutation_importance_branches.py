#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import importlib.util
import pickle
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
OUT_DIR = MODEL_DIR / "final_interpretation"
OUT_IMPORTANCE = OUT_DIR / "final_ensemble_permutation_importance_branches.csv"
OUT_TOP = OUT_DIR / "final_ensemble_permutation_importance_top_features.csv"
OUT_REPORT = OUT_DIR / "final_ensemble_permutation_importance_report.txt"

DATA_PATH = Path(os.environ.get("ASD_DATA_PATH", SOURCE_DIR / os.environ.get("ASD_DATA_FILE", "filled3_total_table.xlsx"))).expanduser()
BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"
CASCADE_SCRIPT = CODE_DIR / "tune_xgb_meta_knn_xgbunion_raw_101_105.py"
MAPPING_PATH = DATA_DIR / "column_dict.txt"
LABELS = [101, 105]
N_REPEATS = 5
RANDOM_STATE = 20260601

ENGLISH_OVERRIDES = {
    2002: "Lymphocyte percentage",
    2063: "Albumin/globulin ratio",
    3015: "Silver",
    3020: "Sodium",
    3023: "Zinc",
    3043: "Zn/Cu ratio",
    4007: "Banana-specific IgG",
    4008: "Strawberry-specific IgG",
    4020: "Rice-specific IgG",
    4021: "Celery-specific IgG",
    4031: "Yeast-specific IgG",
    4041: "Green-tea-specific IgG",
    4048: "Lemon-specific IgG",
    4051: "Sesame-specific IgG",
    4056: "Peanut-specific IgG",
    4058: "Beef-specific IgG",
    4089: "Pumpkin-specific IgG",
    5002: "Threonine minor",
    5008: "Glycolic acid",
    5014: "Ethanolamine",
    5017: "Dehydroascorbic acid",
    5019: "Cytosine",
    5023: "Citric acid",
    5026: "Aminomalonate",
    5029: "4-Aminophenol 3TMS",
    5031: "3-Hydroxypalmitic acid",
    5041: "Uracil",
    5042: "Tagatose 1",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_mapping():
    mapping = {}
    if not MAPPING_PATH.exists():
        return mapping
    for line in MAPPING_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        name, idx = line.split(":", 1)
        name = name.lstrip("*").strip()
        try:
            mapping[int(idx.strip())] = name
        except ValueError:
            continue
    return mapping


def english_name(feature_id, mapping):
    if feature_id in ENGLISH_OVERRIDES:
        return ENGLISH_OVERRIDES[feature_id]
    raw = mapping.get(feature_id, f"Feature {feature_id}")
    raw = str(raw).strip()
    if not raw or re.search(r"[\u4e00-\u9fff]", raw):
        return f"Feature {feature_id}"
    return raw


def domain_name(feature_id):
    if 2000 <= feature_id < 3000:
        return "Blood indicators"
    if 3000 <= feature_id < 4000:
        return "Hair trace elements"
    if 4000 <= feature_id < 5000:
        return "Food-specific IgG"
    if 5000 <= feature_id < 6000:
        return "Urinary metabolites"
    return "Other"


def apply_scaler(X, scaler):
    X = X.astype(float).copy()
    X = np.where(np.isnan(X), scaler["median"], X)
    return (X - scaler["mean"]) / scaler["std"]


def load_package(label, fold):
    with (MODEL_DIR / f"label_{label}_fold_{fold}.pkl").open("rb") as f:
        return pickle.load(f)


def score_package(pkg, X, cas):
    val_idx = np.asarray(pkg["val_indices"], dtype=int)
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
    return np.where(switch_prob >= float(pkg["meta_threshold"]), p_knn, p_xgb)


def xgb_split_features(pkg, feat_cols):
    out = set()
    tree_df = pkg["xgb_model"].get_booster().trees_to_dataframe()
    for feat in tree_df["Feature"].dropna().unique():
        if not isinstance(feat, str) or feat == "Leaf" or not feat.startswith("f"):
            continue
        try:
            out.add(int(feat_cols[int(feat[1:])]))
        except Exception:
            continue
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    cas = load_module("cas_xgb_meta_knn", CASCADE_SCRIPT)
    mapping = load_mapping()

    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_ids = [int(c) for c in X_df.columns]
    col_to_idx = {fid: i for i, fid in enumerate(feat_ids)}
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()

    rows = []
    report_lines = [
        "=== Final ensemble permutation importance for binary branches ===",
        f"data_path: {DATA_PATH}",
        f"n_repeats_per_feature: {N_REPEATS}",
        "importance = baseline branch AUC - permuted branch AUC",
        "Permutation is applied only to each outer validation fold, then the saved fold-specific XGB->Meta->KNN package is rerun.",
        "",
    ]

    for label in LABELS:
        packages = [load_package(label, fold) for fold in range(1, 6)]
        y_bin = (y_multi == label).astype(int)
        baseline_scores = np.zeros(len(y_bin), dtype=float)
        selected_knn = set()
        split_features = set()
        for pkg in packages:
            val_idx = np.asarray(pkg["val_indices"], dtype=int)
            baseline_scores[val_idx] = score_package(pkg, X, cas)
            selected_knn.update(int(c) for c in pkg["raw_cols"])
            split_features.update(xgb_split_features(pkg, feat_ids))
        baseline_auc = roc_auc_score(y_bin, baseline_scores)

        for feature_id in feat_ids:
            col_idx = col_to_idx[feature_id]
            drops = []
            perm_aucs = []
            for repeat in range(N_REPEATS):
                perturbed_scores = np.zeros(len(y_bin), dtype=float)
                for pkg in packages:
                    val_idx = np.asarray(pkg["val_indices"], dtype=int)
                    X_perm = X.copy()
                    values = X_perm[val_idx, col_idx].copy()
                    rng = np.random.default_rng(RANDOM_STATE + label * 100000 + repeat * 1000 + feature_id + int(pkg["fold"]))
                    rng.shuffle(values)
                    X_perm[val_idx, col_idx] = values
                    perturbed_scores[val_idx] = score_package(pkg, X_perm, cas)
                perm_auc = roc_auc_score(y_bin, perturbed_scores)
                perm_aucs.append(perm_auc)
                drops.append(baseline_auc - perm_auc)

            rows.append({
                "positive_label": label,
                "branch": "Mild ASD vs. non-mild ASD" if label == 101 else "Severe ASD vs. non-severe ASD",
                "feature_id": feature_id,
                "feature_name_en": english_name(feature_id, mapping),
                "domain": domain_name(feature_id),
                "baseline_auc": baseline_auc,
                "mean_permuted_auc": float(np.mean(perm_aucs)),
                "importance_auc_drop_mean": float(np.mean(drops)),
                "importance_auc_drop_std": float(np.std(drops, ddof=1)),
                "importance_auc_drop_min": float(np.min(drops)),
                "importance_auc_drop_max": float(np.max(drops)),
                "in_selected_knn_subset": feature_id in selected_knn,
                "in_any_saved_xgb_split": feature_id in split_features,
                "selected_knn_subset": "|".join(str(x) for x in sorted(selected_knn)),
            })

        part = pd.DataFrame([r for r in rows if r["positive_label"] == label])
        part = part.sort_values("importance_auc_drop_mean", ascending=False)
        report_lines.append(f"Label {label} baseline_auc = {baseline_auc:.6f}")
        report_lines.append(part.head(15)[[
            "feature_id", "feature_name_en", "domain", "importance_auc_drop_mean",
            "in_selected_knn_subset", "in_any_saved_xgb_split"
        ]].to_string(index=False))
        report_lines.append("")

    imp = pd.DataFrame(rows)
    imp = imp.sort_values(["positive_label", "importance_auc_drop_mean"], ascending=[True, False])
    imp["rank"] = imp.groupby("positive_label")["importance_auc_drop_mean"].rank(method="first", ascending=False).astype(int)
    imp = imp.sort_values(["positive_label", "rank"])
    imp.to_csv(OUT_IMPORTANCE, index=False, encoding="utf-8-sig")

    top = imp.groupby("positive_label", group_keys=False).head(20)
    top.to_csv(OUT_TOP, index=False, encoding="utf-8-sig")
    report_lines.extend([
        "Saved:",
        str(OUT_IMPORTANCE),
        str(OUT_TOP),
        str(OUT_REPORT),
    ])
    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines), flush=True)


if __name__ == "__main__":
    main()
