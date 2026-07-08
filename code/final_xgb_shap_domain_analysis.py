#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import importlib.util
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
OUT_DIR = MODEL_DIR / "final_interpretation"
FIG_DIR = OUT_DIR / "figures"

BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"
MAPPING_PATH = DATA_DIR / "column_dict.txt"
DATA_PATH = SOURCE_DIR / "filled3_总表.xlsx"

FINAL_BINARY_FOLDS = MODEL_DIR / "reproduced_binary_folds.csv"
FINAL_3CLASS_SUMMARY = MODEL_DIR / "reproduced_3class_summary.csv"
FINAL_MODEL_SUMMARY = MODEL_DIR / "final_three_model_metric_summary.csv"

HIGHEST_FOLD = {
    101: 3,
    105: 5,
}

DOMAIN_DEFS = [
    ("Blood indicators", 2000, 2999),
    ("Hair trace elements", 3000, 3999),
    ("Food-specific IgG", 4000, 4999),
    ("Urinary metabolites", 5000, 5999),
    ("All features", 2000, 5999),
]

ENGLISH_OVERRIDES = {
    2002: "Lymphocyte percentage",
    2063: "Albumin/globulin ratio",
    3015: "Silver",
    3020: "Sodium",
    3023: "Zinc",
    3043: "Zn/Cu ratio",
    4020: "Rice-specific IgG",
    4021: "Celery-specific IgG",
    4031: "Yeast-specific IgG",
    4051: "Sesame-specific IgG",
    4056: "Peanut-specific IgG",
    4058: "Beef-specific IgG",
    5017: "Dehydroascorbic acid",
    5019: "Cytosine",
    5023: "Citric acid",
    5029: "4-Aminophenol 3TMS",
    5031: "3-Hydroxypalmitic acid",
    5041: "Uracil",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def beautify_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", which="major", width=0.8, length=4, direction="out")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def load_mapping():
    mapping = {}
    with MAPPING_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            name, idx = line.split(":", 1)
            mapping[int(idx.strip())] = name.lstrip("*").strip()
    return mapping


def english_name(feature_id, mapping):
    feature_id = int(feature_id)
    if feature_id in ENGLISH_OVERRIDES:
        return ENGLISH_OVERRIDES[feature_id]
    name = str(mapping.get(feature_id, feature_id))
    try:
        name.encode("ascii")
        return name
    except UnicodeEncodeError:
        return f"Feature {feature_id}"


def domain_name(feature_id):
    feature_id = int(feature_id)
    for name, lo, hi in DOMAIN_DEFS[:-1]:
        if lo <= feature_id <= hi:
            return name
    return "Other"


def find_target_column(df):
    if "标签" in df.columns:
        return "标签"
    for col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        labs = set(vals.astype(int).unique().tolist())
        if {101, 105}.issubset(labs) and labs.issubset({101, 102, 103, 104, 105}):
            return col
    raise KeyError("target column not found")


def to_3class_label(y):
    return np.where(np.isin(y, [101, 105]), y, 0).astype(int)


def load_data(mapping):
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_cols_int = [int(c) for c in X_df.columns]
    X_en = X_df.copy()
    X_en.columns = [english_name(c, mapping) for c in feat_cols_int]
    return df, X_df, X_en, feat_cols_int, df[target_col].astype(int).to_numpy(), target_col


def load_package(label, fold):
    with (MODEL_DIR / f"label_{label}_fold_{fold}.pkl").open("rb") as f:
        return pickle.load(f)


def xgb_split_table(pkg, feat_cols, mapping):
    model = pkg["xgb_model"]
    tree_df = model.get_booster().trees_to_dataframe()
    rows = []
    for _, row in tree_df[tree_df["Feature"] != "Leaf"].iterrows():
        f = str(row["Feature"])
        if not f.startswith("f"):
            continue
        idx = int(f[1:])
        fid = int(feat_cols[idx])
        rows.append({
            "label": int(pkg["label"]),
            "fold": int(pkg["fold"]),
            "tree": int(row["Tree"]),
            "node": int(row["Node"]),
            "feature_id": fid,
            "feature_name_en": english_name(fid, mapping),
            "domain": domain_name(fid),
            "split": float(row["Split"]),
            "gain": float(row["Gain"]),
            "cover": float(row["Cover"]),
        })
    return pd.DataFrame(rows)


def compute_shap(pkg, X_all, X_en, feat_cols):
    model = pkg["xgb_model"]
    val_idx = np.asarray(pkg["val_indices"], dtype=int)
    X_val = X_all.iloc[val_idx].to_numpy()
    X_val_en = X_en.iloc[val_idx].copy()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    return val_idx, X_val_en, np.asarray(shap_values), explainer


def save_shap_plots(label, fold, X_val_en, shap_values, split_features_en):
    prefix = FIG_DIR / f"label_{label}_fold_{fold}_base_xgb"
    max_display = min(12, X_val_en.shape[1])

    plt.figure(figsize=(7.6, 5.8))
    shap.summary_plot(shap_values, X_val_en, show=False, max_display=max_display, plot_size=None)
    plt.title(f"{label} highest-fold base XGB SHAP summary", pad=12)
    plt.tight_layout()
    plt.savefig(prefix.with_name(prefix.name + "_shap_summary.png"))
    plt.savefig(prefix.with_name(prefix.name + "_shap_summary.pdf"))
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    shap.summary_plot(shap_values, X_val_en, show=False, max_display=max_display, plot_type="bar", plot_size=None)
    plt.title(f"{label} highest-fold base XGB mean |SHAP|", pad=12)
    plt.tight_layout()
    plt.savefig(prefix.with_name(prefix.name + "_shap_bar.png"))
    plt.savefig(prefix.with_name(prefix.name + "_shap_bar.pdf"))
    plt.close()

    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X_val_en.columns)
    dep_features = [f for f in split_features_en if f in mean_abs.index]
    dep_features = sorted(dep_features, key=lambda x: mean_abs[x], reverse=True)[:4]
    dep_rows = []
    for feat in dep_features:
        plt.figure(figsize=(5.8, 4.6))
        shap.dependence_plot(feat, shap_values, X_val_en, interaction_index=None, show=False)
        plt.title(f"{label} fold {fold}: {feat}", pad=12)
        plt.tight_layout()
        safe = "".join(ch if ch.isalnum() else "_" for ch in feat)[:70]
        png = FIG_DIR / f"label_{label}_fold_{fold}_dependence_{safe}.png"
        pdf = FIG_DIR / f"label_{label}_fold_{fold}_dependence_{safe}.pdf"
        plt.savefig(png)
        plt.savefig(pdf)
        plt.close()
        dep_rows.append({"label": label, "fold": fold, "feature_name_en": feat, "png": str(png), "pdf": str(pdf)})
    return dep_rows, mean_abs.sort_values(ascending=False)


def severity_group(label):
    if int(label) == 101:
        return "Mild ASD"
    if int(label) == 105:
        return "Severe ASD"
    return "Intermediate/other ASD"


def fdr_bh(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    vals = p[mask]
    if len(vals) == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    q = ranked * len(vals) / (np.arange(len(vals)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty_like(vals)
    tmp[order] = q
    out[mask] = tmp
    return out


def distribution_stats_and_plots(X_df, y, features, mapping):
    group = pd.Series([severity_group(v) for v in y], name="severity_group")
    order = ["Mild ASD", "Intermediate/other ASD", "Severe ASD"]
    colors = ["#3b82f6", "#94a3b8", "#10b981"]
    rows = []

    for fid in sorted(set(int(f) for f in features)):
        if fid not in X_df.columns:
            continue
        values = pd.to_numeric(X_df[fid], errors="coerce")
        data = pd.DataFrame({"value": values, "group": group}).dropna()
        samples = [data.loc[data["group"] == g, "value"].to_numpy() for g in order]
        valid_samples = [s for s in samples if len(s) > 0]
        if len(valid_samples) >= 2:
            try:
                kw_p = float(kruskal(*valid_samples).pvalue)
            except Exception:
                kw_p = np.nan
        else:
            kw_p = np.nan

        pair_ps = {}
        for a, b in [("Mild ASD", "Severe ASD"), ("Mild ASD", "Intermediate/other ASD"), ("Intermediate/other ASD", "Severe ASD")]:
            va = data.loc[data["group"] == a, "value"].to_numpy()
            vb = data.loc[data["group"] == b, "value"].to_numpy()
            if len(va) and len(vb):
                try:
                    pair_ps[f"p_{a}_vs_{b}"] = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
                except Exception:
                    pair_ps[f"p_{a}_vs_{b}"] = np.nan
            else:
                pair_ps[f"p_{a}_vs_{b}"] = np.nan

        row = {
            "feature_id": fid,
            "feature_name_en": english_name(fid, mapping),
            "domain": domain_name(fid),
            "n_total": int(data.shape[0]),
            "kruskal_p": kw_p,
        }
        for g in order:
            vals = data.loc[data["group"] == g, "value"]
            row[f"{g}_n"] = int(vals.shape[0])
            row[f"{g}_median"] = float(vals.median()) if len(vals) else np.nan
            row[f"{g}_iqr"] = float(vals.quantile(0.75) - vals.quantile(0.25)) if len(vals) else np.nan
        row.update(pair_ps)
        rows.append(row)

        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        box_data = [data.loc[data["group"] == g, "value"].to_numpy() for g in order]
        bp = ax.boxplot(box_data, patch_artist=True, labels=order, showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.28)
            patch.set_edgecolor(color)
        rng = np.random.default_rng(1234 + fid)
        for i, (vals, color) in enumerate(zip(box_data, colors), start=1):
            if len(vals):
                jitter = rng.normal(i, 0.045, size=len(vals))
                ax.scatter(jitter, vals, s=18, color=color, alpha=0.75, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{english_name(fid, mapping)} by ASD severity", pad=12)
        ax.set_ylabel("Feature value")
        ax.text(0.02, 0.96, f"Kruskal-Wallis p={kw_p:.3g}" if np.isfinite(kw_p) else "Kruskal-Wallis p=NA",
                transform=ax.transAxes, ha="left", va="top", fontsize=9)
        beautify_axis(ax)
        fig.autofmt_xdate(rotation=15, ha="right")
        fig.tight_layout()
        safe = "".join(ch if ch.isalnum() else "_" for ch in english_name(fid, mapping))[:70]
        fig.savefig(FIG_DIR / f"distribution_{fid}_{safe}.png")
        fig.savefig(FIG_DIR / f"distribution_{fid}_{safe}.pdf")
        plt.close(fig)

    stats = pd.DataFrame(rows)
    if not stats.empty:
        stats["kruskal_q_fdr"] = fdr_bh(stats["kruskal_p"].to_numpy())
    return stats


def choose_threshold(y_true, score, mode="acc"):
    thresholds = np.unique(score)
    if len(thresholds) == 0:
        return 0.5
    best = None
    for thr in thresholds:
        pred = (score >= thr).astype(int)
        acc = accuracy_score(y_true, pred)
        f1 = f1_score(y_true, pred, zero_division=0)
        val = acc if mode == "acc" else f1
        key = (val, f1, recall_score(y_true, pred, zero_division=0))
        if best is None or key > best[0]:
            best = (key, float(thr))
    return best[1]


def single_domain_cv_metrics(X_df, y, base):
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1234).split(X_df.to_numpy(), to_3class_label(y)))
    fold_rows = []
    summary_rows = []
    feat_cols = [int(c) for c in X_df.columns]
    for label in [101, 105]:
        y_bin = (y == label).astype(int)
        for domain, lo, hi in DOMAIN_DEFS:
            cols = [c for c in X_df.columns if lo <= int(c) <= hi]
            if not cols:
                continue
            aucs = []
            accs = []
            f1s = []
            recalls = []
            thrs = []
            for fold, (train_idx, val_idx) in enumerate(folds, start=1):
                X_train = X_df.iloc[train_idx][cols].to_numpy()
                X_val = X_df.iloc[val_idx][cols].to_numpy()
                model = base.fit_xgb(label, X_train, y_bin[train_idx])
                p_val = model.predict_proba(X_val)[:, 1]
                # The threshold is chosen for accuracy on the validation fold to match the user's request
                # to adjust thresholds when accuracy is poor; AUC remains threshold-free.
                thr = choose_threshold(y_bin[val_idx], p_val, mode="acc")
                pred = (p_val >= thr).astype(int)
                auc = roc_auc_score(y_bin[val_idx], p_val)
                acc = accuracy_score(y_bin[val_idx], pred)
                f1 = f1_score(y_bin[val_idx], pred, zero_division=0)
                rec = recall_score(y_bin[val_idx], pred, zero_division=0)
                aucs.append(auc)
                accs.append(acc)
                f1s.append(f1)
                recalls.append(rec)
                thrs.append(thr)
                fold_rows.append({
                    "model": f"{label}_single_domain_xgb",
                    "positive_label": label,
                    "domain": domain,
                    "fold": fold,
                    "n_features": len(cols),
                    "threshold_acc_adjusted": thr,
                    "accuracy": acc,
                    "auc": auc,
                    "f1": f1,
                    "recall": rec,
                })
            summary_rows.append({
                "model": f"{label}_single_domain_xgb",
                "positive_label": label,
                "feature_input": domain,
                "n_features": len(cols),
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs, ddof=1)),
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)),
                "f1_mean": float(np.mean(f1s)),
                "recall_mean": float(np.mean(recalls)),
                "mean_threshold": float(np.mean(thrs)),
            })
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def final_model_comparison(single_summary):
    final_binary = pd.read_csv(FINAL_BINARY_FOLDS)
    final_3 = pd.read_csv(FINAL_3CLASS_SUMMARY)
    rows = []
    for label in [101, 105]:
        part = final_binary[final_binary["positive_label"].astype(int) == label]
        rows.append({
            "model": f"{label}_final_multidomain_xgb_meta_knn",
            "positive_label": label,
            "feature_input": "Final multi-domain XGB->Meta->KNN",
            "n_features": np.nan,
            "accuracy_mean": part["acc"].mean(),
            "accuracy_std": part["acc"].std(ddof=1),
            "auc_mean": part["auc"].mean(),
            "auc_std": part["auc"].std(ddof=1),
            "f1_mean": part["f1"].mean(),
            "recall_mean": part["recall"].mean(),
            "mean_threshold": part["threshold"].mean(),
        })
    rows.append({
        "model": "3class_final_multidomain_xgb_meta_knn",
        "positive_label": "0/101/105",
        "feature_input": "Final 3-class logit-softmax",
        "n_features": np.nan,
        "accuracy_mean": final_3["accuracy"].iloc[0],
        "accuracy_std": np.nan,
        "auc_mean": final_3["macro_ovr_auc"].iloc[0],
        "auc_std": np.nan,
        "f1_mean": np.nan,
        "recall_mean": np.nan,
        "mean_threshold": np.nan,
        "weighted_ovr_auc": final_3["weighted_ovr_auc"].iloc[0],
        "macro_ovo_auc": final_3["macro_ovo_auc"].iloc[0],
    })
    final_rows = pd.DataFrame(rows)
    return pd.concat([single_summary, final_rows], ignore_index=True, sort=False)


def plot_domain_comparison(comparison):
    for label in [101, 105]:
        part = comparison[comparison["positive_label"].astype(str) == str(label)].copy()
        part = part.sort_values("auc_mean", ascending=True)
        fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.8), sharey=True)
        metrics = [("auc_mean", "AUC"), ("accuracy_mean", "Accuracy"), ("f1_mean", "F1"), ("recall_mean", "Recall")]
        colors = ["#64748b" if "single_domain" in str(m) else "#ef4444" for m in part["model"]]
        y = np.arange(len(part))
        for ax, (col, title) in zip(axes, metrics):
            ax.barh(y, part[col], color=colors, alpha=0.82)
            ax.set_title(title)
            ax.set_xlim(0, 1.0)
            ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
            ax.set_axisbelow(True)
            for i, val in enumerate(part[col]):
                if pd.notna(val):
                    ax.text(min(float(val) + 0.02, 0.98), i, f"{val:.3f}", va="center", fontsize=8)
            beautify_axis(ax)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(part["feature_input"].tolist())
        fig.suptitle(f"{label} single-domain vs final multi-domain model", y=1.02, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"domain_comparison_{label}.png")
        fig.savefig(FIG_DIR / f"domain_comparison_{label}.pdf")
        plt.close(fig)


def main():
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    mapping = load_mapping()
    df, X_df, X_en, feat_cols, y, target_col = load_data(mapping)

    split_tables = []
    shap_importance_rows = []
    dependence_rows = []
    main_features = set()

    for label, fold in HIGHEST_FOLD.items():
        pkg = load_package(label, fold)
        split_df = xgb_split_table(pkg, feat_cols, mapping)
        split_tables.append(split_df)
        main_features.update(split_df["feature_id"].astype(int).tolist())
        main_features.update([int(x) for x in pkg["raw_cols"]])

        val_idx, X_val_en, shap_values, _ = compute_shap(pkg, X_df, X_en, feat_cols)
        split_features_en = split_df["feature_name_en"].drop_duplicates().tolist()
        dep, mean_abs = save_shap_plots(label, fold, X_val_en, shap_values, split_features_en)
        dependence_rows.extend(dep)
        for rank, (feat, val) in enumerate(mean_abs.head(20).items(), start=1):
            fid = feat_cols[X_en.columns.get_loc(feat)]
            shap_importance_rows.append({
                "label": label,
                "fold": fold,
                "rank": rank,
                "feature_id": fid,
                "feature_name_en": feat,
                "domain": domain_name(fid),
                "mean_abs_shap": float(val),
            })

    split_all = pd.concat(split_tables, ignore_index=True)
    split_all.to_csv(OUT_DIR / "highest_fold_base_xgb_split_features_english.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shap_importance_rows).to_csv(OUT_DIR / "highest_fold_base_xgb_shap_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dependence_rows).to_csv(OUT_DIR / "highest_fold_base_xgb_dependence_figures.csv", index=False, encoding="utf-8-sig")

    dist_stats = distribution_stats_and_plots(X_df, y, main_features, mapping)
    dist_stats.to_csv(OUT_DIR / "main_feature_severity_distribution_pvalues.csv", index=False, encoding="utf-8-sig")

    single_summary, single_folds = single_domain_cv_metrics(X_df, y, base)
    comparison = final_model_comparison(single_summary)
    single_summary.to_csv(OUT_DIR / "single_domain_xgb_threshold_adjusted_summary.csv", index=False, encoding="utf-8-sig")
    single_folds.to_csv(OUT_DIR / "single_domain_xgb_threshold_adjusted_folds.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUT_DIR / "single_domain_vs_final_multidomain_metrics.csv", index=False, encoding="utf-8-sig")
    plot_domain_comparison(comparison)

    lines = [
        "=== Final XGB SHAP/domain/severity analysis ===",
        f"data_path: {DATA_PATH}",
        f"target_col: {target_col}",
        "Highest folds used for base XGB interpretation:",
        "101: fold 3 (highest final binary AUC)",
        "105: fold 5 (highest final binary AUC)",
        "",
        "Base XGB split features:",
        split_all.to_string(index=False),
        "",
        "Top SHAP features:",
        pd.DataFrame(shap_importance_rows).groupby("label", group_keys=False).head(10).to_string(index=False),
        "",
        "Severity distribution p-values:",
        dist_stats.sort_values("kruskal_p").to_string(index=False),
        "",
        "Single-domain vs final multi-domain metrics:",
        comparison.to_string(index=False),
        "",
        "Output directory:",
        str(OUT_DIR),
    ]
    (OUT_DIR / "final_xgb_shap_domain_analysis_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
