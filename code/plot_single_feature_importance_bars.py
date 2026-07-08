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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
OUT_DIR = MODEL_DIR / "final_interpretation" / "figures" / "single_feature_importance"
TABLE_DIR = MODEL_DIR / "final_interpretation"

BRANCH_IMPORTANCE_CSV = TABLE_DIR / "final_ensemble_permutation_importance_branches.csv"
OUT_OVERALL_CSV = TABLE_DIR / "final_3class_single_feature_permutation_importance.csv"
OUT_SUMMARY_CSV = TABLE_DIR / "single_feature_importance_plot_summary.csv"
OUT_REPORT = TABLE_DIR / "single_feature_importance_plot_report.txt"

BASE_SCRIPT = CODE_DIR / "tune_raw_knn_leaf_meta_only_101_105.py"
CASCADE_SCRIPT = CODE_DIR / "tune_xgb_meta_knn_xgbunion_raw_101_105.py"
BRANCH_PI_SCRIPT = CODE_DIR / "final_ensemble_permutation_importance_branches.py"
MAPPING_PATH = DATA_DIR / "column_dict.txt"
DATA_PATH = Path(os.environ.get("ASD_DATA_PATH", SOURCE_DIR / os.environ.get("ASD_DATA_FILE", "filled3_total_table.xlsx"))).expanduser()

CLASS_ORDER = [0, 101, 105]
LABELS = [101, 105]
N_REPEATS_OVERALL = 10
TOP_N = None
MIN_ABS_IMPORTANCE_TO_PLOT = 1e-6


def format_importance_value(value):
    if abs(value) < 0.001:
        return f"{value:.4f}"
    return f"{value:.3f}"
RANDOM_STATE = 20260602

DOMAIN_COLORS = {
    "Blood indicators": "#D55E00",
    "Hair trace elements": "#0072B2",
    "Food-specific IgG": "#009E73",
    "Urinary metabolites": "#7B5BB7",
    "Other": "#6B7280",
}

OUT_COMBINED_PNG = OUT_DIR / "single_feature_importance_three_panel_horizontal.png"
OUT_COMBINED_PDF = OUT_DIR / "single_feature_importance_three_panel_horizontal.pdf"
OUT_STRIP_PNG = OUT_DIR / "single_feature_importance_three_model_horizontal_strip.png"
OUT_STRIP_PDF = OUT_DIR / "single_feature_importance_three_model_horizontal_strip.pdf"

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


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def load_mapping():
    mapping = {}
    if not MAPPING_PATH.exists():
        return mapping
    for line in MAPPING_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        name, idx = line.split(":", 1)
        try:
            mapping[int(idx.strip())] = name.lstrip("*").strip()
        except ValueError:
            continue
    return mapping


def english_name(feature_id, mapping):
    feature_id = int(feature_id)
    if feature_id in ENGLISH_OVERRIDES:
        return ENGLISH_OVERRIDES[feature_id]
    raw = str(mapping.get(feature_id, f"Feature {feature_id}")).strip()
    if not raw or re.search(r"[\u0400-\u04ff\u4e00-\u9fff]", raw):
        return f"Feature {feature_id}"
    return raw


def domain_name(feature_id):
    feature_id = int(feature_id)
    if 2000 <= feature_id < 3000:
        return "Blood indicators"
    if 3000 <= feature_id < 4000:
        return "Hair trace elements"
    if 4000 <= feature_id < 5000:
        return "Food-specific IgG"
    if 5000 <= feature_id < 6000:
        return "Urinary metabolites"
    return "Other"


def load_package(label, fold):
    with (MODEL_DIR / f"label_{label}_fold_{fold}.pkl").open("rb") as f:
        return pickle.load(f)


def logit_softmax(score101, score105):
    eps = 1e-6
    l101 = np.log(np.clip(score101, eps, 1 - eps) / np.clip(1 - score101, eps, 1 - eps))
    l105 = np.log(np.clip(score105, eps, 1 - eps) / np.clip(1 - score105, eps, 1 - eps))
    logits = np.column_stack([np.zeros_like(l101), l101, l105])
    logits -= logits.max(axis=1, keepdims=True)
    proba = np.exp(logits)
    return proba / proba.sum(axis=1, keepdims=True)


def load_data(base):
    data_path = DATA_PATH
    if not data_path.exists():
        candidates = [p for p in SOURCE_DIR.glob("filled3_*.xlsx") if "leaf" not in p.name.lower()]
        if not candidates:
            raise FileNotFoundError("No filled3_*.xlsx found under ASD_DATA_DIR")
        data_path = candidates[0]
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = base.find_target_column(df)
    feat_cols = [c for c in df.columns if str(c).isdigit() and 2000 <= int(c) < 6000]
    X_df = df[feat_cols].dropna(axis=1, how="all").astype(float)
    feat_ids = [int(c) for c in X_df.columns]
    X = X_df.to_numpy()
    y_multi = df[target_col].astype(int).to_numpy()
    y3 = base.to_3class_label(y_multi)
    return data_path, X, y_multi, y3, feat_ids


def score_label_packages(packages, X, scorer, cas):
    scores = np.zeros(X.shape[0], dtype=float)
    for pkg in packages:
        val_idx = np.asarray(pkg["val_indices"], dtype=int)
        scores[val_idx] = scorer.score_package(pkg, X, cas)
    return scores


def compute_overall_importance():
    base = load_module("base_raw_leaf_meta", BASE_SCRIPT)
    cas = load_module("cas_xgb_meta_knn", CASCADE_SCRIPT)
    scorer = load_module("branch_permutation_importance", BRANCH_PI_SCRIPT)
    mapping = load_mapping()
    data_path, X, y_multi, y3, feat_ids = load_data(base)
    col_to_idx = {fid: i for i, fid in enumerate(feat_ids)}

    packages = {
        label: [load_package(label, fold) for fold in range(1, 6)]
        for label in LABELS
    }

    baseline_scores = {
        label: score_label_packages(packages[label], X, scorer, cas)
        for label in LABELS
    }
    baseline_proba = logit_softmax(baseline_scores[101], baseline_scores[105])
    baseline_auc = roc_auc_score(y3, baseline_proba, labels=CLASS_ORDER, multi_class="ovr", average="macro")

    branch_imp = pd.read_csv(BRANCH_IMPORTANCE_CSV)
    used_mask = (
        branch_imp["in_selected_knn_subset"].astype(bool)
        | branch_imp["in_any_saved_xgb_split"].astype(bool)
    )
    candidate_features = sorted(set(branch_imp.loc[used_mask, "feature_id"].astype(int).tolist()))

    rows = []
    for feature_id in candidate_features:
        col_idx = col_to_idx[int(feature_id)]
        perm_aucs = []
        drops = []
        for repeat in range(N_REPEATS_OVERALL):
            perm_scores = {101: np.zeros(len(y3), dtype=float), 105: np.zeros(len(y3), dtype=float)}
            for fold in range(1, 6):
                # Use the same validation-fold permutation for both branch packages.
                val_idx = np.asarray(packages[101][fold - 1]["val_indices"], dtype=int)
                X_perm = X.copy()
                vals = X_perm[val_idx, col_idx].copy()
                rng = np.random.default_rng(RANDOM_STATE + repeat * 10000 + int(feature_id) * 10 + fold)
                rng.shuffle(vals)
                X_perm[val_idx, col_idx] = vals
                for label in LABELS:
                    pkg = packages[label][fold - 1]
                    perm_scores[label][val_idx] = scorer.score_package(pkg, X_perm, cas)
            proba = logit_softmax(perm_scores[101], perm_scores[105])
            auc = roc_auc_score(y3, proba, labels=CLASS_ORDER, multi_class="ovr", average="macro")
            perm_aucs.append(auc)
            drops.append(baseline_auc - auc)

        rows.append({
            "feature_id": int(feature_id),
            "feature_name_en": english_name(feature_id, mapping),
            "domain": domain_name(feature_id),
            "baseline_macro_ovr_auc": baseline_auc,
            "mean_permuted_macro_ovr_auc": float(np.mean(perm_aucs)),
            "importance_auc_drop_mean": float(np.mean(drops)),
            "importance_auc_drop_std": float(np.std(drops, ddof=1)),
            "importance_auc_drop_min": float(np.min(drops)),
            "importance_auc_drop_max": float(np.max(drops)),
            "n_repeats": N_REPEATS_OVERALL,
            "data_path": str(data_path),
        })

    out = pd.DataFrame(rows).sort_values("importance_auc_drop_mean", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    out.to_csv(OUT_OVERALL_CSV, index=False, encoding="utf-8-sig")
    return out


def plot_bar(df, title, subtitle, out_base, value_col="importance_auc_drop_mean", err_col="importance_auc_drop_std"):
    setup_style()
    plot_df = df[df[value_col].abs() > MIN_ABS_IMPORTANCE_TO_PLOT].sort_values(value_col, ascending=False).copy()
    if TOP_N is not None:
        plot_df = plot_df.head(TOP_N)
    plot_df = plot_df.iloc[::-1]
    colors = [DOMAIN_COLORS.get(d, DOMAIN_COLORS["Other"]) for d in plot_df["domain"]]

    fig_h = max(5.2, 0.34 * len(plot_df) + 2.1)
    fig, ax = plt.subplots(figsize=(11.8, fig_h * 1.22), facecolor="white")
    y = np.arange(len(plot_df))
    xerr = plot_df[err_col].to_numpy() if err_col in plot_df.columns else None

    ax.barh(
        y,
        plot_df[value_col],
        xerr=xerr,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
        error_kw={"ecolor": "#374151", "lw": 1.0, "capsize": 2.5, "capthick": 1.0},
    )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature_name_en"], fontsize=15.5)
    ax.set_xlabel("Permutation importance (AUC decrease)", fontsize=16.0)
    fig.text(0.125, 0.982, title, ha="left", va="top", fontsize=23, fontweight="bold", color="#111827")
    fig.text(0.125, 0.952, subtitle, ha="left", va="top", fontsize=14.0, color="#4B5563")

    xmax = max(0.01, float(plot_df[value_col].max()))
    ax.set_xlim(0, xmax * 1.24)
    for yi, val in zip(y, plot_df[value_col]):
        ax.text(
            val + xmax * 0.025,
            yi,
            format_importance_value(float(val)),
            va="center",
            ha="left",
            fontsize=14.0,
            color="#111827",
        )

    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="x", labelsize=12.5)

    present_domains = [d for d in DOMAIN_COLORS if d in set(plot_df["domain"])]
    legend = [Patch(facecolor=DOMAIN_COLORS[d], label=d) for d in present_domains]
    ax.legend(handles=legend, loc="lower right", frameon=False, fontsize=13.0)

    fig.subplots_adjust(left=0.34, right=0.96, bottom=0.080, top=0.905)
    png = OUT_DIR / f"{out_base}.png"
    pdf = OUT_DIR / f"{out_base}.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf


def draw_panel(ax, df, title, value_col="importance_auc_drop_mean", err_col="importance_auc_drop_std"):
    plot_df = df[df[value_col].abs() > MIN_ABS_IMPORTANCE_TO_PLOT].sort_values(value_col, ascending=False).copy().iloc[::-1]
    colors = [DOMAIN_COLORS.get(d, DOMAIN_COLORS["Other"]) for d in plot_df["domain"]]
    y = np.arange(len(plot_df))
    xerr = plot_df[err_col].to_numpy() if err_col in plot_df.columns else None

    ax.barh(
        y,
        plot_df[value_col],
        xerr=xerr,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        error_kw={"ecolor": "#374151", "lw": 0.8, "capsize": 2.0, "capthick": 0.8},
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature_name_en"], fontsize=13.0)
    ax.set_title(title, loc="left", fontsize=19.0, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="x", labelsize=11)

    xmax = max(0.01, float(plot_df[value_col].max()))
    ax.set_xlim(0, xmax * 1.32)
    for yi, val in zip(y, plot_df[value_col]):
        ax.text(
            val + xmax * 0.025,
            yi,
            format_importance_value(float(val)),
            va="center",
            ha="left",
            fontsize=12.0,
            color="#111827",
        )


def plot_three_panel_horizontal(mild_df, severe_df, overall_df):
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(33.0, 17.0), facecolor="white")
    draw_panel(axes[0], mild_df, "Mild ASD vs. non-mild ASD")
    draw_panel(axes[1], severe_df, "Severe ASD vs. non-severe ASD")
    draw_panel(axes[2], overall_df, "Final three-class model")

    for ax in axes:
        ax.set_xlabel("AUC decrease", fontsize=14.5)

    fig.text(
        0.045,
        0.985,
        "Single-feature permutation importance of all used features",
        ha="left",
        va="top",
        fontsize=27,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.045,
        0.958,
        "Bars indicate mean AUC decrease after feature permutation; horizontal error bars indicate standard deviation across repeated permutations.",
        ha="left",
        va="top",
        fontsize=15.0,
        color="#4B5563",
    )

    legend_domains = ["Blood indicators", "Hair trace elements", "Food-specific IgG", "Urinary metabolites"]
    legend = [Patch(facecolor=DOMAIN_COLORS[d], label=d) for d in legend_domains]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=14.5, bbox_to_anchor=(0.5, 0.018))

    fig.subplots_adjust(left=0.090, right=0.985, bottom=0.085, top=0.900, wspace=0.50)
    fig.savefig(OUT_COMBINED_PNG, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_COMBINED_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return OUT_COMBINED_PNG, OUT_COMBINED_PDF


def short_name(name):
    replacements = {
        "Dehydroascorbic acid": "Dehydro-\nascorbic acid",
        "4-Aminophenol 3TMS": "4-Amino-\nphenol 3TMS",
        "Albumin/globulin ratio": "Albumin/\nglobulin",
        "3-Hydroxypalmitic acid": "3-Hydroxy-\npalmitic acid",
        "2-hydroxypentanoic acid NIST": "2-Hydroxy-\npentanoic acid",
        "Yeast-specific IgG": "Yeast\nIgG",
        "Rice-specific IgG": "Rice\nIgG",
        "Celery-specific IgG": "Celery\nIgG",
        "Beef-specific IgG": "Beef\nIgG",
        "Green-tea-specific IgG": "Green-tea\nIgG",
        "Pumpkin-specific IgG": "Pumpkin\nIgG",
        "Banana-specific IgG": "Banana\nIgG",
        "Lemon-specific IgG": "Lemon\nIgG",
        "Strawberry-specific IgG": "Strawberry\nIgG",
        "Sesame-specific IgG": "Sesame\nIgG",
        "Peanut-specific IgG": "Peanut\nIgG",
        "Lymphocyte percentage": "Lymphocyte\npercentage",
    }
    return replacements.get(str(name), str(name))


def draw_strip_panel(ax, df, title, value_col="importance_auc_drop_mean", err_col="importance_auc_drop_std"):
    plot_df = (
        df[df[value_col].abs() > MIN_ABS_IMPORTANCE_TO_PLOT]
        .sort_values(value_col, ascending=True)
        .copy()
    )
    y = np.arange(len(plot_df))
    colors = [DOMAIN_COLORS.get(d, DOMAIN_COLORS["Other"]) for d in plot_df["domain"]]
    xerr = plot_df[err_col].to_numpy() if err_col in plot_df.columns else None
    values = plot_df[value_col].to_numpy()

    ax.barh(
        y,
        values,
        xerr=xerr,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
        error_kw={"ecolor": "#374151", "lw": 1.0, "capsize": 3.2, "capthick": 1.0},
    )
    err = xerr if xerr is not None else np.zeros_like(values)
    xmin = min(0.0, float(np.nanmin(values - err)))
    xmax = max(0.01, float(np.nanmax(values + err)))
    span = xmax - xmin
    ax.set_xlim(xmin - span * 0.06, xmax + span * 0.18)
    ax.set_title(title, loc="left", fontsize=24, fontweight="bold", pad=10)
    ax.set_xlabel("Permutation importance (AUC decrease)", fontsize=17)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature_name_en"], fontsize=16.5)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="x", labelsize=14)
    ax.axvline(0, color="#6B7280", linewidth=1.0)

    for yi, val, er in zip(y, values, err):
        if val >= 0:
            xpos = val + er + span * 0.018
            ha = "left"
        else:
            xpos = val - er - span * 0.018
            ha = "right"
        ax.text(
            xpos,
            yi,
            format_importance_value(float(val)),
            ha=ha,
            va="center",
            fontsize=15.0,
            color="#111827",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
        )


def plot_three_model_horizontal_strip(mild_df, severe_df, overall_df):
    setup_style()
    panel_counts = [
        max(1, int((mild_df["importance_auc_drop_mean"].abs() > MIN_ABS_IMPORTANCE_TO_PLOT).sum())),
        max(1, int((severe_df["importance_auc_drop_mean"].abs() > MIN_ABS_IMPORTANCE_TO_PLOT).sum())),
        max(1, int((overall_df["importance_auc_drop_mean"].abs() > MIN_ABS_IMPORTANCE_TO_PLOT).sum())),
    ]
    fig_h = 5.2 + 0.52 * sum(panel_counts)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(22.0, fig_h),
        facecolor="white",
        gridspec_kw={"height_ratios": panel_counts},
    )
    draw_strip_panel(axes[0], mild_df, "Mild ASD vs. non-mild ASD")
    draw_strip_panel(axes[1], severe_df, "Severe ASD vs. non-severe ASD")
    draw_strip_panel(axes[2], overall_df, "Final three-class model")

    fig.text(
        0.035,
        0.985,
        "Single-feature permutation importance of all used features",
        ha="left",
        va="top",
        fontsize=31,
        fontweight="bold",
        color="#111827",
    )
    legend_domains = ["Blood indicators", "Hair trace elements", "Food-specific IgG", "Urinary metabolites"]
    legend = [Patch(facecolor=DOMAIN_COLORS[d], label=d) for d in legend_domains]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=17, bbox_to_anchor=(0.5, 0.012))

    fig.subplots_adjust(left=0.280, right=0.965, bottom=0.065, top=0.940, hspace=0.36)
    fig.savefig(OUT_STRIP_PNG, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_STRIP_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return OUT_STRIP_PNG, OUT_STRIP_PDF


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    branch_imp = pd.read_csv(BRANCH_IMPORTANCE_CSV)
    overall_imp = compute_overall_importance()

    outputs = []
    panel_parts = {}
    branch_specs = [
        (101, "Mild ASD vs. non-mild ASD", "single_feature_importance_mild_branch"),
        (105, "Severe ASD vs. non-severe ASD", "single_feature_importance_severe_branch"),
    ]
    for label, title_branch, out_base in branch_specs:
        part = branch_imp[
            branch_imp["positive_label"].astype(int).eq(label)
            & (
                branch_imp["in_selected_knn_subset"].astype(bool)
                | branch_imp["in_any_saved_xgb_split"].astype(bool)
            )
        ].copy()
        png, pdf = plot_bar(
            part,
            f"{title_branch} feature importance",
            "All features used by the final branch model; bars show AUC decrease after feature permutation.",
            out_base,
        )
        panel_parts[label] = part.copy()
        outputs.append((title_branch, png, pdf))

    png, pdf = plot_bar(
        overall_imp,
        "Final three-class model feature importance",
        "All features used by either branch; bars show macro OvR AUC decrease after feature permutation.",
        "single_feature_importance_final_3class",
    )
    outputs.append(("Final three-class model", png, pdf))

    combined_png, combined_pdf = plot_three_panel_horizontal(panel_parts[101], panel_parts[105], overall_imp)
    outputs.append(("Three-panel horizontal figure", combined_png, combined_pdf))
    strip_png, strip_pdf = plot_three_model_horizontal_strip(panel_parts[101], panel_parts[105], overall_imp)
    outputs.append(("Three-model horizontal strip figure", strip_png, strip_pdf))

    summary_parts = []
    for label in LABELS:
        part = branch_imp[branch_imp["positive_label"].astype(int).eq(label)].copy()
        part = part[
            part["in_selected_knn_subset"].astype(bool)
            | part["in_any_saved_xgb_split"].astype(bool)
        ].sort_values("importance_auc_drop_mean", ascending=False)
        if TOP_N is not None:
            part = part.head(TOP_N)
        part.insert(0, "plot", "mild_branch" if label == 101 else "severe_branch")
        summary_parts.append(part)
    overall_top = overall_imp.copy()
    if TOP_N is not None:
        overall_top = overall_top.head(TOP_N)
    overall_top.insert(0, "plot", "final_3class")
    summary_parts.append(overall_top)
    pd.concat(summary_parts, ignore_index=True).to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    lines = [
        "Single-feature permutation importance bar plots",
        "",
        "Generated figures:",
    ]
    for name, png_path, pdf_path in outputs:
        lines.append(f"{name}:")
        lines.append(f"  PNG: {png_path}")
        lines.append(f"  PDF: {pdf_path}")
    lines.extend([
        "",
        f"Overall 3-class importance CSV: {OUT_OVERALL_CSV}",
        f"Plot summary CSV: {OUT_SUMMARY_CSV}",
        "",
        "Final 3-class used features:",
        overall_imp[["rank", "feature_id", "feature_name_en", "domain", "importance_auc_drop_mean", "importance_auc_drop_std"]].to_string(index=False),
    ])
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
