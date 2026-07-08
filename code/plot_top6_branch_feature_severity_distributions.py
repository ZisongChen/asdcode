#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


warnings.filterwarnings("ignore", category=UserWarning)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent
SOURCE_DIR = Path(os.environ.get("ASD_DATA_DIR", DATA_DIR / "data")).expanduser()
MODEL_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5"
INTERP_DIR = MODEL_DIR / "final_interpretation"
IMPORTANCE_CSV = INTERP_DIR / "final_ensemble_permutation_importance_branches.csv"
OUT_DIR = INTERP_DIR / "figures" / "feature_severity_distributions"
OUT_STATS = INTERP_DIR / "top6_branch_feature_severity_distribution_stats.csv"
OUT_PAIRWISE = INTERP_DIR / "top6_branch_feature_severity_distribution_pairwise.csv"
OUT_XLSX = INTERP_DIR / "top6_branch_feature_severity_distribution_tables.xlsx"
OUT_REPORT = INTERP_DIR / "top6_branch_feature_severity_distribution_report.txt"

TARGET_COLUMN = "标签"
GROUP_ORDER = ["Mild ASD", "Moderate ASD", "Severe ASD"]
GROUP_COLORS = {
    "Mild ASD": "#2563EB",
    "Moderate ASD": "#F59E0B",
    "Severe ASD": "#16A34A",
}
PAPER_GROUP_COLORS = {
    "Mild ASD": "#5B8DB8",
    "Moderate ASD": "#B7B7B7",
    "Severe ASD": "#C95D63",
}
BRANCH_NAMES = {
    101: "Mild ASD vs. non-mild ASD branch",
    105: "Severe ASD vs. non-severe ASD branch",
}
TOP_N = 6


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


def find_target_column(df):
    if TARGET_COLUMN in df.columns:
        return TARGET_COLUMN
    for col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        labels = set(vals.astype(int).unique().tolist())
        if {101, 105}.issubset(labels) and labels.issubset({101, 102, 103, 104, 105}):
            return col
    raise KeyError("Could not find target label column.")


def severity_group(label):
    label = int(label)
    if label == 101:
        return "Mild ASD"
    if label == 105:
        return "Severe ASD"
    return "Moderate ASD"


def load_top_features():
    imp = pd.read_csv(IMPORTANCE_CSV)
    rows = []
    for label in [101, 105]:
        part = (
            imp[imp["positive_label"].astype(int) == label]
            .sort_values("rank")
            .head(TOP_N)
            .copy()
        )
        part["branch_title"] = BRANCH_NAMES[label]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def load_data(feature_ids):
    data_path = find_data_path()
    df = pd.read_excel(data_path, engine="openpyxl")
    df.replace(88888888, np.nan, inplace=True)
    target_col = find_target_column(df)
    df["severity_group"] = df[target_col].map(severity_group)

    col_lookup = {str(c): c for c in df.columns}
    missing = [str(fid) for fid in feature_ids if str(fid) not in col_lookup]
    if missing:
        raise KeyError(f"Missing feature columns in data: {missing}")
    return df, col_lookup, data_path


def bh_fdr(p_values):
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty_like(pv)
    out[order] = adj
    q[valid] = out
    return q


def fmt_p(value):
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return f"{value:.1e}"
    return f"{value:.3f}"


def panel_letter(index):
    return chr(ord("A") + index)


def summarize_values(values):
    vals = pd.Series(values)
    vals = pd.to_numeric(vals, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "iqr_text": "NA",
        }
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr_text": f"{med:.3g} [{q1:.3g}, {q3:.3g}]",
    }


def compute_stats(df, col_lookup, top_features):
    stat_rows = []
    pair_rows = []
    for _, feat in top_features.iterrows():
        fid = int(feat["feature_id"])
        col = col_lookup[str(fid)]
        groups = {}
        for group in GROUP_ORDER:
            vals = pd.to_numeric(df.loc[df["severity_group"] == group, col], errors="coerce").dropna()
            groups[group] = vals.to_numpy(dtype=float)

        valid_groups = [v for v in groups.values() if len(v) > 0]
        kw_p = kruskal(*valid_groups).pvalue if len(valid_groups) >= 2 else np.nan
        row = {
            "positive_label": int(feat["positive_label"]),
            "branch": feat["branch"],
            "rank": int(feat["rank"]),
            "feature_id": fid,
            "feature_name_en": feat["feature_name_en"],
            "domain": feat["domain"],
            "importance_auc_drop_mean": float(feat["importance_auc_drop_mean"]),
            "kruskal_p": float(kw_p) if np.isfinite(kw_p) else np.nan,
        }
        for group in GROUP_ORDER:
            summary = summarize_values(groups[group])
            prefix = group.lower().replace(" ", "_")
            for key, value in summary.items():
                row[f"{prefix}_{key}"] = value
        stat_rows.append(row)

        comparisons = [
            ("Mild ASD", "Moderate ASD"),
            ("Mild ASD", "Severe ASD"),
            ("Moderate ASD", "Severe ASD"),
        ]
        raw_p = []
        tmp_rows = []
        for g1, g2 in comparisons:
            v1, v2 = groups[g1], groups[g2]
            if len(v1) == 0 or len(v2) == 0:
                p = np.nan
            else:
                p = mannwhitneyu(v1, v2, alternative="two-sided").pvalue
            raw_p.append(p)
            tmp_rows.append({
                "positive_label": int(feat["positive_label"]),
                "branch": feat["branch"],
                "rank": int(feat["rank"]),
                "feature_id": fid,
                "feature_name_en": feat["feature_name_en"],
                "comparison": f"{g1} vs {g2}",
                "p": p,
                "median_diff": np.nanmedian(v1) - np.nanmedian(v2) if len(v1) and len(v2) else np.nan,
            })
        q_vals = bh_fdr(raw_p)
        for item, q in zip(tmp_rows, q_vals):
            item["fdr_q"] = q
            pair_rows.append(item)

    stat_df = pd.DataFrame(stat_rows)
    stat_df["kruskal_fdr_q"] = bh_fdr(stat_df["kruskal_p"].to_numpy(dtype=float))
    pair_df = pd.DataFrame(pair_rows)
    return stat_df, pair_df


def setup_style():
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.titleweight": "bold",
        "axes.edgecolor": "#D1D5DB",
        "axes.labelcolor": "#111827",
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "figure.dpi": 160,
    })


def add_box_scatter(ax, values_by_group):
    positions = np.arange(len(GROUP_ORDER))
    values = [values_by_group[g] for g in GROUP_ORDER]
    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.50,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.4},
        boxprops={"linewidth": 1.0, "color": "#374151"},
        whiskerprops={"linewidth": 1.0, "color": "#6B7280"},
        capprops={"linewidth": 1.0, "color": "#6B7280"},
    )
    for patch, group in zip(bp["boxes"], GROUP_ORDER):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.18)

    rng = np.random.default_rng(2026)
    for pos, group in zip(positions, GROUP_ORDER):
        vals = values_by_group[group]
        if len(vals) == 0:
            continue
        jitter = rng.normal(0, 0.045, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=18,
            alpha=0.76,
            color=GROUP_COLORS[group],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(["Mild", "Moderate", "Severe"], fontsize=14.0)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_paper_box_scatter(ax, values_by_group):
    positions = np.arange(len(GROUP_ORDER))
    values = [values_by_group[g] for g in GROUP_ORDER]
    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.15},
        boxprops={"linewidth": 0.9, "color": "#4B5563"},
        whiskerprops={"linewidth": 0.9, "color": "#4B5563"},
        capprops={"linewidth": 0.9, "color": "#4B5563"},
    )
    for patch, group in zip(bp["boxes"], GROUP_ORDER):
        patch.set_facecolor(PAPER_GROUP_COLORS[group])
        patch.set_alpha(0.26)

    rng = np.random.default_rng(2026)
    for pos, group in zip(positions, GROUP_ORDER):
        vals = values_by_group[group]
        if len(vals) == 0:
            continue
        jitter = rng.normal(0, 0.045, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=22,
            alpha=0.72,
            color=PAPER_GROUP_COLORS[group],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(["Mild-ASD", "Moderate-ASD", "Severe-ASD"], fontsize=16.5)
    ax.set_ylabel("Feature value", fontsize=17.0)
    ax.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.75, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B5563")
    ax.spines["bottom"].set_color("#4B5563")
    ax.tick_params(axis="y", labelsize=15.0)


def plot_paper_style_distribution(df, col_lookup, top_features, stat_df, out_base):
    setup_style()
    fig, axes = plt.subplots(4, 3, figsize=(27.0, 23.5), facecolor="white")
    row_specs = [
        (105, "Severe-ASD vs rest branch", "Severe-ASD branch"),
        (101, "Mild-ASD vs rest branch", "Mild-ASD branch"),
    ]
    panel_idx = 0
    for branch_idx, (label, row_label, title_branch) in enumerate(row_specs):
        part = top_features[top_features["positive_label"].astype(int) == label].sort_values("rank")
        row_start = branch_idx * 2
        for feat_idx, (_, feat) in enumerate(part.iterrows()):
            row_idx = row_start + feat_idx // 3
            col_idx = feat_idx % 3
            ax = axes[row_idx, col_idx]
            fid = int(feat["feature_id"])
            col = col_lookup[str(fid)]
            values_by_group = {
                group: pd.to_numeric(df.loc[df["severity_group"] == group, col], errors="coerce").dropna().to_numpy(dtype=float)
                for group in GROUP_ORDER
            }
            add_paper_box_scatter(ax, values_by_group)
            p_row = stat_df[
                (stat_df["positive_label"].astype(int) == label)
                & (stat_df["feature_id"].astype(int) == fid)
            ]
            p_value = float(p_row["kruskal_p"].iloc[0]) if len(p_row) else np.nan
            ax.set_title(
                f"({panel_letter(panel_idx)}) {feat['feature_name_en']}\n"
                f"{title_branch}; p = {fmt_p(p_value)}",
                fontsize=19.0,
                fontweight="normal",
                pad=12,
            )
            if feat_idx == 0:
                ax.text(
                    -0.18,
                    -0.08,
                    row_label,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=20.5,
                    fontweight="bold",
                    color="#111111",
                )
            panel_idx += 1

    fig.tight_layout(rect=[0.045, 0.020, 0.995, 0.990], w_pad=2.6, h_pad=3.2)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_branch_grid(df, col_lookup, top_features, label, out_base):
    setup_style()
    part = top_features[top_features["positive_label"].astype(int) == label].sort_values("rank")
    fig, axes = plt.subplots(2, 3, figsize=(21.5, 12.5), facecolor="white")
    axes = axes.ravel()
    for ax, (_, feat) in zip(axes, part.iterrows()):
        fid = int(feat["feature_id"])
        col = col_lookup[str(fid)]
        values_by_group = {
            group: pd.to_numeric(df.loc[df["severity_group"] == group, col], errors="coerce").dropna().to_numpy(dtype=float)
            for group in GROUP_ORDER
        }
        add_box_scatter(ax, values_by_group)
        ax.set_title(
            f"#{int(feat['rank'])} {feat['feature_name_en']}",
            fontsize=16.5,
            pad=10,
            color="#111827",
        )
        ax.text(
            0.0,
            1.02,
            f"AUC drop = {float(feat['importance_auc_drop_mean']):.3f}",
            transform=ax.transAxes,
            fontsize=13.5,
            color="#4B5563",
            ha="left",
        )
        ax.tick_params(axis="y", labelsize=11.5)

    fig.suptitle(BRANCH_NAMES[label], fontsize=26, fontweight="bold", y=0.982)
    fig.text(
        0.5,
        0.948,
        "Distribution of the top six branch-important features across ASD severity groups",
        ha="center",
        fontsize=15.0,
        color="#4B5563",
    )
    handles = [Patch(facecolor=GROUP_COLORS[g], alpha=0.25, edgecolor=GROUP_COLORS[g], label=g) for g in GROUP_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.012), fontsize=15.0)
    fig.tight_layout(rect=[0.025, 0.06, 0.99, 0.925])
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_combined_grid(df, col_lookup, top_features, out_base):
    setup_style()
    fig, axes = plt.subplots(2, TOP_N, figsize=(36.0, 12.5), facecolor="white")
    for row_idx, label in enumerate([101, 105]):
        part = top_features[top_features["positive_label"].astype(int) == label].sort_values("rank")
        for col_idx, (_, feat) in enumerate(part.iterrows()):
            ax = axes[row_idx, col_idx]
            fid = int(feat["feature_id"])
            col = col_lookup[str(fid)]
            values_by_group = {
                group: pd.to_numeric(df.loc[df["severity_group"] == group, col], errors="coerce").dropna().to_numpy(dtype=float)
                for group in GROUP_ORDER
            }
            add_box_scatter(ax, values_by_group)
            ax.set_title(f"#{int(feat['rank'])} {feat['feature_name_en']}", fontsize=15.5, pad=9)
            ax.text(
                0.0,
                1.02,
                f"drop {float(feat['importance_auc_drop_mean']):.3f}",
                transform=ax.transAxes,
                fontsize=13.0,
                color="#4B5563",
                ha="left",
            )
            ax.tick_params(axis="y", labelsize=10.5)
            if col_idx == 0:
                ax.set_ylabel("Mild branch" if label == 101 else "Severe branch", fontsize=16.5, fontweight="bold")

    fig.suptitle("Top branch-important feature distributions by ASD severity", fontsize=28, fontweight="bold", y=0.982)
    fig.text(
        0.5,
        0.948,
        "Each panel shows raw feature values in mild, moderate, and severe ASD groups.",
        ha="center",
        fontsize=15.5,
        color="#4B5563",
    )
    handles = [Patch(facecolor=GROUP_COLORS[g], alpha=0.25, edgecolor=GROUP_COLORS[g], label=g) for g in GROUP_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.012), fontsize=15.0)
    fig.tight_layout(rect=[0.018, 0.065, 0.995, 0.925])
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    top_features = load_top_features()
    df, col_lookup, data_path = load_data(top_features["feature_id"].astype(int).tolist())
    stat_df, pair_df = compute_stats(df, col_lookup, top_features)

    combined_base = OUT_DIR / "top6_branch_features_severity_distributions_combined"
    paper_base = OUT_DIR / "top6_branch_features_severity_distributions_paper_style"
    mild_base = OUT_DIR / "top6_mild_branch_features_severity_distributions"
    severe_base = OUT_DIR / "top6_severe_branch_features_severity_distributions"
    plot_combined_grid(df, col_lookup, top_features, combined_base)
    plot_paper_style_distribution(df, col_lookup, top_features, stat_df, paper_base)
    plot_branch_grid(df, col_lookup, top_features, 101, mild_base)
    plot_branch_grid(df, col_lookup, top_features, 105, severe_base)

    stat_df.to_csv(OUT_STATS, index=False, encoding="utf-8-sig")
    pair_df.to_csv(OUT_PAIRWISE, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        top_features.to_excel(writer, sheet_name="top6_features", index=False)
        stat_df.to_excel(writer, sheet_name="group_distribution_stats", index=False)
        pair_df.to_excel(writer, sheet_name="pairwise_tests", index=False)

    report_rows = stat_df[[
        "positive_label",
        "rank",
        "feature_name_en",
        "importance_auc_drop_mean",
        "mild_asd_iqr_text",
        "moderate_asd_iqr_text",
        "severe_asd_iqr_text",
        "kruskal_p",
        "kruskal_fdr_q",
    ]].copy()
    report_rows["kruskal_p"] = report_rows["kruskal_p"].map(fmt_p)
    report_rows["kruskal_fdr_q"] = report_rows["kruskal_fdr_q"].map(fmt_p)

    lines = [
        "Top-6 branch feature distributions by ASD severity",
        f"data_path: {data_path}",
        "",
        report_rows.to_string(index=False),
        "",
        "Saved figures:",
        str(combined_base.with_suffix(".png")),
        str(combined_base.with_suffix(".pdf")),
        str(paper_base.with_suffix(".png")),
        str(paper_base.with_suffix(".pdf")),
        str(mild_base.with_suffix(".png")),
        str(mild_base.with_suffix(".pdf")),
        str(severe_base.with_suffix(".png")),
        str(severe_base.with_suffix(".pdf")),
        "",
        "Saved tables:",
        str(OUT_STATS),
        str(OUT_PAIRWISE),
        str(OUT_XLSX),
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
