#!/usr/bin/env python3
# coding: utf-8

from pathlib import Path
import os

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent
INTERP_DIR = DATA_DIR / "saved_models" / "xgb_meta_knn_xgbunion_raw_3class_cv5" / "final_interpretation"
OUT_DIR = INTERP_DIR / "permutation_nonzero_tables"
BRANCH_FILE = INTERP_DIR / "final_ensemble_permutation_importance_branches.csv"
THREE_FILE = INTERP_DIR / "final_3class_single_feature_permutation_importance.csv"
OUT_CSV = OUT_DIR / "permutation_nonzero_features_all_models.csv"
OUT_TEX = OUT_DIR / "permutation_nonzero_features_all_models.tex"


MODEL_NAMES = {
    101: "Mild ASD vs. non-mild ASD",
    105: "Severe ASD vs. non-severe ASD",
}


def latex_escape(text):
    text = str(text)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def pct(value):
    return f"{100.0 * float(value):.2f}"


def build_rows():
    rows = []
    branch = pd.read_csv(BRANCH_FILE)
    for label, model_name in MODEL_NAMES.items():
        part = branch[
            (branch["positive_label"].astype(int) == label)
            & (branch["importance_auc_drop_mean"].abs() > 1e-12)
        ].copy()
        part = part.sort_values("importance_auc_drop_mean", ascending=False)
        for order, (_, row) in enumerate(part.iterrows(), start=1):
            rows.append({
                "model": model_name,
                "order": order,
                "feature_id": int(row["feature_id"]),
                "feature_name_en": row["feature_name_en"],
                "domain": row["domain"],
                "baseline_auc": row["baseline_auc"],
                "mean_permuted_auc": row["mean_permuted_auc"],
                "importance_auc_drop_mean": row["importance_auc_drop_mean"],
                "importance_auc_drop_std": row["importance_auc_drop_std"],
                "importance_auc_drop_min": row["importance_auc_drop_min"],
                "importance_auc_drop_max": row["importance_auc_drop_max"],
            })

    three = pd.read_csv(THREE_FILE)
    three = three[three["importance_auc_drop_mean"].abs() > 1e-12].copy()
    three = three.sort_values("importance_auc_drop_mean", ascending=False)
    for order, (_, row) in enumerate(three.iterrows(), start=1):
        rows.append({
            "model": "Three-class ASD severity",
            "order": order,
            "feature_id": int(row["feature_id"]),
            "feature_name_en": row["feature_name_en"],
            "domain": row["domain"],
            "baseline_auc": row["baseline_macro_ovr_auc"],
            "mean_permuted_auc": row["mean_permuted_macro_ovr_auc"],
            "importance_auc_drop_mean": row["importance_auc_drop_mean"],
            "importance_auc_drop_std": row["importance_auc_drop_std"],
            "importance_auc_drop_min": row["importance_auc_drop_min"],
            "importance_auc_drop_max": row["importance_auc_drop_max"],
        })
    return pd.DataFrame(rows)


def write_latex(df):
    lines = [
        r"\begin{scriptsize}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{longtable}{@{}l r r p{4.1cm} p{2.6cm} r r r r@{}}",
        r"\caption{Non-zero permutation-test feature importance for the two binary branch models and the final three-class ASD severity model.}",
        r"\label{tab:permutation_nonzero_features}\\",
        r"\toprule",
        r"Model & No. & ID & Feature & Domain & Baseline AUC & Permuted AUC & AUC drop & SD \\",
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{Non-zero permutation-test feature importance (continued).}\\",
        r"\toprule",
        r"Model & No. & ID & Feature & Domain & Baseline AUC & Permuted AUC & AUC drop & SD \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{9}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for model, part in df.groupby("model", sort=False):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{latex_escape(model)}}}}}\\")
        for _, row in part.iterrows():
            lines.append(
                " & ".join([
                    latex_escape(model),
                    str(int(row["order"])),
                    str(int(row["feature_id"])),
                    latex_escape(row["feature_name_en"]),
                    latex_escape(row["domain"]),
                    pct(row["baseline_auc"]),
                    pct(row["mean_permuted_auc"]),
                    pct(row["importance_auc_drop_mean"]),
                    pct(row["importance_auc_drop_std"]),
                ])
                + r" \\"
            )

    lines.extend([
        r"\end{longtable}",
        r"\vspace{-0.5em}",
        r"\noindent\footnotesize{AUC drop is computed as baseline AUC minus mean permuted AUC. Negative values are retained and indicate that permutation slightly increased AUC under repeated testing.}",
        r"\end{scriptsize}",
    ])
    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_rows()
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_latex(df)
    print(f"Saved CSV: {OUT_CSV}")
    print(f"Saved LaTeX: {OUT_TEX}")
    print("")
    print(df.groupby("model", sort=False).size().to_string())
    print("")
    display = df.copy()
    for col in ["baseline_auc", "mean_permuted_auc", "importance_auc_drop_mean", "importance_auc_drop_std"]:
        display[col] = display[col].map(lambda x: f"{100 * x:.2f}%")
    print(display[[
        "model", "order", "feature_id", "feature_name_en", "domain",
        "baseline_auc", "mean_permuted_auc", "importance_auc_drop_mean", "importance_auc_drop_std",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
