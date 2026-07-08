# ASD Severity Classification Code Availability

This repository contains the code used to build and evaluate the ASD severity
classification framework described in the manuscript.

The released code focuses on reproducibility of the modeling workflow:

1. Search selected-feature KNN subsets from XGBoost-used raw features.
2. Train two endpoint-oriented binary branches:
   - mild ASD vs. non-mild ASD
   - severe ASD vs. non-severe ASD
3. Combine XGBoost, selected-feature KNN, and a meta-switch into branch-level
   corrected predictions.
4. Merge the two binary branches into a three-class ASD severity classifier.
5. Reproduce saved 5-fold predictions and generate interpretation analyses.

## Repository Layout

```text
code/
  search_xgb_used_union_raw_knn_subset_101_105.py
  tune_xgb_meta_knn_xgbunion_raw_101_105.py
  eval_xgb_meta_knn_xgbunion_raw_3class_auc.py
  save_xgb_meta_knn_xgbunion_raw_3class_cv5_models.py
  reproduce_saved_xgb_meta_knn_xgbunion_raw_3class_cv5.py
  tune_raw_knn_leaf_meta_only_101_105.py
  final_ensemble_permutation_importance_branches.py
  final_xgb_shap_domain_analysis.py
  plot_single_feature_importance_bars.py
  plot_top6_branch_feature_severity_distributions.py
  make_permutation_nonzero_feature_tables.py
column_dict.txt
requirements.txt
```

## Data Availability

The original clinical/laboratory dataset is not included in this repository
because it may contain sensitive participant information. The scripts expect a
local Excel file named:

```text
D:/shixi/filled3_总表.xlsx
```

or an equivalent `filled3_*.xlsx` file under `D:/shixi`.

The label column is automatically detected when the column named `标签` is
available, or when a label-like column contains the ASD severity labels used in
the study.

## Core Workflow

Run the scripts from the repository root.

```powershell
python code/search_xgb_used_union_raw_knn_subset_101_105.py
python code/tune_xgb_meta_knn_xgbunion_raw_101_105.py
python code/eval_xgb_meta_knn_xgbunion_raw_3class_auc.py
python code/save_xgb_meta_knn_xgbunion_raw_3class_cv5_models.py
python code/reproduce_saved_xgb_meta_knn_xgbunion_raw_3class_cv5.py
```

The final saved model workflow uses fixed 5-fold stratified cross-validation
with `random_state=1234`.

## Notes

- Data files, trained model binaries, figures, and manuscript files are excluded
  from version control.
- The code uses raw biomarker columns with numeric IDs in the range 2000--5999.
- `column_dict.txt` maps feature IDs to feature names.
- The final model does not use any manually weighted leaf feature such as
  `leaf * 0.08`.

