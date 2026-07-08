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

## Data Availability and Path Configuration

The original clinical/laboratory dataset is not included in this repository
because it may contain sensitive participant information. To run the code on
your own data, replace the local data path by setting one of the following
environment variables before running the scripts.

Recommended: point directly to one Excel file:

```powershell
$env:ASD_DATA_PATH = "path/to/your_asd_dataset.xlsx"
```

Alternative: point to a directory containing the Excel file:

```powershell
$env:ASD_DATA_DIR = "path/to/data_directory"
$env:ASD_DATA_FILE = "your_asd_dataset.xlsx"
```

If `ASD_DATA_PATH` is not set, scripts look for `ASD_DATA_FILE` under
`ASD_DATA_DIR`. If neither variable is set, scripts fall back to the
repository-local `data/` directory and search for a file matching
`filled3_*.xlsx`.

If your label column is not named `label`, set:

```powershell
$env:ASD_TARGET_COLUMN = "your_label_column_name"
```

Many scripts can also automatically detect a label-like column when it contains
the ASD severity labels described below.

## Expected Dataset Structure

The input dataset should be a single Excel workbook (`.xlsx`) with one row per
participant/sample. The code expects the following structure.

| Column type | Requirement |
|---|---|
| Sample rows | One row corresponds to one participant/sample. |
| Label column | A severity label column, preferably named `label`; otherwise set `ASD_TARGET_COLUMN`. |
| Raw biomarker features | Feature columns should use numeric column names or numeric-like strings. |
| Feature ID range | The model uses raw biomarker columns whose IDs are in `2000 <= ID < 6000`. |
| Missing values | Native empty cells/NaN are accepted. The sentinel value `88888888` is also treated as missing. |
| All-missing features | Columns that are entirely missing are dropped automatically. |

Severity labels follow the convention used in the study:

| Original label | Meaning in this code |
|---:|---|
| `101` | Mild ASD endpoint branch positive class |
| `105` | Severe ASD endpoint branch positive class |
| other labels, e.g. `102`, `103`, `104` | Mapped to the middle/non-endpoint class `0` for three-class evaluation |

The three-class model therefore uses class order:

```text
0 = moderate/non-endpoint ASD
101 = mild ASD
105 = severe ASD
```

The released `column_dict.txt` maps feature IDs to feature names using the
format:

```text
Feature name: feature_id
```

For example:

```text
Citric acid: 5023
Zinc: 3023
```

If you use a different feature dictionary, replace `column_dict.txt` with the
same `name: ID` format.

## Files or Paths You May Need to Replace

The scripts no longer contain the original local machine path. In a new
environment, usually only these items need to be changed:

| Item | How to configure |
|---|---|
| Dataset Excel file | Set `ASD_DATA_PATH`, or set `ASD_DATA_DIR` and `ASD_DATA_FILE`. |
| Label column name | Set `ASD_TARGET_COLUMN` if your label column is not `label`. |
| Feature-name dictionary | Replace `column_dict.txt` if your feature IDs/names differ. |
| Saved model directory | By default, generated model files are written under `saved_models/`. |
| Intermediate result CSV files | Generated in the repository root or under `saved_models/`; these are ignored by Git. |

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

The scripts should usually be run in this order:

1. `search_xgb_used_union_raw_knn_subset_101_105.py`  
   Builds the cross-branch raw-feature pool and searches selected-feature KNN
   subsets.

2. `tune_xgb_meta_knn_xgbunion_raw_101_105.py`  
   Trains and evaluates branch-level `XGBoost -> meta-switch -> KNN` candidates.

3. `eval_xgb_meta_knn_xgbunion_raw_3class_auc.py`  
   Selects the branch configurations and evaluates the combined three-class
   model.

4. `save_xgb_meta_knn_xgbunion_raw_3class_cv5_models.py`  
   Saves the five-fold branch model packages and out-of-fold predictions.

5. `reproduce_saved_xgb_meta_knn_xgbunion_raw_3class_cv5.py`  
   Reconstructs predictions and metrics from the saved model packages.

Interpretation scripts such as permutation importance and SHAP analyses require
the saved model packages under:

```text
saved_models/xgb_meta_knn_xgbunion_raw_3class_cv5/
```

Run the training/saving scripts first before running interpretation scripts.

## Notes

- Data files, trained model binaries, figures, and manuscript files are excluded
  from version control.
- The code uses raw biomarker columns with numeric IDs in the range 2000--5999.
- `column_dict.txt` maps feature IDs to feature names.
- The final model does not use any manually weighted leaf feature such as
  `leaf * 0.08`.
