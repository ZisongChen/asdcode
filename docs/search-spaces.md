# XGBoost, selected-feature KNN and Meta search records

[Fixed configurations](../parameters.json) | [Conventional baselines](baselines.md)

These are the distinct values **observed** in each search batch, not a
Cartesian grid. Counts include the reference configuration in each XGB
batch. The two severe batches share the same reference. The search
was exploratory: F5 informed branch, panel and direct XGB selection.
The code replays the selected settings rather than running these searches.

- Mild 2740: 4,097 XGB candidates including the reference. After coverage,
  nonconstant prediction and positive-rate checks and deduplication,
  48 candidates advanced to gate tuning.
- Severe B2255: 4,097 initial and 5,121 refinement candidates. The gate
  comparison considered 39 configurations.
- Coverage was a retrospective check on the known 5 + 7 inputs.
  For each of six configurations (two predictive, four auxiliary), retain
  features split in at least two development fits, then take the union.
  The resulting 20 included all 12 KNN inputs.
- Selected KNN: 228 candidates per branch on **fixed** inputs, not subset
  counts. Only uniform weighting at k=1. These are distinct from the
  full-input KNN baseline.
- Direct three-class XGB: one boosting round with three classes,
  not a pair of endpoint classifiers.

## Logistic Meta switch

| Parameter | Candidate values | Mild | Severe |
|---|---|---|---|
| Target | xgb_wrong, switch_good, gain_good, gain_big | gain_good | switch_good |
| Input dimensions | 10, 15 (adds five leaf statistics) | 15 | 15 |
| C | 0.05, 0.2, 1 | 1 | 0.05 |
| Class weights | None, balanced | None | None |
| Switch threshold | 0.10 to 0.90 by 0.02 | 0.48 | 0.14 |
| Branch cutoff | Inherited, not tuned in this gate search | 0.425 | 0.659 |

The four targets indicate an XGB error, an XGB error corrected by KNN,
a reduction in absolute probability error, or a reduction greater than
0.05, respectively. The first two use a classification cutoff of 0.5.
Each XGB configuration had up to 1,968 gate and threshold combinations;
single-class targets were skipped. Eligible development predictions used
KNN 5–95% of the time and predicted 10–90% positives. Ranking used mean
development AUC, then worst fold-wise gain over KNN, then minimum AUC.

## Recorded candidate values

### Mild XGB with severe B2255 held fixed (4,097)

| Parameter | Values |
|---|---|
| objective | binary:logistic |
| max depth | 2 |
| n estimators | 3 |
| learning rate | 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| subsample | 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1 |
| colsample bytree | 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1 |
| gamma | 0, 0.05, 0.1, 0.3, 0.5, 0.7, 1, 1.5, 2 |
| min child weight | 0.1, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5 |
| reg alpha | 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1 |
| reg lambda | 0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 3, 5 |
| scale pos weight | 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 |
| max delta step | 0, 1, 2, 3 |
| random state | 7 |
| eval metric | logloss |
| verbosity | 0 |
| n jobs | 1 |
| scaler | native_missing |

### Severe XGB: initial coverage search (4,097)

| Parameter | Values |
|---|---|
| objective | binary:logistic |
| max depth | 2 |
| n estimators | 3 |
| learning rate | 0.02, 0.05, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7 |
| subsample | 0.35, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1 |
| colsample bytree | 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.8 |
| gamma | 0, 0.1, 0.3, 0.5, 0.7, 1 |
| min child weight | 0.05, 0.1, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4 |
| reg alpha | 0, 0.1, 0.3, 0.5, 0.7 |
| reg lambda | 0.01, 0.05, 0.1, 0.3, 0.5, 1 |
| scale pos weight | 1, 1.25, 1.5, 2, 2.5, 3, 3.5 |
| max delta step | 0, 1, 2, 3 |
| random state | 2024 |
| eval metric | logloss |
| verbosity | 0 |
| n jobs | 1 |
| scaler | native_missing |

### Severe XGB: local refinement (5,121)

| Parameter | Values |
|---|---|
| objective | binary:logistic |
| max depth | 2 |
| n estimators | 3 |
| learning rate | 0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8 |
| subsample | 0.45, 0.48, 0.49, 0.5, 0.51, 0.52, 0.55, 0.58, 0.59, 0.6, 0.61, 0.62, 0.65 |
| colsample bytree | 0.25, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.4 |
| gamma | 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.5 |
| min child weight | 0.05, 0.1, 0.2, 0.5, 0.7, 0.75, 0.8, 0.9, 1, 1.1, 1.2, 1.5, 2 |
| reg alpha | 0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1 |
| reg lambda | 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 2 |
| scale pos weight | 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 4 |
| max delta step | 0, 1, 2, 3 |
| random state | 2024 |
| eval metric | logloss |
| verbosity | 0 |
| n jobs | 1 |
| scaler | native_missing |

### Direct three-class XGB (129)

| Parameter | Values |
|---|---|
| objective | multi:softprob |
| max depth | 2 |
| n estimators | 1 |
| learning rate | 0.02, 0.05, 0.1, 0.2, 0.4 |
| subsample | 0.6, 0.8, 0.9, 1 |
| colsample bytree | 0.2, 0.3, 0.5, 0.8, 1 |
| gamma | 0, 0.1, 0.5, 1, 2, 5 |
| min child weight | 0.5, 1, 2, 3, 4, 5, 8 |
| reg alpha | 0, 0.1, 0.5, 1 |
| reg lambda | 0.05, 0.3, 1, 3, 10 |
| max delta step | 0, 1, 2, 3 |
| random state | 1234 |
| eval metric | mlogloss |
| verbosity | 0 |
| n jobs | 1 |
| num class | 3 |
| scaler | native_missing |

### Mild selected-feature KNN: five inputs (228)

| Parameter | Values |
|---|---|
| n neighbors | 1, 2, 3, 5, 7, 9, 11, 15, 17, 21 |
| metric | chebyshev, euclidean, manhattan |
| weights | distance, uniform |
| scaler | minmax, quantile_uniform, robust, standard |

### Severe selected-feature KNN: seven inputs (228)

| Parameter | Values |
|---|---|
| n neighbors | 1, 2, 3, 5, 7, 9, 11, 15, 17, 21 |
| metric | chebyshev, euclidean, manhattan |
| weights | distance, uniform |
| scaler | minmax, quantile_uniform, robust, standard |
