# Conventional baseline hyperparameters

[LaTeX table](baselines.tex) | [Exact settings](../parameters.json) | [XGB, selected KNN and Meta](search-spaces.md)

The six full-input baselines below were fit separately for mild vs. rest,
severe vs. rest and direct three-class prediction. The reference matrix has
315 features; the final training partition retained 297 usable columns.
These are not the two selected-feature KNN branches. Numerical settings
are rounded for display. Use the JSON values for reproduction.


## Logistic regression (LR)

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| $C$ | $10^{-5}$ to $10^3$ (41 log-spaced values) (a) | 0.00001585 | 0.000631 | 0.001585 |
| Class weights | None, balanced | None | Balanced | None |
| Penalty | L2 | L2 | L2 | L2 |
| Transformation | Std, MM, Robust, QT | Robust | QT | QT |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.286 | 0.493 | Argmax |

## Support vector machine (SVM)

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| $C$ | $10^{-3}$ to $10^3$ (13 log-spaced values) (a) | 0.03162 | 0.001 | 0.03162 |
| Kernel | Linear, RBF, sigmoid, polynomial | Sigmoid | Polynomial | Sigmoid |
| $\gamma$ | `scale`, 0.001, 0.01, 0.1, 1 (b) | 0.01 | `scale` | 1 |
| Polynomial degree | 2, 3 | --- | 3 | --- |
| `coef0` | 0 (sigmoid), 1 (polynomial) | 0 | 1 | 0 |
| Class weights | None, balanced | None | Balanced | None |
| Transformation | Std, MM, Robust, QT | Robust | Robust | Robust |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.195 | 0.501 | Argmax |

## Random forest (RF)

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| Number of trees | 50, 100, 200 | 50 | 200 | 50 |
| Maximum depth | 2, 3, 5, 8, unrestricted | 5 | 2 | 5 |
| Minimum leaf size | 1, 2, 3, 5, 8 | 2 | 8 | 1 |
| `max_features` | `sqrt`, 0.3, 0.7, 1.0 | 0.7 | 0.3 | 0.7 |
| Class weights | None, balanced | Balanced | Balanced | Balanced |
| Transformation | None | None | None | None |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.254 | 0.192 | Argmax |

## Gaussian naive Bayes (GNB)

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| Variance smoothing | $10^{-12}$ to $10^1$ (129 log-spaced values) (a) | 0.1 | 4.9581 | 10 |
| Transformation | Std, MM, Robust, QT | Std | QT | QT |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.500 | 0.004 | Argmax |

## Multilayer perceptron (MLP)

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| Hidden layers | (4), (8), (12), (16), (24), (8, 4), (16, 8) | (8) | (16, 8) | (4) |
| $\alpha$ | 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000 | 30 | 100 | 1000 |
| Activation | tanh, ReLU | ReLU | tanh | ReLU |
| Solver | lbfgs | lbfgs | lbfgs | lbfgs |
| Transformation | Std, MM, Robust, QT | QT | Robust | QT |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.184 | 0.492 | Argmax |

## Full-feature KNN

| Parameter | Candidate space | Mild | Severe | Three-class |
|---|---|---|---|---|
| Neighbors | 1–21, 25, 29, 33 | 11 | 33 | 21 |
| Distance metric | Manhattan, Euclidean, Chebyshev | Chebyshev | Euclidean | Euclidean |
| Weights | Uniform, inverse distance | Inverse distance | Inverse distance | Uniform |
| Transformation | Std, MM, Robust, QT | MM | QT | Std |
| Decision rule | 0 to 1 by 0.001 (binary) | 0.244 | 0.393 | Argmax |

### Search details

- (a) Retained candidates also include C = 0.03, 0.3, 3 for LR/SVM and
  smoothing = 1e-9, 1e-7, 1e-5, 0.001, 0.01, 0.1, 1 for GNB.
- (b) The gamma choices apply to radial basis function and sigmoid kernels.
  Polynomial uses `scale`; linear ignores gamma. SVM uses probability estimates.
  Dashes are inapplicable settings. None means no weighting or scaling.
- Std = standard scaling; MM = min–max; Robust = robust scaling;
  QT = uniform quantile transformation (20 quantiles, seed 1234).
  Each training partition fits its own usable-column filter, median imputer
  and transformer. RF omits scaling. For KNN, k=1 uses uniform weights only.
- Initial candidates were retained and additional configurations sampled
  without replacement. These spaces are not exhaustive grids. Candidate
  sampling used seed `20261102 + sum(map(ord, model + task))` with the
  identifiers below. LR, RF, SVM and MLP use model seed 1234.
- Rank eligible configurations by mean F1–F4 validation AUC, then higher
  worst fold AUC, lower SD and lower candidate index. Binary thresholds
  maximize positive-class F1 on pooled out-of-fold scores. Three-class
  prediction uses the largest class probability. The release runs the
  fixed configurations rather than replaying the historical search.

### Search budgets

1,664 attempts per task, 4,992 overall. Counts include unsuccessful attempts.
Selected candidate numbers are identifiers, not ranks.

| Task | Model | Candidates | Valid development candidates | Selected candidate |
|---|---|---:|---:|---:|
| 101 | LR | 256 | 206 | 136 |
| 101 | SVM | 256 | 256 | 166 |
| 101 | RF | 256 | 256 | 232 |
| 101 | GNB | 256 | 256 | 5 |
| 101 | MLP | 256 | 215 | 36 |
| 101 | KNN_full | 384 | 384 | 107 |
| 105 | LR | 256 | 209 | 58 |
| 105 | SVM | 256 | 256 | 251 |
| 105 | RF | 256 | 256 | 19 |
| 105 | GNB | 256 | 256 | 160 |
| 105 | MLP | 256 | 201 | 143 |
| 105 | KNN_full | 384 | 384 | 272 |
| threeclass | LR | 256 | 200 | 165 |
| threeclass | SVM | 256 | 256 | 254 |
| threeclass | RF | 256 | 256 | 71 |
| threeclass | GNB | 256 | 256 | 186 |
| threeclass | MLP | 256 | 200 | 191 |
| threeclass | KNN_full | 384 | 384 | 36 |
