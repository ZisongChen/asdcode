# ASD severity classification: fixed configuration replay

This research code reproduces the **2740 mild / B2255 severe** experiment.
It trains new models from an investigator-supplied matrix. No participant data,
fitted models, private paths or individual predictions are distributed.

This release replays fixed settings, not the original adaptive searches.

## Quick start with synthetic data

The [training CSV](examples/synthetic.csv) and [observations CSV](examples/synthetic_observations.csv)
are entirely synthetic and aligned by row. Values are arbitrary, not clinical
measurements. These files test the software, not the study results.
The demo uses only the 12 required predictor IDs, so full-input baselines
also see only those 12 columns. Five equal folds of 11 rows give the largest
baseline KNN exactly 33 training rows in each development round.

From the repository root, using the versions in requirements.txt:

```sh
python -m pip install -r requirements.txt
python run.py examples/synthetic.csv --out outputs/toy
python roc.py --out outputs/toy
python importance.py examples/synthetic.csv --out outputs/toy --repeats 10
python observations.py examples/synthetic_observations.csv --out outputs/toy
```

The two CSVs are ready to use. To regenerate them from seed 1234, run
`python examples/generate.py`. This overwrites only the two example CSVs.
Blank cells are intentional. The smoke test uses 10 permutations for speed.

## Run with study data

Tested with Python 3.10.7. In an isolated environment, from this directory:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py /private/reproduction_input.csv
python roc.py
python importance.py /private/reproduction_input.csv
python observations.py /private/original_observations.csv
```

Tests use synthetic data. The last two commands are optional and run in order.
Pass the same `--out DIRECTORY` to each command to change the default
`outputs/`. Use separate directories for different runs. **Keep outputs
private:** predictions and pickles contain participant-level information,
including KNN reference vectors. Only load pickles created by you.

### Model input

CSV or XLSX, one row per participant, one numeric column per biomarker,
headers 2000 through 5999, in the original order (see column_dict.txt).
Use true_label or specify `--label label` for both run.py and importance.py.
Codes: 101 mild, 102-104 moderate, 105 severe. Empty values and 88888888
are missing. All-empty columns are excluded. Input must contain both fixed
KNN panels. If row_index0 exists, rows are sorted by it.

Supply the original integer fold column (1-5) to reproduce the study.
Without it, a stratified five-way partition is generated on the collapsed
labels (0 for moderate, 101 and 105 unchanged), seed 1234. Each fold must
contain all three groups. Reproduction requires the same row order,
feature order, historical upstream processing and folds, not just the seed.
The reference matrix has 107 rows and 315 model columns.

### Fixed parameters

See the [conventional baseline tables](docs/baselines.md), their
[LaTeX source](docs/baselines.tex) and the [XGBoost, selected KNN and
Meta search spaces](docs/search-spaces.md) for the search ranges and budgets.

[parameters.json](parameters.json) is the machine-readable source for both
branches, all 19 additional baseline configurations and the four auxiliary
coverage models. Estimator defaults inherited from the pinned packages
apply where not specified.

| Setting | Mild (101) | Severe (105) |
|---|---|---|
| XGB configuration | 2740 | B2255 |
| Depth / trees / seed | 2 / 3 / 7 | 2 / 3 / 2024 |
| Learning rate / subsample / column fraction | 0.7 / 0.8 / 1 | 0.65 / 0.6 / 0.3 |
| Gamma / min child weight | 0.5 / 4 | 0 / 1 |
| L1 / L2 / positive weight / max delta | 1 / 0.5 / 3 / 2 | 0 / 0.1 / 2 / 1 |
| KNN raw IDs in order | 5023, 2063, 3043, 4021, 5017 | 3023, 5041, 3020, 5019, 3015, 4020, 5029 |
| Neighbors / metric / weights | 3 / Euclidean / distance | 2 / Manhattan / uniform |
| Logistic Meta target / C | gain_good / 1 | switch_good / 0.05 |
| Switch to KNN at or above | 0.48 | 0.14 |
| Positive branch score at or above | 0.425 | 0.659 |

XGB uses native missing-value handling. Selected KNN uses only the listed
raw values, with training-only usable-column filtering, median imputation
and standard scaling. No leaf codes enter its distance. Standalone XGB
uses 0.5; selected KNN and the corrected branch use the branch cutoff.

## Evaluation and interpretation

- Each development fold F1-F4 is predicted from the other three. The final
  fit uses all 86 development rows for F5 (21 rows). Development means
  weight the four validation folds equally. No seed ensemble.
- [engine.py](engine.py) regenerates out-of-fold Meta inputs inside each
  training partition (three inner folds for development; four for the
  final fit; seed 1234 + branch label + outer fold). The 15 standardized
  inputs are two probabilities, signed and absolute differences, mean,
  two margins from 0.5, mean/minimum neighbor distances, neighbor agreement,
  mean/max leaf error and rescue rates, and mean log(1 + leaf count).
  Reference error rates use further three-fold cross-fitting. Leaves
  with fewer than three reference rows use the reference-wide rates.
- Mild Meta targets strictly smaller absolute KNN probability error.
  Severe Meta targets incorrect XGB and correct KNN classifications
  (both using 0.5 for target generation). The gate chooses one score,
  never an average. The final decision checks mild first, then severe,
  otherwise moderate. For branch scores a and b, macro OvR AUC uses
  [a, (1-a)(1-b), (1-a)b] in mild/moderate/severe order, not hard labels.
- Full-input LR, SVM, RF, GNB, MLP and KNN use their development-selected
  configurations and binary cutoffs. Direct three-class models use argmax.
  Domain comparisons refit each branch XGB on one domain at a time.
  Use `--core` to omit domain and non-XGB baseline comparisons.
- Outputs include folds.csv, summary.csv, predictions.csv and fixed branch
  packages. splits.csv records split features by configuration and held-out
  fold. coverage.csv keeps features used in at least two development fits
  of one configuration. The six-configuration union was targeted to recover
  known KNN inputs (12 of 20 stable features). It is **not** independent
  feature discovery. Auxiliary models never participate in prediction.
- roc.py exports the three-panel PNG/PDF. importance.py shuffles each raw
  feature within a fold 1,000 times (seed 20261103, configurable count via
  --repeats), recomputing the switch. importance.csv gives percentage-point
  AUC drops and SD over permutations. consistency.csv averages F1-F4
  drops with absent features set to zero and reports between-fold SD.
- observations.py requires a separate CSV of original measurements in
  the same participant order, with feature_XXXX columns and asd_severity_code
  (Mild ASD, Moderate ASD, Severe ASD). Verify row alignment before use.
  The original urinary values differ from historical model inputs.
  The figure uses four-fold top-five rankings, available values without
  imputation and Kruskal-Wallis tests. Two-feature tree paths use complete
  cases, two-sided Fisher and exact Fisher-Freeman-Halton tests. BH adjustment
  is separate for all valid single-feature tests and all distinct path/task
  tests. These comparisons include training subjects and do not correct
  for adaptive model selection.

Reference F5 AUC checks: mild 0.8971, severe 0.8636, cascade macro 0.8087,
direct XGB macro 0.6867. Binary recall/F1 are positive-class metrics;
three-class recall/F1 are macro averages.
