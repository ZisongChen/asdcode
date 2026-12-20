"""Three-estimator switch with query-exclusive leaf-rate cross-fitting."""

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import warnings
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier


class TrainingUsableColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        if np.isinf(X).any():
            raise ValueError('Infinite predictors are not supported.')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(X, axis=0)
        filled = np.where(np.isnan(X), np.where(np.isnan(median), 0., median), X)
        self.usable_ = np.flatnonzero(np.isfinite(X).any(axis=0) & (filled.std(axis=0) > 1e-12))
        self.n_features_in_ = X.shape[1]
        if not len(self.usable_):
            raise ValueError('No training-observed variable predictors.')
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Input feature order/count changed.')
        return X[:, self.usable_]



def fit(name, cfg, X, y):
    if name == "XGB":
        return XGBClassifier(**cfg["params"]).fit(X, y)
    classifiers = dict(LR=LogisticRegression, SVM=SVC, MLP=MLPClassifier,
                       GNB=GaussianNB, RF=RandomForestClassifier, KNN_full=KNeighborsClassifier)
    scalers = dict(standard=StandardScaler(), robust=RobustScaler(), minmax=MinMaxScaler(),
                   quantile_uniform=QuantileTransformer(n_quantiles=20, output_distribution="uniform",
                                                        random_state=1234), none="passthrough")
    model = Pipeline([("usable", TrainingUsableColumns()), ("imputer", SimpleImputer(strategy="median")),
                      ("scaler", scalers[cfg["scaler"]]), ("model", classifiers[name](**cfg["params"]))])
    return model.fit(X, y)



TARGETS = ['xgb_wrong', 'switch_good', 'gain_good', 'gain_big']
FEATURE_NAMES = ['p_xgb', 'p_knn', 'difference', 'absolute_difference', 'average',
                 'xgb_margin', 'knn_margin', 'neighbor_mean_distance',
                 'neighbor_min_distance', 'neighbor_agreement', 'leaf_wrong_mean',
                 'leaf_wrong_max', 'leaf_rescue_mean', 'leaf_rescue_max', 'leaf_log_count_mean']


def base_pair(X, y, rows, xcfg, kcfg, ki):
    return (fit('XGB', xcfg, X[rows], y[rows]),
            fit('KNN_full', kcfg, X[rows][:, ki], y[rows]))


def base_features(pair, Xquery, ki, training_y):
    xgb, knn = pair
    px = xgb.predict_proba(Xquery)[:, 1]
    pk = knn.predict_proba(Xquery[:, ki])[:, 1]
    transformed = knn[:-1].transform(Xquery[:, ki])
    distances, indices = knn['model'].kneighbors(transformed)
    positive_fraction = np.mean(training_y[indices], axis=1)
    diagnostic = np.column_stack([distances.mean(axis=1), distances.min(axis=1),
                                  np.maximum(positive_fraction, 1-positive_fraction)])
    difference = px-pk
    features = np.column_stack([px, pk, difference, np.abs(difference), .5*(px+pk),
                               np.abs(px-.5), np.abs(pk-.5), diagnostic])
    return px, pk, features


def outcomes(y, px, pk):
    wrong = ((px >= .5) != y).astype(int)
    return dict(xgb_wrong=wrong, switch_good=(wrong & ((pk >= .5) == y)).astype(int),
                gain_good=(np.abs(y-pk) < np.abs(y-px)).astype(int),
                gain_big=((np.abs(y-px)-np.abs(y-pk)) > .05).astype(int))


def make_leaf_lookup(xgb, Xreference, wrong, rescue):
    leaves = np.asarray(xgb.apply(Xreference)).reshape(len(Xreference), -1).astype(int)
    global_rates = (float(np.mean(wrong)), float(np.mean(rescue)))
    lookup = []
    for tree in range(leaves.shape[1]):
        table = {}
        for node in np.unique(leaves[:, tree]):
            mask = leaves[:, tree] == node
            count = int(mask.sum())
            rates = (float(wrong[mask].mean()), float(rescue[mask].mean())) if count >= 3 else global_rates
            table[int(node)] = (*rates, float(np.log1p(count)))
        lookup.append(table)
    return dict(trees=lookup, fallback=(*global_rates, 0.0))


def lookup_leaf_features(xgb, Xquery, lookup):
    leaves = np.asarray(xgb.apply(Xquery)).reshape(len(Xquery), -1).astype(int)
    if leaves.shape[1] != len(lookup['trees']):
        raise ValueError('Leaf lookup must belong to this fitted tree ensemble.')
    values = np.asarray([[lookup['trees'][tree].get(int(node), lookup['fallback'])
                          for tree, node in enumerate(row)] for row in leaves])
    return np.column_stack([values[:, :, 0].mean(axis=1), values[:, :, 0].max(axis=1),
                            values[:, :, 1].mean(axis=1), values[:, :, 1].max(axis=1),
                            values[:, :, 2].mean(axis=1)])


def splits(rows, strata, n_splits, seed):
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(rows[a], rows[b]) for a, b in splitter.split(rows, strata[rows])]


def oof_pair(X, y, strata, rows, xcfg, kcfg, ki, seed):
    px, pk = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for train, query in splits(rows, strata, 3, seed):
        pair = base_pair(X, y, train, xcfg, kcfg, ki)
        px[query], pk[query], _ = base_features(pair, X[query], ki, y[train])
    assert np.isfinite(px[rows]).all() and np.isfinite(pk[rows]).all()
    return px[rows], pk[rows]


def stage_bundle(X, y, strata, train, query, xcfg, kcfg, ki, seed, inner=3):
    """Every meta training row is excluded from ALL fits producing its inputs."""
    train, query, ki = np.asarray(train), np.asarray(query), np.asarray(ki)
    assert not set(train) & set(query)
    features = np.full((len(X), len(FEATURE_NAMES)), np.nan)
    px, pk = np.full(len(X), np.nan), np.full(len(X), np.nan)
    audit = []
    for i, (reference, heldout) in enumerate(splits(train, strata, inner, seed)):
        assert not set(reference) & (set(heldout) | set(query))
        pair = base_pair(X, y, reference, xcfg, kcfg, ki)
        a, b, scalar = base_features(pair, X[heldout], ki, y[reference])
        reference_px, reference_pk = oof_pair(X, y, strata, reference, xcfg, kcfg, ki, seed+100+i)
        reference_outcome = outcomes(y[reference], reference_px, reference_pk)
        lookup = make_leaf_lookup(pair[0], X[reference], reference_outcome['xgb_wrong'], reference_outcome['switch_good'])
        features[heldout] = np.column_stack([scalar, lookup_leaf_features(pair[0], X[heldout], lookup)])
        px[heldout], pk[heldout] = a, b
        audit.append(dict(reference_rows=reference.tolist(), meta_query_rows=heldout.tolist(),
                          excluded_outer_query=query.tolist(), reference_targets='3-fold OOF within reference only'))
    pair = base_pair(X, y, train, xcfg, kcfg, ki)
    train_outcome = outcomes(y[train], px[train], pk[train])
    lookup = make_leaf_lookup(pair[0], X[train], train_outcome['xgb_wrong'], train_outcome['switch_good'])
    a, b, scalar = base_features(pair, X[query], ki, y[train])
    query_features = np.column_stack([scalar, lookup_leaf_features(pair[0], X[query], lookup)])
    assert np.isfinite(features[train]).all() and np.isfinite(query_features).all()
    return dict(train_features=features[train], targets=train_outcome,
                query_features=query_features, p_xgb=a, p_knn=b, pair=pair,
                lookup=lookup, training_y=y[train].copy(), ki=ki, train=train,
                query=query, audit=audit)


def auc_rows(y, scores):
    scores = np.atleast_2d(scores)
    positive = y == 1
    npos, nneg = int(positive.sum()), int((~positive).sum())
    if not npos or not nneg:
        raise ValueError('Both classes required.')
    ranks = rankdata(scores, method='average', axis=1)
    return (ranks[:, positive].sum(axis=1)-npos*(npos+1)/2)/(npos*nneg)


def predict_package(package, Xquery):
    stage = package['stage']
    px, pk, scalar = base_features(stage['pair'], Xquery, stage['ki'], stage['training_y'])
    leaf = lookup_leaf_features(stage['pair'][0], Xquery, stage['lookup'])
    inputs = np.column_stack([scalar, leaf])[:, :package['dimensions']]
    gate = package['meta'].predict_proba(inputs)[:, 1] >= package['gate_threshold']
    return np.where(gate, pk, px), gate, px, pk


def mild_first(a, b, threshold_a, threshold_b):
    # Native three-class order: mild, moderate, severe. Scores are hierarchical,
    # not calibrated joint probabilities or the hard cascade decision itself.
    score = np.column_stack([a, (1-a)*(1-b), (1-a)*b])
    prediction = np.where(a >= threshold_a, 0, np.where(b >= threshold_b, 2, 1))
    return score, prediction
