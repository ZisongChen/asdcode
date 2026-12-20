"""Fixed-configuration reproduction. All outputs stay local."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from engine import (fit, stage_bundle, make_pipeline, StandardScaler,
                    LogisticRegression, mild_first, predict_package)

CONFIG = json.loads(Path(__file__).with_name("parameters.json").read_text())


def load(path, label):
    df = (pd.read_excel(path) if path.suffix.lower() == ".xlsx"
          else pd.read_csv(path, float_precision="round_trip"))
    df.columns = df.columns.map(str)
    if "row_index0" in df:
        df = df.sort_values("row_index0")
    labels = df[label].to_numpy()
    if not np.isin(labels, [101,102,103,104,105]).all():
        raise ValueError("Expected labels 101 through 105")
    strata = np.where(labels == 101, 0, np.where(labels == 105, 2, 1))
    names = [s for s in df if s.isdigit() and 2000 <= int(s) < 6000 and s != label]
    matrix = df[names].astype(float).replace(88888888, np.nan).dropna(axis=1, how="all")
    columns = list(map(int, matrix.columns))
    if len(set(columns)) != len(columns) or np.isinf(matrix.to_numpy()).any():
        raise ValueError("Duplicate feature IDs or infinite values")
    if "fold" in df:
        if not df.fold.isin(range(1, 6)).all():
            raise ValueError("Expected folds 1 through 5")
        folds = df.fold.to_numpy(int)
    else:
        folds = np.zeros(len(labels), int)
        cv = StratifiedKFold(5, shuffle=True, random_state=1234)
        for f, (_, va) in enumerate(cv.split(matrix, np.where(strata == 1, 0, labels)), 1):
            folds[va] = f
    if any(len(np.unique(strata[folds == f])) != 3 for f in range(1, 6)):
        raise ValueError("Each fold must contain all three groups")
    return matrix.to_numpy(), columns, labels, strata, folds


def train_branch(X, columns, y, strata, train, query, task, f):
    cfg = CONFIG["branches"][task]
    gate = cfg["meta"]
    ki = [columns.index(c) for c in cfg["feature_ids"]]
    s = stage_bundle(X, y, strata, train, query, {"params": cfg["xgb"]}, cfg["knn"],
                     ki, seed=1234 + int(task) + f, inner=4 if f == 5 else 3)
    meta = make_pipeline(StandardScaler(), LogisticRegression(**gate["params"]))
    meta.fit(s["train_features"][:, :gate["dimensions"]], s["targets"][gate["target"]])
    return dict(stage={k:s[k] for k in ("pair","lookup","training_y","ki")},
                meta=meta, dimensions=gate["dimensions"], gate_threshold=gate["switch_threshold"],
                threshold=cfg["cutoff"], input_feature_ids=columns)


def run(X, columns, labels, strata, folds, out, baselines=True):
    out.mkdir(parents=True, exist_ok=True)
    results, predictions, splits = [], [], []
    for f in range(1, 6):
        tr = np.flatnonzero((folds < 5) & (folds != f))
        va = np.flatnonzero(folds == f)
        scores = {}
        pred = pd.DataFrame(dict(row=va, fold=f, truth=strata[va]))

        def record(task, model, truth, score, decision):
            multi = task == "threeclass"
            avg = "macro" if multi else "binary"
            results.append(dict(task=task, model=model, fold=f,
                auc=roc_auc_score(truth, score, multi_class="ovr", average="macro"),
                accuracy=accuracy_score(truth, decision),
                recall=recall_score(truth, decision, average=avg, zero_division=0),
                f1=f1_score(truth, decision, average=avg, zero_division=0)))

        def trace(key, model):
            for feature in model.get_booster().get_score():
                splits.append(dict(config=key, fold=f, feature=columns[int(feature[1:])]))

        for task, cfg in CONFIG["branches"].items():
            y = (labels == int(task)).astype(int)
            pkg = train_branch(X, columns, y, strata, tr, va, task, f)
            with (out / f"{task}_F{f}.pkl").open("wb") as stream:
                pickle.dump(pkg, stream)
            score, gate, px, pk = predict_package(pkg, X[va])
            scores[task] = score
            pred[task+"_switch"] = gate
            trace(task+":"+cfg["id"], pkg["stage"]["pair"][0])
            for name, p, threshold in [("XGB", px, .5), ("KNN", pk, cfg["cutoff"]),
                                       ("cascade", score, cfg["cutoff"])]:
                pred[task+"_"+name] = p
                record(task, name, y[va], p, p >= threshold)
            if baselines:
                for domain, name in enumerate(["Blood","Hair","Food","Urine"], 2):
                    sub = X[:, np.asarray(columns)//1000 == domain]
                    if sub.shape[1]:
                        m = XGBClassifier(**cfg["xgb"]).fit(sub[tr], y[tr])
                        p = m.predict_proba(sub[va])[:, 1]
                        record(task, "XGB_"+name, y[va], p, p >= .5)
        tri, decision = mild_first(scores["101"], scores["105"],
                                   *(CONFIG["branches"][t]["cutoff"] for t in ("101","105")))
        record("threeclass", "cascade", strata[va], tri, decision)
        pred["decision"] = decision
        pred[["mild","moderate","severe"]] = tri
        if f < 5:
            for key, cfg in CONFIG["coverage_only"].items():
                params = cfg.copy()
                y = (labels[tr] == int(key.split(":")[0])).astype(int)
                weights = compute_sample_weight("balanced", y) if params.pop("sample_weight_mode") == "balanced" else None
                trace(key, XGBClassifier(**params).fit(X[tr], y, sample_weight=weights))
        for task, models in CONFIG["baselines"].items():
            multi = task == "threeclass"
            y = strata if multi else (labels == int(task)).astype(int)
            for name, cfg in models.items():
                if not baselines and not (multi and name == "XGB"):
                    continue
                clf = fit(name, cfg, X[tr], y[tr])
                p = clf.predict_proba(X[va])
                if multi and name == "XGB":
                    pred[["direct_mild","direct_moderate","direct_severe"]] = p
                if not multi:
                    p = p[:, 1]
                record(task, name, y[va], p, p.argmax(axis=1) if multi else p >= cfg["cutoff"])
        predictions.append(pred)
        print("Completed fold", f, flush=True)
    df = pd.DataFrame(results)
    df.to_csv(out/"folds.csv", index=False)
    mean = df[df.fold < 5].drop(columns="fold").groupby(["task","model"], as_index=False).mean()
    summary = pd.concat([mean.assign(scope="F1-F4 mean"), df[df.fold == 5].drop(columns="fold").assign(scope="F5")])
    summary.to_csv(out/"summary.csv", index=False)
    pd.concat(predictions).sort_values("row").to_csv(out/"predictions.csv", index=False)
    trace_df = pd.DataFrame(splits)
    trace_df.to_csv(out/"splits.csv", index=False)
    stable = trace_df[trace_df.fold < 5].groupby(["config","feature"]).fold.nunique()
    stable[stable >= 2].to_csv(out/"coverage.csv")
    print(summary[summary.scope == "F5"].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--label", default="true_label")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--core", action="store_true", help="Skip extra baseline and domain fits")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(*load(args.data, args.label), args.out, not args.core)
