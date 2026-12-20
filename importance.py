"""Within-fold raw-feature permutations of fixed branches and final scores."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from engine import predict_package, auc_rows
from run import load

SEED = 20261103
BATCH = 50

def active_features(package):
    columns = package['input_feature_ids']
    stage = package['stage']
    trees = stage['pair'][0].get_booster().trees_to_dataframe()
    xgb = {columns[int(feature[1:])] for feature in trees.Feature if feature != 'Leaf'}
    usable = stage['pair'][1]['usable'].usable_
    knn = {columns[int(stage['ki'][index])] for index in usable}
    return xgb, knn, xgb | knn


def macro_auc_rows(y3, a, b):
    return (auc_rows((y3 == 0).astype(int), a)
            + auc_rows((y3 == 1).astype(int), (1-a)*(1-b))
            + auc_rows((y3 == 2).astype(int), (1-a)*b))/3


def permuted_batch(X, feature_index, orders):
    result = np.broadcast_to(X, (len(orders), *X.shape)).copy()
    result[:, :, feature_index] = X[orders, feature_index]
    return result.reshape(-1, X.shape[1])


def domain(fid):
    return {2: 'Blood', 3: 'Hair', 4: 'Food', 5: 'Urine'}[fid//1000]



def evaluate(y, a, b):
    scores = np.column_stack([auc_rows(y == 0, a), auc_rows(y == 2, b), macro_auc_rows(y, a, b)])
    for i in {0, len(scores) - 1}:
        tri = np.column_stack([a[i], (1-a[i])*(1-b[i]), (1-a[i])*b[i]])
        np.testing.assert_allclose(scores[i, 2], roc_auc_score(y, tri, multi_class="ovr", average="macro"))
    return scores


def permute(model, x, index, orders):
    REPEATS = len(orders)
    scores = []
    for start in range(0, REPEATS, BATCH):
        batch = permuted_batch(x, index, orders[start:start+BATCH])
        scores.append(predict_package(model, batch)[0].reshape(-1, len(x)))
    result = np.vstack(scores)
    for rep in [0, REPEATS-1]:
        single = x.copy()
        single[:, index] = x[orders[rep], index]
        np.testing.assert_allclose(predict_package(model, single)[0], result[rep], atol=1e-12)
    return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--label", default="true_label")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--repeats", type=int, default=1000)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two permutations required")
    X, columns, _, strata, folds = load(args.data, args.label)
    ref = pd.read_csv(args.out/"predictions.csv", float_precision="round_trip")
    np.testing.assert_array_equal(ref.truth, strata)
    np.testing.assert_array_equal(ref.fold, folds)
    records = []
    for f in range(1,6):
        mask = folds == f
        x, y = X[mask], strata[mask]
        models, used, base = {}, {}, {}
        for label in (101,105):
            with (args.out/f"{label}_F{f}.pkl").open("rb") as stream:
                model = pickle.load(stream)
            assert model["input_feature_ids"] == columns
            models[label] = model
            used[label] = active_features(model)[2]
            base[label] = predict_package(model, x)[0]
            np.testing.assert_allclose(base[label], ref.loc[mask, f"{label}_cascade"])
        baseline = evaluate(y, base[101][None,:], base[105][None,:])[0]
        for fid in sorted(used[101] | used[105]):
            pred = {}
            for label in models:
                if fid not in used[label]:
                    pred[label] = np.tile(base[label], (args.repeats,1))
                    continue
                seed = [SEED,fid] if f == 5 else [SEED,label,f,fid]
                rng = np.random.default_rng(np.random.SeedSequence(seed))
                orders = np.stack([rng.permutation(len(y)) for _ in range(args.repeats)])
                pred[label] = permute(models[label], x, columns.index(fid), orders)
            drops = 100*(baseline - evaluate(y, pred[101], pred[105]))
            for j, label in enumerate((101,105,"final")):
                if label == "final" and f < 5:
                    continue
                if label != "final" and fid not in used[label]:
                    continue
                records.append(dict(task=str(label), fold=f, feature=fid, domain=domain(fid),
                                    mean_pp=drops[:,j].mean(), sd_pp=drops[:,j].std(ddof=1)))
        print("Completed permutations", f, flush=True)
    df = pd.DataFrame(records)
    df.to_csv(args.out/"importance.csv", index=False)
    dev = df[df.fold < 5].pivot(index=["task","feature"], columns="fold", values="mean_pp").fillna(0)
    ranked = dev.assign(mean_pp=dev.mean(axis=1), sd_pp=dev.std(axis=1), positive=(dev>1e-10).sum(axis=1))
    ranked.reset_index().sort_values(["task","mean_pp","feature"], ascending=[True,False,True]).to_csv(
        args.out/"consistency.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
