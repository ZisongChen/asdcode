"""Render the three-panel F5 ROC plot from run.py outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc as area, roc_auc_score, roc_curve

STEM = "roc_F5_2740_B2255_three_panels"


def exact_macro_roc(y, score):
    curves = [roc_curve((y == c).astype(int), score[:, c], drop_intermediate=False)[:2] for c in range(3)]
    grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    boundaries = []
    for fpr, tpr in curves:
        values = []
        for x in grid:
            same = np.flatnonzero(fpr == x)
            if len(same):
                values.append([tpr[same[0]], tpr[same[-1]]])
            else:
                right = np.searchsorted(fpr, x)
                left = right-1
                value = tpr[left]+(tpr[right]-tpr[left])*(x-fpr[left])/(fpr[right]-fpr[left])
                values.append([value, value])
        boundaries.append(values)
    x, ymacro = np.repeat(grid, 2), np.mean(boundaries, axis=0).ravel()
    expected = np.mean([area(fpr, tpr) for fpr, tpr in curves])
    np.testing.assert_allclose(area(x, ymacro), expected, atol=1e-12)
    return x, ymacro, float(expected), curves


def format_axes(ax, title):
    ax.plot([0, 1], [0, 1], color='#ADB5BD', linestyle=':', linewidth=1, zorder=0)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.04), xlabel='False positive rate', ylabel='True positive rate', title=title)
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.grid(color='#E7EAED', linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    OUT = parser.parse_args().out
    ref = pd.read_csv(OUT/"predictions.csv", float_precision="round_trip").query("fold == 5")
    y = ref.truth.to_numpy()
    curves = []
    for group, task in [(0, "101"), (2, "105")]:
        branch = []
        for model in ("XGB", "KNN", "cascade"):
            x, t, _ = roc_curve(y == group, ref[task+"_"+model], drop_intermediate=False)
            branch.append((x,t,area(x,t)))
        curves.append(branch)
    left, middle = curves
    cols = ["mild", "moderate", "severe"]
    joint = ref[cols].to_numpy()
    direct = ref[["direct_"+c for c in cols]].to_numpy()
    right = [exact_macro_roc(y, p)[:3] for p in (direct, joint)]
    for p, line in zip((direct, joint), right):
        np.testing.assert_allclose(line[2], roc_auc_score(y, p, multi_class="ovr", average="macro"))

    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlepad": 11})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    titles = ["(a) Mild vs. Non-mild", "(b) Severe vs. Non-severe", "(c) Cascaded Three-class"]
    styles = [("#0072B2", "-"), ("#008968", "--"), ("#D55E00", "-")]
    audit = []
    for i, (ax, curves) in enumerate(zip(axes, [left, middle, right])):
        format_axes(ax, titles[i])
        ax.set_aspect("equal", adjustable="box")
        names = (["Base XGBoost", f"Selected-feature KNN ({5 + 2*i} features)", "XGBoost + Meta + KNN"]
                 if i < 2 else ["Direct three-class XGBoost", "Final XGBoost + Meta + KNN cascade"])
        metric = "AUC" if i < 2 else "Macro OvR AUC"
        for (fpr, tpr, value), name, (color, style) in zip(curves, names, styles if i < 2 else styles[::2]):
            ax.plot(fpr, tpr, color=color, linestyle=style, lw=2.2, label=f"{name}\n{metric} = {value:.4f}",
                    zorder=4 if style == "--" else 3)
            audit.append(dict(panel=titles[i], model=name, auc=value))
        ax.legend(loc="lower right", fontsize=8.5, framealpha=.96, edgecolor="#DFE3E7",
                  borderpad=.7, labelspacing=.65)
    for extension, dpi in [(".pdf", 300), (".png", 300), ("_preview.png", 100)]:
        fig.savefig(OUT / (STEM + extension), dpi=dpi, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    table = pd.DataFrame(audit)
    table.to_csv(OUT / "aucs.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
