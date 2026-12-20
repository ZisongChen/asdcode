"""Optional observed-only comparisons on the full cohort, not validation."""
import argparse
from functools import lru_cache
import json
from math import comb, prod
from pathlib import Path
import pickle
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kruskal
from statsmodels.stats.multitest import multipletests

GROUPS = ["Mild ASD", "Moderate ASD", "Severe ASD"]
WIDTH_CM, HEIGHT_CM = 17.5, 22.
NAMES = {3043:"Zn/Cu ratio", 2063:"Albumin/globulin ratio", 5023:"Citric acid",
         5017:"Dehydroascorbic acid", 4021:"Celery-specific IgG", 5041:"Uracil",
         3023:"Zinc", 5029:"4-Aminophenol 3TMS", 3020:"Sodium", 5019:"Cytosine"}


def fisher_freeman_halton(member_counts, group_totals):
    """Exact two-sided test for a 2x3 table with fixed margins."""
    member_counts = tuple(int(value) for value in member_counts)
    group_totals = tuple(int(value) for value in group_totals)
    total_members = sum(member_counts)
    total_samples = sum(group_totals)
    if total_members == 0 or total_members == total_samples:
        return 1.0

    denominator = comb(total_samples, total_members)
    observed_numerator = prod(
        comb(size, count) for size, count in zip(group_totals, member_counts)
    )
    probability_numerator_sum = 0
    n0, n1, n2 = group_totals
    for x0 in range(max(0, total_members - n1 - n2), min(n0, total_members) + 1):
        remaining = total_members - x0
        for x1 in range(max(0, remaining - n2), min(n1, remaining) + 1):
            x2 = remaining - x1
            if not 0 <= x2 <= n2:
                continue
            numerator = comb(n0, x0) * comb(n1, x1) * comb(n2, x2)
            if numerator <= observed_numerator:
                probability_numerator_sum += numerator
    return min(1.0, probability_numerator_sum / denominator)


def evaluate_conditions(X, column_index, conditions, complete_only):
    hit = np.ones(len(X), dtype=bool)
    eligible = np.ones(len(X), dtype=bool)
    for condition in conditions:
        values = np.asarray(X[:, column_index[condition['feature_id']]], dtype=np.float32)
        finite = np.isfinite(values)
        matches = values < np.float32(condition['threshold']) if condition['branch'] == 'lt' else values >= np.float32(condition['threshold'])
        matches = np.where(finite, matches, condition['missing_match'])
        hit &= matches
        if complete_only:
            eligible &= finite
    return hit, eligible


@lru_cache(maxsize=None)
def exact_three(counts, totals):
    return float(fisher_freeman_halton(counts, totals))


def rule_test_rows(labels, hit, eligible):
    yy, active = labels[eligible], hit[eligible]
    masks = [yy == label for label in [101, 0, 105]]
    totals = tuple(int(mask.sum()) for mask in masks)
    counts = tuple(int((active & mask).sum()) for mask in masks)
    common = dict(n_eligible=len(yy), n_active=int(active.sum()), n_inactive=int((~active).sum()))
    for name, total, count in zip(['mild', 'moderate', 'severe'], totals, counts):
        common[name + '_n'] = total
        common[name + '_active'] = count
        common[name + '_active_rate'] = count / total if total else np.nan
    output = []
    for task, positive in [('mild_vs_rest', 101), ('severe_vs_rest', 105)]:
        pos = yy == positive
        valid = int(pos.sum()) > 0 and int((~pos).sum()) > 0
        a, b = int((active & pos).sum()), int((~active & pos).sum())
        c, d = int((active & ~pos).sum()), int((~active & ~pos).sum())
        test = fisher_exact([[a, b], [c, d]], alternative='two-sided') if valid else None
        output.append(dict(**common, task=task, valid=valid, p=float(test.pvalue) if valid else np.nan,
                           odds_ratio=float(test.statistic) if valid else np.nan,
                           risk_difference=a/(a+b)-c/(c+d) if valid else np.nan,
                           small_sample_warning=min(a+b, c+d) < 5,
                           status='ok' if valid else 'missing_outcome_group'))
    valid = min(totals) > 0
    output.append(dict(**common, task='threeclass', valid=valid, p=exact_three(counts, totals) if valid else np.nan,
                       odds_ratio=np.nan, risk_difference=np.nan, small_sample_warning=min(totals) < 5,
                       status='ok' if valid else 'missing_severity_group'))
    return output



def draw_combined(data, records, out, stem):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
        'axes.titlesize':9, 'axes.titleweight':'bold', 'axes.labelsize':7.5,
        'xtick.labelsize':7.5, 'ytick.labelsize':7, 'pdf.fonttype':42})
    fig = plt.figure(figsize=(WIDTH_CM/2.54, HEIGHT_CM/2.54))
    outer = fig.add_gridspec(2, 1, left=.09, right=.985, bottom=.05, top=.90, hspace=.40)
    placements = [(0, 0, 2), (0, 2, 4), (0, 4, 6), (1, 1, 3), (1, 3, 5)]
    colors = ['#72B5DC', '#B6BAC1', '#DC858B']
    axes, headings, audit = [], [], []
    for block,(label, name) in enumerate([(101, 'Mild'), (105, 'Severe')]):
        grid = outer[block].subgridspec(2, 6, wspace=.95, hspace=.95)
        rows = [r for r in records if r['branch'] == label]
        for i,(r,(row,left,right)) in enumerate(zip(rows, placements)):
            ax = fig.add_subplot(grid[row, left:right])
            axes.append(ax)
            raw = data['feature_'+str(r['feature_id'])].to_numpy(float)
            groups = [raw[(data.asd_severity_code == g).to_numpy() & np.isfinite(raw)] for g in GROUPS]
            assert [len(v) for v in groups] == [r['groups'][g]['n'] for g in GROUPS]
            box = ax.boxplot(groups, positions=[1, 2, 3], widths=.53, whis=1.5,
                showfliers=False, patch_artist=True, medianprops={'color':'#424B55', 'linewidth':.9},
                boxprops={'edgecolor':'#A5ABB3', 'linewidth':.65},
                whiskerprops={'color':'#A5ABB3', 'linewidth':.65}, capprops={'color':'#A5ABB3', 'linewidth':.65})
            for j,(values,color,patch) in enumerate(zip(groups, colors, box['boxes']), 1):
                patch.set_facecolor(color)
                patch.set_alpha(.34)
                rng = np.random.default_rng(np.random.SeedSequence([20261103, r['feature_id'], j]))
                ax.scatter(j+rng.uniform(-.18, .18, len(values)), values, s=5, color=color,
                    alpha=.8, edgecolor='white', linewidth=.2, zorder=3)
            title = textwrap.fill(r['feature'], width=22, break_long_words=False, break_on_hyphens=False)
            ax.set_title(f'({chr(65+block*5+i)}) {title}\np = {r["overall"]["p"]:.3f}', pad=7)
            ax.set_xticks([1, 2, 3], [f'{g.removesuffix(" ASD")}\n(n={len(v)})' for g,v in zip(GROUPS, groups)])
            ax.set_xlim(.55, 3.45)
            ax.set_ylabel('Observed value', labelpad=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.tick_params(axis='x', length=0, pad=3)
            ax.tick_params(axis='y', length=2, pad=2)
            ax.grid(axis='y', linestyle=':', linewidth=.6, color='#DFE3E8')
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_linewidth(.6)
            assert sum(len(c.get_offsets()) for c in ax.collections) == r['n_valid']
            audit.append(dict(feature_id=r['feature_id'], branch=label, p=r['overall']['p'],
                              group_n=[len(v) for v in groups]))
        y = outer[block].get_position(fig).y1 + .08
        headings.append(fig.text(.5, y, name+' branch: five highest-ranked features',
            ha='center', va='top', fontsize=10.5, fontweight='bold'))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer) for ax in axes]
    for box in bounds:
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    for i,box in enumerate(bounds):
        assert not any(box.overlaps(other) for other in bounds[i+1:])
    for heading in headings:
        assert not any(heading.get_window_extent(renderer).overlaps(box) for box in bounds)
    fig.savefig(out/(stem+'.png'), dpi=450)
    fig.savefig(out/(stem+'.pdf'))
    plt.close(fig)
    return audit



def paths(node, columns, path=()):
    if "leaf" in node:
        if len({c["feature_id"] for c in path}) == 2:
            yield path
        return
    for child in node["children"]:
        condition = dict(feature_id=columns[int(node["split"][1:])],
                         branch="lt" if child["nodeid"] == node["yes"] else "ge",
                         threshold=float(np.float32(node["split_condition"])),
                         missing_match=child["nodeid"] == node["missing"])
        yield from paths(child, columns, path + (condition,))


def rules(data, out):
    y = data.asd_severity_code.map(dict(zip(GROUPS, [101,0,105]))).to_numpy()
    seen = {}
    for task in (101,105):
        for f in range(1,6):
            with (out/f"{task}_F{f}.pkl").open("rb") as stream:
                pkg = pickle.load(stream)
            cols = pkg["input_feature_ids"]
            matrix = data[[f"feature_{k}" for k in cols]].to_numpy(float)
            idx = {k:i for i,k in enumerate(cols)}
            trees = pkg["stage"]["pair"][0].get_booster().get_dump(dump_format="json")
            for tree in trees:
                for path in paths(json.loads(tree), cols):
                    key = " AND ".join(sorted(str(c["feature_id"]) +
                        (" < " if c["branch"]=="lt" else " >= ") + str(c["threshold"]) for c in path))
                    if key not in seen:
                        hit, valid = evaluate_conditions(matrix, idx, path, True)
                        seen[key] = ([], rule_test_rows(y, hit, valid))
                    seen[key][0].append(f"{task}:F{f}")
    tests = pd.DataFrame(dict(rule=k, sources="|".join(sources), **r)
                         for k,(sources,rows) in seen.items() for r in rows)
    if not tests.empty:
        valid = tests.p.notna()
        if valid.any():
            tests.loc[valid,"q"] = multipletests(tests.loc[valid,"p"],method="fdr_bh")[1]
    tests.to_csv(out/"rule_tests.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    data = pd.read_csv(args.observations, float_precision="round_trip").replace(88888888, np.nan)
    ref = pd.read_csv(args.out/"predictions.csv")
    np.testing.assert_array_equal(data.asd_severity_code, np.array(GROUPS)[ref.truth])
    rules(data, args.out)
    panel = pd.read_csv(args.out/"consistency.csv").groupby("task").head(5)
    rows = []
    for col in data.filter(regex=r"^feature_\d+$"):
        groups = [data.loc[data.asd_severity_code == g, col].dropna().to_numpy(float) for g in GROUPS]
        if all(len(g) for g in groups):
            p = 1. if np.ptp(np.concatenate(groups)) == 0 else kruskal(*groups).pvalue
            rows.append(dict(feature=int(col.split("_")[1]), p=p,
                             **{g:len(v) for g,v in zip(GROUPS,groups)}))
    stats = pd.DataFrame(rows).set_index("feature")
    stats["q"] = multipletests(stats.p,method="fdr_bh")[1]
    stats.to_csv(args.out/"observed_tests.csv")
    records = []
    for r in panel.itertuples():
        row = stats.loc[r.feature]
        records.append(dict(branch=r.task, feature=NAMES.get(r.feature, str(r.feature)),
                            feature_id=r.feature, overall=dict(p=row.p),
                            n_valid=int(row[GROUPS].sum()), groups={g:dict(n=int(row[g])) for g in GROUPS}))
    draw_combined(data, records, args.out, "top10_group_distributions_2740_B2255")


if __name__ == "__main__":
    main()
