#!/usr/bin/env python3
"""Read-only analysis of SVE per-example validation CSVs.

Requires: numpy. Optional: matplotlib for two figures.
No model loading or retraining. Assumes saved example rows are aligned
across evaluations (as produced by evaluate_sve_diversity.py).
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load_csv(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    needed = {'index', 'label', 'baseline_mi', 'diversity_mi',
              'baseline_correct_prob_avg', 'diversity_correct_prob_avg'}
    if not rows or not needed.issubset(rows[0]):
        raise ValueError(f'{path}: missing columns: {needed - set(rows[0] if rows else [])}')
    data = {}
    for k in needed:
        dtype = float if k.endswith('_mi') else int
        data[k] = np.array([dtype(r[k]) for r in rows])
    if not np.array_equal(data['index'], np.arange(len(rows))):
        raise ValueError(f'{path}: index is not 0..N-1 in order; do not compare unaligned rows')
    return data


def auc(scores, positive):
    positive = np.asarray(positive, dtype=bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    sorted_scores = np.asarray(scores)[order]
    # Average ranks for ties
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    ends = np.r_[starts[1:], len(scores)]
    rank = np.empty(len(scores), dtype=float)
    for s, e in zip(starts, ends):
        rank[order[s:e]] = (s + 1 + e) / 2
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fmt(x, digits=6):
    return f'{x:.{digits}f}' if np.isfinite(x) else 'n/a'


def analyze(path, name, rng, nboot):
    d = load_csv(path)
    b = d['baseline_mi']; v = d['diversity_mi']; diff = v - b
    bc = d['baseline_correct_prob_avg'].astype(bool)
    vc = d['diversity_correct_prob_avg'].astype(bool)
    n = len(b)
    groups = {
        'both correct': bc & vc,
        'both wrong': ~bc & ~vc,
        'baseline wrong -> variant correct': ~bc & vc,
        'baseline correct -> variant wrong': bc & ~vc,
    }
    table = []
    for g, mask in groups.items():
        ct = int(mask.sum())
        table.append({
            'group': g, 'n': ct, 'fraction': ct/n,
            'baseline_mi': float(b[mask].mean()) if ct else None,
            'variant_mi': float(v[mask].mean()) if ct else None,
            'delta_mi': float(diff[mask].mean()) if ct else None,
            'share_of_total_delta': float(diff[mask].sum()/diff.sum()) if abs(diff.sum()) > 1e-14 else None,
        })
    q = {z: {} for z in ('baseline', 'variant')}
    for name_, mi, correct in [('baseline',b,bc), ('variant',v,vc)]:
        q[name_]['correct_mean'] = float(mi[correct].mean())
        q[name_]['wrong_mean'] = float(mi[~correct].mean())
        q[name_]['correct_median'] = float(np.median(mi[correct]))
        q[name_]['wrong_median'] = float(np.median(mi[~correct]))
        q[name_]['mi_failure_auroc'] = auc(mi, ~correct)
        q[name_]['wrong_correct_mean_ratio'] = float(mi[~correct].mean()/mi[correct].mean()) if mi[correct].mean() else None
    # Same-label/same-index bootstrap, capturing sampling uncertainty only, NOT across training seeds.
    boot_mean = np.empty(nboot)
    boot_auc = np.empty(nboot)
    for i in range(nboot):
        idx = rng.integers(0, n, size=n)
        boot_mean[i] = (v[idx] - b[idx]).mean()
        boot_auc[i] = auc(v[idx], ~vc[idx]) - auc(b[idx], ~bc[idx])
    high = np.quantile(diff, .9)
    top = diff >= high
    return {
        'label': name, 'file': str(path), 'n': n,
        'mean_baseline_mi': float(b.mean()), 'mean_variant_mi': float(v.mean()),
        'mean_delta_mi': float(diff.mean()),
        'relative_mi_increase_percent': float((v.mean()/b.mean()-1)*100),
        'fraction_examples_higher_mi': float((diff > 0).mean()),
        'delta_mi_quantiles': {str(p): float(np.quantile(diff, p)) for p in [0, .1, .25, .5, .75, .9, 1]},
        'groups': table, 'quality': q,
        'top_10pct_delta_mi': {
            'threshold': float(high), 'n': int(top.sum()),
            'wrong_rate_baseline': float((~bc[top]).mean()),
            'wrong_rate_variant': float((~vc[top]).mean()),
            'share_total_mi_increase': float(diff[top].sum()/diff.sum()) if abs(diff.sum()) > 1e-14 else None,
        },
        'bootstrap_95pct_ci_delta_mi': [float(x) for x in np.quantile(boot_mean, [.025,.975])],
        'bootstrap_95pct_ci_delta_failure_auroc': [float(x) for x in np.quantile(boot_auc, [.025,.975])],
        'delta_failure_auroc': q['variant']['mi_failure_auroc'] - q['baseline']['mi_failure_auroc'],
    }, (b, v, bc, vc)


def markdown_report(results, nboot):
    lines = [
        '# SVE per-example validation analysis',
        '',
        'This analysis uses aligned validation examples and probability-averaged ensemble correctness. '
        'It does not measure member-level class disagreement because the CSVs do not contain member predictions.',
        '',
    ]
    for r in results:
        lines += [f"## {r['label']}", '',
                  f"Examples: **{r['n']}**; baseline MI **{r['mean_baseline_mi']:.6f}**, "
                  f"variant MI **{r['mean_variant_mi']:.6f}**, increase **{r['relative_mi_increase_percent']:.1f}%**.",
                  f"MI increased on **{r['fraction_examples_higher_mi']*100:.1f}%** of individual examples.", '',
                  '| Prediction transition | Count | Baseline MI | Variant MI | Mean ΔMI | Share of total ΔMI |',
                  '|---|---:|---:|---:|---:|---:|']
        for g in r['groups']:
            show = lambda x: 'n/a' if x is None else f'{x:.6f}'
            share = 'n/a' if g['share_of_total_delta'] is None else f"{100*g['share_of_total_delta']:.1f}%"
            lines.append(f"| {g['group']} | {g['n']} | {show(g['baseline_mi'])} | {show(g['variant_mi'])} | {show(g['delta_mi'])} | {share} |")
        lines += ['', '| Uncertainty separation | Baseline | Variant |', '|---|---:|---:|',
                  f"| Mean MI, correct predictions | {r['quality']['baseline']['correct_mean']:.6f} | {r['quality']['variant']['correct_mean']:.6f} |",
                  f"| Mean MI, wrong predictions | {r['quality']['baseline']['wrong_mean']:.6f} | {r['quality']['variant']['wrong_mean']:.6f} |",
                  f"| MI failure AUROC | {r['quality']['baseline']['mi_failure_auroc']:.5f} | {r['quality']['variant']['mi_failure_auroc']:.5f} |", '',
                  f"The top 10% of examples by ΔMI account for **{100*r['top_10pct_delta_mi']['share_total_mi_increase']:.1f}%** of the net MI change "
                  f"(this percentage can exceed 100% if other examples have negative changes). "
                  f"Their wrong-prediction rates are **{100*r['top_10pct_delta_mi']['wrong_rate_baseline']:.1f}%** "
                  f"(baseline) and **{100*r['top_10pct_delta_mi']['wrong_rate_variant']:.1f}%** (variant).", '',
                  f"Paired-example bootstrap ({nboot} resamples): 95% interval for mean ΔMI "
                  f"[{r['bootstrap_95pct_ci_delta_mi'][0]:.6f}, {r['bootstrap_95pct_ci_delta_mi'][1]:.6f}]; "
                  f"95% interval for Δ failure AUROC "
                  f"[{r['bootstrap_95pct_ci_delta_failure_auroc'][0]:.5f}, {r['bootstrap_95pct_ci_delta_failure_auroc'][1]:.5f}].", '',
                  'Intervals reflect **validation-example sampling only**; they do not capture training-run variability.', '',
                  ]
    lines += ['## Interpretation guidance', '',
              '- A large ΔMI on **both correct** examples supports the hypothesis that some added disagreement is not specifically concentrated on failures.',
              '- A large ΔMI on **both wrong** examples is not, by itself, evidence of disagreement among incorrect classes. Member logits or probabilities are required.',
              '- Similar AUROC despite larger MI suggests that the additional disagreement does not improve the relative ordering of correct and incorrect examples.',
              '- Changes in ensemble predictions should be read together with counts of improvements and regressions; mean accuracy can hide both.',
              '- This is exploratory, not a confirmatory statistical test, and these models are from a single seed.', '']
    return '\n'.join(lines)


def make_figures(data, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib unavailable; skipping plots')
        return
    for label, (b, v, bc, vc) in data.items():
        slug = label.replace(' ', '_').replace('=', '').replace('.', 'p')
        fig, ax = plt.subplots(figsize=(7, 4))
        values = [b[bc], b[~bc], v[vc], v[~vc]]
        ax.boxplot(values, showfliers=False, labels=['Baseline correct','Baseline wrong',f'{label} correct',f'{label} wrong'])
        ax.set_ylabel('MI (nats)')
        ax.set_title(f'MI distributions: {label}')
        fig.tight_layout(); fig.savefig(out/f'{slug}_mi_boxplot.png', dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.linspace(0, max(np.quantile(np.r_[b, v], .99), 1e-4), 55)
        ax.hist((v-b)[bc & vc], bins=50, alpha=.6, label='Both correct')
        ax.hist((v-b)[~bc & ~vc], bins=50, alpha=.6, label='Both wrong')
        ax.set_xlabel('Variant MI − baseline MI (nats)'); ax.set_ylabel('Examples')
        ax.set_title(f'Change in MI: {label}'); ax.legend()
        fig.tight_layout(); fig.savefig(out/f'{slug}_mi_change_hist.png', dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lambda01', default='evaluation/20k_lambda01_fullval/val_examples.csv')
    p.add_argument('--lambda1', default='evaluation/20k_lambda1_fullval/val_examples.csv')
    p.add_argument('--out', default='evaluation/sve_error_analysis')
    p.add_argument('--bootstrap', type=int, default=400)
    p.add_argument('--seed', type=int, default=123)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    d01 = load_csv(args.lambda01); d1 = load_csv(args.lambda1)
    if len(d01['index']) != len(d1['index']) or not np.array_equal(d01['label'], d1['label']):
        raise ValueError('λ=0.1 and λ=1.0 CSVs do not appear to contain the same examples in the same order')
    if not np.allclose(d01['baseline_mi'], d1['baseline_mi'], atol=1e-5, rtol=0):
        raise ValueError('Baseline MI differs across CSVs; they may not be aligned or use same baseline')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results, arrays = [], {}
    for name, path in [('lambda=0.1',args.lambda01),('lambda=1.0',args.lambda1)]:
        r, a = analyze(path, name, rng, args.bootstrap)
        results.append(r); arrays[name] = a
    (out/'analysis.json').write_text(json.dumps(results, indent=2))
    report = markdown_report(results, args.bootstrap)
    (out/'report.md').write_text(report)
    make_figures(arrays,out)
    print(report)
    print(f'\nSaved analysis to {out}/report.md and {out}/analysis.json')

if __name__ == '__main__':
    main()
