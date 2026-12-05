#!/usr/bin/env python3
"""Paired bootstrap: probability-difficulty vs logit-difficulty batch-unit SVE.

Reads two val_examples.csv files written by evaluate_sve_diversity.py.
No training, checkpoints, GPU, or third-party package except NumPy required.
The two models are evaluated on the SAME validation examples. Resamples whole
examples, jointly across models and aggregation modes.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

MODES = {
    'logit': 'correct_logit_avg',
    'probability': 'correct_prob_avg',
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prob-difficulty', required=True, help='val_examples.csv from batch_unit (probability difficulty) comparison')
    p.add_argument('--logit-difficulty', required=True, help='val_examples.csv from batch_unit_logitdifficulty comparison')
    p.add_argument('--out', default='evaluation/batch_unit_difficulty_bootstrap')
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def read_csv(path):
    required = {'index', 'label', 'baseline_mi', 'diversity_mi'}
    for suffix in MODES.values():
        required.add('baseline_' + suffix)
        required.add('diversity_' + suffix)
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns: {sorted(missing)}. Use the updated dual-aggregation evaluator.')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: empty CSV')
    d = {}
    for key in required:
        typ = float if key.endswith('_mi') else int
        d[key] = np.asarray([typ(row[key]) for row in rows])
    if not np.array_equal(d['index'], np.arange(len(rows))):
        raise ValueError(f'{path}: index must be 0..N-1. CSVs must be aligned.')
    for key in required:
        if not np.all(np.isfinite(d[key])):
            raise ValueError(f'{path}: non-finite value in {key}')
    for key in required:
        if '_correct_' in key and not np.isin(d[key], [0, 1]).all():
            raise ValueError(f'{path}: invalid correctness values in {key}')
    return d


def auc(scores, wrong):
    """Failure AUROC with average ranks for tied MI scores."""
    wrong = np.asarray(wrong, dtype=bool)
    scores = np.asarray(scores)
    n_pos = int(wrong.sum())
    n_neg = len(wrong) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    s = scores[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.empty(len(s), dtype=float)
    # Assign average rank within each tie block, using vectorized expansion.
    ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    return float((ranks[wrong].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def aurc(mi, correct):
    order = np.argsort(mi, kind='mergesort')
    errors = 1 - np.asarray(correct, dtype=np.float64)[order]
    return float(np.mean(np.cumsum(errors) / np.arange(1, len(errors) + 1)))


def selective(mi, correct, coverage):
    k = max(1, int(np.floor(len(mi) * coverage)))
    order = np.argsort(mi, kind='mergesort')
    return float(np.mean(correct[order[:k]]))


def metrics(mi, correct):
    return {
        'accuracy': float(np.mean(correct)),
        'mi_failure_auroc': auc(mi, 1 - correct),
        'mi_aurc': aurc(mi, correct),
        'accuracy_at_90pct_coverage': selective(mi, correct, 0.9),
        'accuracy_at_80pct_coverage': selective(mi, correct, 0.8),
        'accuracy_at_70pct_coverage': selective(mi, correct, 0.7),
    }


def f(x):
    if not np.isfinite(x):
        return 'n/a'
    return f'{x:+.6f}'


def main():
    args = parse_args()
    if args.n_boot < 100:
        raise ValueError('Use at least 100 bootstrap replicates.')
    p = read_csv(args.prob_difficulty)
    q = read_csv(args.logit_difficulty)
    if len(p['index']) != len(q['index']):
        raise ValueError('CSV files have different example counts.')
    for key in ['index', 'label', 'baseline_correct_logit_avg', 'baseline_correct_prob_avg']:
        if not np.array_equal(p[key], q[key]):
            raise ValueError(f'CSV misalignment or baseline mismatch: {key}')
    if not np.allclose(p['baseline_mi'], q['baseline_mi'], atol=2e-6, rtol=0):
        raise ValueError('Baseline MI differs between CSVs. Check model/data alignment.')

    n = len(p['index'])
    rng = np.random.default_rng(args.seed)
    models = {'probability_difficulty': p, 'logit_difficulty': q}
    results = {'settings': vars(args), 'n_examples': n, 'comparisons': {}}
    report = [
        '# Paired bootstrap: logit-based vs probability-based difficulty',
        '',
        f'Validation examples: **{n}**. Paired bootstrap replicates: **{args.n_boot}** (seed {args.seed}).',
        'Differences are **logit-difficulty model minus probability-difficulty model**.',
        'A positive accuracy/AUROC difference is favorable; a negative AURC difference is favorable.',
        '',
        'Both CSVs were checked for identical example ordering, labels, baseline correctness, and baseline MI.',
    ]
    for mode, suffix in MODES.items():
        mi_p = p['diversity_mi']
        mi_q = q['diversity_mi']
        correct_p = p['diversity_' + suffix]
        correct_q = q['diversity_' + suffix]
        observed_p = metrics(mi_p, correct_p)
        observed_q = metrics(mi_q, correct_q)
        keys = list(observed_p)
        draws = {key: np.empty(args.n_boot, dtype=float) for key in keys}
        for b in range(args.n_boot):
            ix = rng.integers(n, size=n)
            a = metrics(mi_p[ix], correct_p[ix])
            z = metrics(mi_q[ix], correct_q[ix])
            for key in keys:
                draws[key][b] = z[key] - a[key]
        mode_result = {}
        report += ['', f'## {mode.capitalize()} averaging', '', '| Metric | Prob. difficulty | Logit difficulty | Difference | 95% paired bootstrap CI |', '|---|---:|---:|---:|---:|']
        for key in keys:
            delta = observed_q[key] - observed_p[key]
            valid = draws[key][np.isfinite(draws[key])]
            lo, hi = (np.quantile(valid, [0.025, 0.975]) if len(valid) else [float('nan')]*2)
            mode_result[key] = {
                'probability_difficulty': observed_p[key],
                'logit_difficulty': observed_q[key],
                'difference_logit_minus_probability': delta,
                'ci_95pct': [float(lo), float(hi)],
            }
            report.append(f'| {key} | {observed_p[key]:.6f} | {observed_q[key]:.6f} | {f(delta)} | [{f(lo)}, {f(hi)}] |')
        results['comparisons'][mode] = mode_result
    report += [
        '', '## Interpretation', '',
        'Intervals are percentile intervals from paired **validation-example resampling**. They do not include variability from training seeds, model selection, or tuning.',
        'An interval containing 0 means that this resampling analysis does not resolve the sign of the difference; it is not proof of equivalence.',
        'MI-based AUROC and AURC rank examples using each model\'s own member-disagreement MI, while failure labels come from the indicated ensemble aggregation rule.',
        'AURC and selective accuracy also reflect differences in underlying error rate, not only ranking quality.',
        'Only accuracy, MI failure AUROC, MI AURC, and selective accuracy can be bootstrapped from the saved per-example CSVs. NLL, ECE, Brier, and member error correlation require richer per-example outputs.',
    ]
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.md').write_text('\n'.join(report) + '\n')
    (output / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print('\n'.join(report))
    print(f'\nSaved {output / "report.md"} and {output / "results.json"}')


if __name__ == '__main__':
    main()
