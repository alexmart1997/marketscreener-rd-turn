"""Tune thresholds on the first decision day and compare on subsequent decision days."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from src.common import load_json, save_json
from src.metrics import confusion, probability_metrics, scores_from_matrix
from src.model import Bundle, classify_events
from src.train import read_partition

THRESHOLDS = np.arange(1200, 3601, 25) / 10_000
KEYS = ('symbol', 'timestamp', 'window_hash', 'event', 'state')


def check_matched_rows(first, second):
    if any(not np.array_equal(first[key], second[key]) for key in KEYS):
        raise ValueError('Both versions must use the same observations and labels')


def tune_on_first_day(target, probability, first_day, thresholds=None):
    grid = THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("Thresholds must be a finite increasing grid")
    p, actual = probability[first_day], target[first_day]
    predicted_down = p[:, 0] >= p[:, 2]

    def counts_at_cutoffs(candidate, column):
        columns = []
        for truth in (-1, 0, 1):
            ordered = np.sort(p[candidate & (actual == truth), column])
            columns.append(len(ordered) - np.searchsorted(ordered, grid, side='left'))
        return np.column_stack(columns)

    down = counts_at_cutoffs(predicted_down, 0)
    up = counts_at_cutoffs(~predicted_down, 2)
    support = np.bincount(actual.astype(np.int64) + 1, minlength=3)
    down_count, up_count = down.sum(axis=1), up.sum(axis=1)
    down_f1 = 2 * down[:, 0] / np.maximum(support[0] + down_count, 1)
    up_f1 = 2 * up[:, 2] / np.maximum(support[2] + up_count, 1)
    neutral_correct = support[1] - down[:, None, 1] - up[None, :, 1]
    neutral_count = len(actual) - down_count[:, None] - up_count[None, :]
    neutral_f1 = 2 * neutral_correct / np.maximum(support[1] + neutral_count, 1)
    score = (down_f1[:, None] + neutral_f1 + up_f1[None, :]) / 3
    # Resolve equal scores in favor of the higher down cutoff, then higher up cutoff.
    # Roundoff in summing the three scores does not justify a more active detector.
    best_down, best_up = np.argwhere(score >= score.max() - 1e-15)[-1]
    return {'down': float(grid[best_down]), 'up': float(grid[best_up])}


def metrics(target, probability, threshold):
    predicted = classify_events(probability, threshold)
    result = scores_from_matrix(confusion(target, predicted))
    result['probability_metrics'] = probability_metrics(target, probability)
    result['directional_average_precision'] = {str(code): float(average_precision_score(target == code, probability[:, code + 1]))
                                               for code in (-1, 1)}
    return result


def compare(base_cache, base_bundle, candidate_cache, candidate_bundle, output):
    base_info = load_json(base_cache / 'dataset-manifest.json')
    candidate_info = load_json(candidate_cache / 'dataset-manifest.json')
    if base_info['dataset_fingerprint_sha256'] != candidate_info['dataset_fingerprint_sha256']:
        raise ValueError('Different source datasets')
    first = read_partition(base_cache, 'decision')
    second = read_partition(candidate_cache, 'decision')
    check_matched_rows(first, second)
    days = np.floor_divide(first['timestamp'], 86_400_000)
    fit_on = days == days.min()
    if np.all(fit_on):
        raise ValueError('Need a later decision day for the comparison')
    report = {'threshold_fit_rows': int(fit_on.sum()), 'comparison_rows': int((~fit_on).sum()),
              'threshold_fit_day_utc': str(np.datetime64(int(days.min()), 'D')),
              'comparison_days_utc': [str(np.datetime64(int(day), 'D')) for day in np.unique(days[~fit_on])],
              'dataset_fingerprint_sha256': base_info['dataset_fingerprint_sha256'], 'versions': {}}
    for table, path, source in ((first, base_bundle, base_info), (second, candidate_bundle, candidate_info)):
        bundle = Bundle(path)
        if any(bundle.manifest[key] != source[key] for key in ('dataset_fingerprint_sha256', 'config_sha256')):
            raise ValueError('A comparison bundle does not match its cached data')
        _, probability, _, _ = bundle.predict(table['x'], threads=4)
        target = table['event']
        threshold = tune_on_first_day(target, probability, fit_on)
        result = metrics(target[~fit_on], probability[~fit_on], threshold)
        result['threshold_fit_day_cutoffs'] = threshold
        report['versions'][bundle.manifest['model_version']] = result
        print(f'{bundle.manifest["model_version"]}: macro F1={result["macro_f1"]:.5f}, '
              f'log loss={result["probability_metrics"]["log_loss"]:.5f} on later decision day', flush=True)
    save_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-cache', type=Path, default=Path('artifacts/cache'))
    parser.add_argument('--base-bundle', type=Path, default=Path('artifacts/model'))
    parser.add_argument('--candidate-cache', type=Path, default=Path('artifacts/cache-v2'))
    parser.add_argument('--candidate-bundle', type=Path, default=Path('artifacts/model-v2'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/reaudit/development.json'))
    args = parser.parse_args()
    compare(args.base_cache, args.base_bundle, args.candidate_cache, args.candidate_bundle, args.out)


if __name__ == '__main__':
    main()
