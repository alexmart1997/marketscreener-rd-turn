"""Read the frozen bundle and score the untouched chronological holdout."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score

from src.common import EVENTS, STATES, load_json, save_json, sha256
from src.metrics import causal_rule, confusion, event_delay, probability_metrics, scores_from_matrix
from src.model import Bundle
from src.train import read_partition


def evaluate(cache, bundle_path, result_path, config):
    bundle = Bundle(bundle_path)
    manifest = bundle.manifest
    dataset = load_json(cache / 'dataset-manifest.json')
    if dataset['dataset_fingerprint_sha256'] != manifest['dataset_fingerprint_sha256'] or dataset['config_sha256'] != manifest['config_sha256']:
        raise ValueError('Model bundle does not match the evaluation cache')
    if sha256(str(config).encode()) != dataset['config_sha256']:
        raise ValueError('Evaluation config differs from the frozen data config')
    test = read_partition(cache, 'test')
    print(f'Scoring {len(test["event"]):,} holdout rows', flush=True)
    predicted, event_p, state, state_p = bundle.predict(test['x'], threads=config['threads'])
    target = test['event']
    predictions = {
        'majority': np.full_like(target, manifest['majority_class']),
        'causal_rd_rule': causal_rule(test['x'], manifest['feature_names'], manifest['baseline_threshold']),
        'lightgbm': predicted,
    }
    results = {}
    for name, pred in predictions.items():
        results[name] = scores_from_matrix(confusion(target, pred))
        results[name]['matched_events'] = event_delay(target, pred, test['timestamp'], test['symbol'],
                                                       config['label']['right'])
    raw_event = bundle.models['event'].predict(test['x'], raw_score=True, num_threads=config['threads'])
    results['lightgbm']['probability_metrics_calibrated'] = probability_metrics(target, event_p)
    results['lightgbm']['directional_average_precision'] = {
        EVENTS[code]: float(average_precision_score(target == code, event_p[:, code + 1])) for code in (-1, 1)
    }
    results['lightgbm']['probability_metrics_uncalibrated'] = probability_metrics(target, softmax(raw_event, axis=1))
    state_metrics = scores_from_matrix(confusion(test['state'], state), STATES)
    state_metrics['probability_metrics'] = probability_metrics(test['state'], state_p)
    days = np.floor_divide(test['timestamp'], 86_400_000)
    daily = {}
    for day in np.unique(days):
        date = datetime.fromtimestamp(int(day) * 86_400, timezone.utc).date().isoformat()
        filtered = days == day
        daily[date] = {name: scores_from_matrix(confusion(target[filtered], pred[filtered]))
                       for name, pred in predictions.items()}
    output = {'holdout_rows': len(target), 'utc_day_results': daily, 'events': results, 'compatibility_state': state_metrics,
              'neutral_ground_truth_rate': float(np.mean(target == 0)),
              'holdout_split': dataset['partitions']['test'], 'confirmation_horizon_minutes': config['label']['right']}
    save_json(result_path, output)
    manifest['holdout_summary'] = {name: {key: row[key] for key in ('macro_f1', 'balanced_accuracy')}
                                  for name, row in results.items()}
    manifest['holdout_summary']['rows'] = len(target)
    save_json(bundle_path / 'model-manifest.json', manifest)
    for name, row in results.items():
        print(f'{name:15s} macro F1={row["macro_f1"]:.5f} balanced accuracy={row["balanced_accuracy"]:.5f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('artifacts/cache'))
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/model'))
    parser.add_argument('--config', default='configs/october.json')
    parser.add_argument('--out', type=Path, default=Path('artifacts/evaluation.json'))
    args = parser.parse_args()
    evaluate(args.cache, args.bundle, args.out, load_json(args.config))


if __name__ == '__main__':
    main()
