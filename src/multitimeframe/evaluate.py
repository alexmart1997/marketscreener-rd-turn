"""Score selected models on windows unavailable during fitting and selection."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from src.common import load_json, save_json, sha256
from src.metrics import causal_rule, confusion, event_delay, probability_metrics, scores_from_matrix
from src.model import calibrated_probability, classify_events
from src.multitimeframe.predict import load_head
from src.multitimeframe.price import price_baselines
from src.multitimeframe.train import TASKS, TASK_CLASSES
from src.train import read_partition


def assess(actual, predicted, task):
    result = scores_from_matrix(confusion(actual, predicted), TASK_CLASSES[task])
    if task == 'price_direction':
        result['false_direction_rate_given_flat'] = result.pop('false_turn_rate_given_no_turn')
    return result


def baseline_predict(task, manifest, x, names):
    method = manifest['baseline']['method']
    if task == 'reversal':
        return causal_rule(x, names, manifest['baseline']['cutoff'])
    return price_baselines(x, names, horizon=manifest['horizon_bars'])[method]


def day_string(day):
    return datetime.fromtimestamp(int(day) * 86_400, timezone.utc).date().isoformat()


def price_agreement(actual, price, reversal):
    # An untrained, predeclared diagnostic on agreement between the two forecasts.
    # Take no action when they disagree, including a neutral from either head.
    directional = price != 0
    agreed = directional & (price == reversal)
    return {
        'price_directional_rows': int(directional.sum()), 'agreement_rows': int(agreed.sum()),
        'agreement_coverage': float(agreed.mean()),
        'precision_price_directional': float((price[directional] == actual[directional]).mean()) if directional.any() else None,
        'precision_when_models_agree': float((price[agreed] == actual[agreed]).mean()) if agreed.any() else None,
    }


def evaluate(cache, models, config):
    output = {'period_utc': [], 'models': {task: {} for task in TASKS}, 'agreement_diagnostic': {}, 'audits': {}}
    fingerprint = None
    dates = set()
    for minutes in config['timeframes']:
        source = cache / str(minutes)
        data_manifest = load_json(source / 'manifest.json')
        if data_manifest['minutes'] != minutes or data_manifest['config_sha256'] != sha256(str(config).encode()):
            raise ValueError('Evaluation config differs from the cache')
        if fingerprint is not None and data_manifest['dataset_fingerprint_sha256'] != fingerprint:
            raise ValueError('Timeframes were prepared from different source exports')
        fingerprint = data_manifest['dataset_fingerprint_sha256']
        output['audits'][str(minutes)] = {'bars': data_manifest['bars_audit'], 'symbols': data_manifest['symbols_with_eligible_windows'],
                                         'partitions': data_manifest['partitions']}
        names = data_manifest['feature_names']
        table = read_partition(source, 'test')
        days = table['timestamp'] // 86_400_000
        all_days = np.unique(days)
        dates.update(day_string(day) for day in all_days)
        forecasts = {}
        for task, key in TASKS.items():
            manifest, booster = load_head(models, minutes, task, expected_names=names)
            for field in ('dataset_fingerprint_sha256', 'config_sha256'):
                if data_manifest[field] != manifest[field]:
                    raise ValueError('Model and test cache are not from the same run')
            x = table['x']
            y = table[key]
            raw = booster.predict(x[:, :len(manifest['feature_names'])], raw_score=True, num_threads=config['threads_per_timeframe'])
            probability = calibrated_probability(raw, manifest['calibration'])
            prediction = classify_events(probability, manifest['thresholds'])
            forecasts[task] = prediction
            predicted = {'model': prediction, 'baseline': baseline_predict(task, manifest, x, names),
                         'majority': np.full_like(y, manifest['majority_class'])}
            metrics = {method: assess(y, values, task) for method, values in predicted.items()}
            metrics['model']['probability_metrics'] = probability_metrics(y, probability)
            metrics['model']['directional_average_precision'] = {
                TASK_CLASSES[task][code]: float(average_precision_score(y == code, probability[:, code + 1])) for code in (-1, 1)
            }
            if task == 'reversal':
                metrics['model']['matched_events'] = event_delay(y, prediction, table['timestamp'], table['symbol'], manifest['horizon_minutes'])
            daily = {}
            for day in all_days:
                mask = days == day
                daily[day_string(day)] = {method: assess(y[mask], values[mask], task) for method, values in predicted.items()}
            output['models'][task][str(minutes)] = {
                'n': len(y), 'model_macro_f1': metrics['model']['macro_f1'],
                'baseline_macro_f1': metrics['baseline']['macro_f1'], 'majority_macro_f1': metrics['majority']['macro_f1'],
                'horizon_minutes': manifest['horizon_minutes'], 'baseline': manifest['baseline']['method'],
                'model_version': manifest['model_version'], 'feature_count': len(manifest['feature_names']),
                'metrics': metrics, 'per_day': daily, 'development_ablation': manifest['development_ablation'],
            }
            print(f'{minutes:>2}m {task:<15} {len(y):>9,} windows  '
                  f'F1 {metrics["model"]["macro_f1"]:.5f}  rule {metrics["baseline"]["macro_f1"]:.5f}', flush=True)
        output['agreement_diagnostic'][str(minutes)] = price_agreement(table['price'], forecasts['price_direction'], forecasts['reversal'])
    output['dataset_fingerprint_sha256'] = fingerprint
    output['period_utc'] = [min(dates), max(dates)]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/timeframes.json')
    parser.add_argument('--cache', type=Path, default=Path('artifacts/timeframes/cache'))
    parser.add_argument('--models', type=Path, default=Path('artifacts/timeframes/models'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/timeframes/evaluation.json'))
    args = parser.parse_args()
    save_json(args.out, evaluate(args.cache, args.models, load_json(args.config)))


if __name__ == '__main__':
    main()
