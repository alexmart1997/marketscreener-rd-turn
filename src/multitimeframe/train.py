"""Select and fit separate market forecasts before the final chronological evaluation."""

import argparse
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np

from src.common import EVENTS, load_json, save_json, sha256
from src.compare_development import tune_on_first_day
from src.metrics import causal_rule, macro_f1, probability_metrics
from src.model import Bundle, calibrated_probability, classify_events, fit_calibration
from src.multitimeframe.context import GROUP_SIZES, CONTEXT_VERSION
from src.multitimeframe.price import PRICE_CLASSES, price_baselines
from src.train import read_partition

TASKS = {'reversal': 'event', 'price_direction': 'price'}
TASK_CLASSES = {'reversal': EVENTS, 'price_direction': PRICE_CLASSES}


def first_day(timestamp):
    days = timestamp // 86_400_000
    return days == days.min()


def choose_baseline(task, names, decision, horizon):
    actual = decision[TASKS[task]]
    if task == 'reversal':
        grid = (0.6, 0.8, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6)
        score, cutoff = max((macro_f1(actual, causal_rule(decision['x'], names, cutoff)), cutoff) for cutoff in grid)
        return {'method': 'causal_rd_rule', 'cutoff': cutoff, 'decision_macro_f1': score}
    methods = price_baselines(decision['x'], names, horizon=horizon)
    score, method = max((macro_f1(actual, forecast), name) for name, forecast in methods.items())
    return {'method': method, 'decision_macro_f1': score}


def fit_candidate(data, names, task, cfg, minutes, variant, out):
    expected_label = TASKS[task]
    train, selection, calibration, decision = (data[k] for k in ('train', 'selection', 'calibration', 'decision'))
    frame = cfg['per_timeframe'][str(minutes)]
    n = len(names)
    parameters = {
        'objective': 'multiclass', 'num_class': 3, 'metric': 'multi_logloss', 'device_type': 'cpu',
        'learning_rate': 0.075, 'num_leaves': frame['leaves'], 'min_data_in_leaf': frame['min_data'],
        'max_bin': 111, 'feature_fraction': 0.84, 'bagging_fraction': 0.90, 'bagging_freq': 1,
        'lambda_l2': 3, 'verbosity': -1, 'num_threads': cfg['threads_per_timeframe'],
        'seed': cfg['seed'], 'force_col_wise': True, 'deterministic': True,
    }
    weighted = 1.0 / train['sample_rate']
    if set(np.unique(train[expected_label])) != {-1, 0, 1}:
        raise ValueError(f'Missing training class for {minutes}m {task}')
    fit_set = lgb.Dataset(train['x'][:, :n], label=train[expected_label].astype(int) + 1, feature_name=names,
                          weight=weighted / weighted.mean() if task == 'price_direction' else None)
    valid = lgb.Dataset(selection['x'][:, :n], label=selection[expected_label].astype(int) + 1, reference=fit_set)
    print(f'{minutes}m {task} / {variant}: training on {len(weighted):,} rows and {n} features', flush=True)
    model = lgb.train(parameters, fit_set, num_boost_round=frame['rounds'], valid_sets=[valid],
                      callbacks=[lgb.early_stopping(22, min_delta=1e-5), lgb.log_evaluation(50)])
    raw = model.predict(calibration['x'][:, :n], raw_score=True, num_threads=cfg['threads_per_timeframe'])
    calibration_params = fit_calibration(raw, calibration[expected_label])
    dev_raw = model.predict(decision['x'][:, :n], raw_score=True, num_threads=cfg['threads_per_timeframe'])
    model.save_model(str(out))
    return {
        'calibration': calibration_params, 'probability': calibrated_probability(dev_raw, calibration_params),
        'version': f'{task}-lightgbm-{minutes}m-{variant}-v1', 'features': names, 'file': out,
        'rounds': model.best_iteration, 'parameters': parameters,
    }


def previous_candidate(previous, data, names, cfg, fingerprint):
    bundle = Bundle(previous)
    previous_names = bundle.manifest['feature_names']
    if bundle.manifest['dataset_fingerprint_sha256'] != fingerprint or names[:len(previous_names)] != previous_names:
        raise ValueError('Previous reversal model and current minute feature prefix do not match')
    raw = bundle.models['event'].predict(data['decision']['x'][:, :len(previous_names)], raw_score=True,
                                         num_threads=cfg['threads_per_timeframe'])
    cal = bundle.manifest['calibration']['event']
    return {'calibration': cal, 'probability': calibrated_probability(raw, cal), 'features': previous_names,
            'version': bundle.manifest['model_version'], 'file': previous / 'event.txt',
            'rounds': bundle.manifest['best_iterations']['event'], 'parameters': bundle.manifest['model_parameters'],
            'frozen_thresholds': bundle.manifest['event_thresholds']}


def select_candidate(candidates, y, timestamp, task):
    threshold_fit = first_day(timestamp)
    assess = ~threshold_fit
    if not np.any(assess):
        raise ValueError('Need development windows on more than one day')
    grid = np.arange(1800, 5501, 50) / 10_000 if task == 'price_direction' else None
    validation = {}
    for candidate in candidates:
        prob = candidate['probability']
        decision = tune_on_first_day(y, prob, threshold_fit, grid)
        report = probability_metrics(y[assess], prob[assess])
        report['macro_f1'] = macro_f1(y[assess], classify_events(prob[assess], decision))
        report.update({'thresholds_fit_on_first_day': decision, 'feature_count': len(candidate['features'])})
        validation[candidate['version']] = report
    best = max(candidates, key=lambda c: (validation[c['version']]['macro_f1'], -validation[c['version']]['log_loss']))
    # Keep a released model intact; tune newly fitted heads on both decision days.
    best['thresholds'] = best.get('frozen_thresholds') or tune_on_first_day(
        y, best['probability'], np.ones(len(y), bool), grid)
    return best, validation, int(threshold_fit.sum()), int(assess.sum())


def train(cache, models, cfg, minutes, previous):
    cache = cache / str(minutes)
    output = models / str(minutes)
    output.mkdir(parents=True, exist_ok=True)
    data_manifest = load_json(cache / 'manifest.json')
    if data_manifest['config_sha256'] != sha256(str(cfg).encode()) or data_manifest['minutes'] != minutes:
        raise ValueError('Training configuration differs from the data manifest')
    fingerprint = data_manifest['dataset_fingerprint_sha256']
    names = data_manifest['feature_names']
    # Inference uses the same versioned builder and can select the base prefix.
    native_names = [name for name in names if not name.startswith('pooled_')]
    data = {name: read_partition(cache, name) for name in ('train', 'selection', 'calibration', 'decision')}
    for task, label in TASKS.items():
        destination = output / task
        destination.mkdir(exist_ok=True)
        trials = [fit_candidate(data, names, task, cfg, minutes, 'pooled', destination / 'pooled-candidate.txt')]
        if minutes == 1 and task == 'reversal' and previous and (previous / 'model-manifest.json').is_file():
            trials.append(previous_candidate(previous, data, names, cfg, fingerprint))
        if minutes == 5 and task == 'price_direction':
            trials.append(fit_candidate(data, native_names, task, cfg, minutes, 'native', destination / 'native-candidate.txt'))
        chosen, trials_report, threshold_rows, assessment_rows = select_candidate(trials, data['decision'][label], data['decision']['timestamp'], task)
        model_file = destination / 'model.txt'
        shutil.copyfile(chosen['file'], model_file)
        h = cfg['price_horizon_bars'] if task == 'price_direction' else cfg['label']['right']
        base = choose_baseline(task, names, data['decision'], h)
        source = data['train']
        majority = int(np.bincount(source[label].astype(np.int64) + 1, weights=1.0 / source['sample_rate']).argmax() - 1)
        manifest = {
            'task': task, 'model_version': chosen['version'], 'timeframe_minutes': minutes, 'input_bars': data_manifest['input_bars'],
            'horizon_bars': h, 'horizon_minutes': h * minutes, 'class_mapping': TASK_CLASSES[task],
            'feature_names': chosen['features'], 'feature_builder': CONTEXT_VERSION,
            'pooled_group_sizes_bars': list(GROUP_SIZES) if len(chosen['features']) > len(native_names) else [],
            'model_sha256': sha256(model_file.read_bytes()), 'thresholds': chosen['thresholds'], 'calibration': chosen['calibration'],
            'lightgbm_parameters': chosen['parameters'], 'boosting_rounds': chosen['rounds'], 'majority_class': majority,
            'baseline': base, 'development_ablation': trials_report, 'threshold_day_rows': threshold_rows,
            'comparison_day_rows': assessment_rows, 'dataset_fingerprint_sha256': fingerprint,
            'config_sha256': data_manifest['config_sha256'],
            'target_definition': data_manifest['price_definition'] if task == 'price_direction' else data_manifest['event_definition_bars'],
        }
        save_json(destination / 'manifest.json', manifest)
        for trial in trials:
            if trial['file'].parent == destination:
                trial['file'].unlink()
        print(f'{minutes}m {task}: selected {chosen["version"]}; development macro F1 '
              f'{trials_report[chosen["version"]]["macro_f1"]:.5f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=int, choices=(1, 5, 15), required=True)
    parser.add_argument('--config', default='configs/timeframes.json')
    parser.add_argument('--cache', type=Path, default=Path('artifacts/timeframes/cache'))
    parser.add_argument('--models', type=Path, default=Path('artifacts/timeframes/models'))
    parser.add_argument('--previous', type=Path, default=Path('artifacts/model-v2'))
    args = parser.parse_args()
    train(args.cache, args.models, load_json(args.config), args.minutes, args.previous)


if __name__ == '__main__':
    main()
