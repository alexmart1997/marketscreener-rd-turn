"""Fit the two compatibility outputs and freeze all decisions before holdout."""

import argparse
import platform
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy

from src.common import EVENTS, LABEL_VERSION, MODEL_VERSION, STATES, load_json, save_json, sha256
from src.metrics import causal_rule, macro_f1
from src.model import calibrated_probability, classify_events, fit_calibration


def read_partition(cache, name):
    with np.load(cache / f'{name}.npz', allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def train_models(cache, out, config):
    summary = load_json(cache / 'dataset-manifest.json')
    if sha256(str(config).encode()) != summary['config_sha256']:
        raise ValueError('Training config differs from cached data config')
    features = load_json(cache / 'feature-schema.json')
    names = features['feature_names']
    train = read_partition(cache, 'train')
    selection = read_partition(cache, 'selection')
    calibration = read_partition(cache, 'calibration')
    decision = read_partition(cache, 'decision')
    params = {
        'objective': 'multiclass', 'num_class': 3, 'metric': 'multi_logloss', 'device_type': 'cpu',
        'learning_rate': 0.075, 'num_leaves': 45, 'min_data_in_leaf': 180, 'max_bin': 111,
        'feature_fraction': 0.90, 'bagging_fraction': 0.90, 'bagging_freq': 1, 'lambda_l2': 2.5,
        'verbosity': -1, 'num_threads': config['threads'], 'seed': config['seed'],
        'force_col_wise': True, 'deterministic': True,
    }
    params.update(config.get('tree_parameters', {}))
    models, calibration_params, importance, iterations, model_hashes, selection_loss = {}, {}, {}, {}, {}, {}
    weighted = 1.0 / train['sample_rate']
    for target in ('event', 'state'):
        print(f'Training LightGBM {target} on {len(train["event"]):,} rows', flush=True)
        if set(np.unique(train[target])) != {-1, 0, 1}:
            raise ValueError(f'Expected all three classes for {target}')
        train_data = lgb.Dataset(train['x'], label=train[target].astype(int) + 1, feature_name=names,
                                 weight=weighted / weighted.mean() if target == 'state' else None)
        selection_data = lgb.Dataset(selection['x'], label=selection[target].astype(int) + 1, reference=train_data)
        model = lgb.train(params, train_data, num_boost_round=config[f'{target}_rounds'], valid_sets=[selection_data],
                          callbacks=[lgb.early_stopping(25, min_delta=1e-5), lgb.log_evaluation(25)])
        model_path = out / f'{target}.txt'
        model.save_model(str(model_path))
        calibration_raw = model.predict(calibration['x'], raw_score=True, num_threads=config['threads'])
        calibration_params[target] = fit_calibration(calibration_raw, calibration[target])
        models[target] = model
        model_hashes[model_path.name] = sha256(model_path.read_bytes())
        iterations[target] = model.best_iteration
        selection_loss[target] = model.best_score['valid_0']['multi_logloss']
        importance[target] = sorted(zip(names, model.feature_importance(importance_type='gain').tolist()),
                                    key=lambda row: row[1], reverse=True)[:15]
        del train_data, selection_data
    decision_raw = models['event'].predict(decision['x'], raw_score=True, num_threads=config['threads'])
    decision_prob = calibrated_probability(decision_raw, calibration_params['event'])
    grid = (0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58)
    ranked = [(macro_f1(decision['event'], classify_events(decision_prob, {'down': down, 'up': up})), down, up)
              for down in grid for up in grid]
    score, down, up = max(ranked)
    baseline_grid = (0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
    baseline_score, baseline_cutoff = max((macro_f1(decision['event'], causal_rule(decision['x'], names, cutoff)), cutoff)
                                          for cutoff in baseline_grid)
    manifest = {
        'artifact_kind': 'lightgbm-native-dual-v1', 'model_version': config.get('model_version', MODEL_VERSION),
        'dataset_version': summary['dataset_version'], 'dataset_fingerprint_sha256': summary['dataset_fingerprint_sha256'],
        'feature_schema_version': features['feature_schema_version'], 'label_schema_version': LABEL_VERSION,
        'window_length': features['window_length'], 'normalization_spec': features['normalization_spec'],
        'feature_names': names, 'class_order': list(EVENTS), 'class_mapping': {'event': EVENTS, 'state': STATES},
        'model_files_sha256': model_hashes, 'best_iterations': iterations, 'model_parameters': params,
        'calibration': calibration_params, 'event_thresholds': {'down': down, 'up': up},
        'baseline_threshold': baseline_cutoff, 'majority_class': int((np.bincount(train['event'].astype(int) + 1, weights=weighted).argmax()) - 1),
        'selection_summary': {'selection_multiclass_log_loss': selection_loss, 'decision_event_macro_f1': score,
                              'decision_rule_macro_f1': baseline_score},
        'feature_importance_gain': importance,
        'compatibility': 'Local DS 64x6 and dry-run runtime shim v1; organizer loader has not been supplied.',
        'runtime': {'python': platform.python_version(), 'lightgbm': lgb.__version__, 'numpy': np.__version__,
                    'pandas': pd.__version__, 'scipy': scipy.__version__},
        'config_sha256': summary['config_sha256'],
    }
    save_json(out / 'model-manifest.json', manifest)
    for name in ('dataset-manifest.json', 'feature-schema.json', 'label-definition.json'):
        (out / name).write_bytes((cache / name).read_bytes())
    print(f'Frozen development macro F1 {score:.4f}; baseline {baseline_score:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('artifacts/cache'))
    parser.add_argument('--config', default='configs/october.json')
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/model'))
    args = parser.parse_args()
    args.bundle.mkdir(parents=True, exist_ok=True)
    train_models(args.cache, args.bundle, load_json(args.config))


if __name__ == '__main__':
    main()
