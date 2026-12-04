"""Native LightGBM models and out-of-sample probability calibration."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from src.common import EVENTS, STATES, WINDOW, load_json, sha256
from src.features import schema


def calibrated_probability(raw, calibration):
    return softmax(np.asarray(raw) * calibration['inverse_temperature'] + calibration['intercepts'], axis=1)


def fit_calibration(raw, classes):
    indices = classes.astype(np.int64) + 1
    row = np.arange(len(raw))

    def objective(params):
        inv_temp, down, up = params
        logits = raw * inv_temp + [down, 0.0, up]
        log_normalizer = logsumexp(logits, axis=1)
        residual = np.exp(logits - log_normalizer[:, None])
        residual[row, indices] -= 1
        gradient = (np.sum(residual * raw) / len(raw), residual[:, 0].mean(), residual[:, 2].mean())
        return np.mean(log_normalizer - logits[row, indices]), np.asarray(gradient)

    result = minimize(objective, [1.0, 0.0, 0.0], jac=True, method='L-BFGS-B',
                      bounds=[(0.15, 5.0), (-8.0, 8.0), (-8.0, 8.0)])
    if not result.success:
        raise RuntimeError(f'Probability calibration failed: {result.message}')
    inv_temp, down, up = result.x.tolist()
    return {'inverse_temperature': inv_temp, 'intercepts': [down, 0.0, up]}


def classify_events(prob, threshold):
    directional = np.where(prob[:, 0] >= prob[:, 2], -1, 1)
    confidence = np.maximum(prob[:, 0], prob[:, 2])
    required = np.where(directional == -1, threshold['down'], threshold['up'])
    return np.where(confidence >= required, directional, 0).astype(np.int8)


class Bundle:
    """Load and validate the portable model bundle without pickles."""

    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = load_json(directory / 'model-manifest.json')
        expected_mappings = {'event': {str(k): v for k, v in EVENTS.items()}, 'state': {str(k): v for k, v in STATES.items()}}
        feature_version = self.manifest['feature_schema_version']
        expected_features = schema(feature_version)['feature_names']
        if (self.manifest['artifact_kind'] != 'lightgbm-native-dual-v1'
                or self.manifest['window_length'] != WINDOW
                or self.manifest['feature_names'] != expected_features
                or self.manifest['class_mapping'] != expected_mappings
                or self.manifest['class_order'] != [-1, 0, 1]):
            raise ValueError('Bundle schema does not match runtime')
        self.models = {}
        for name in ('event', 'state'):
            path = directory / f'{name}.txt'
            if sha256(path.read_bytes()) != self.manifest['model_files_sha256'][path.name]:
                raise ValueError(f'Invalid artifact checksum for {name}')
            model = lgb.Booster(model_file=str(path))
            if model.feature_name() != self.manifest['feature_names'] or model.num_model_per_iteration() != 3:
                raise ValueError(f'Unexpected model input or output for {name}')
            self.models[name] = model

    def predict(self, features, threads=1):
        scores = {name: calibrated_probability(model.predict(features, raw_score=True, num_threads=threads),
                                              self.manifest['calibration'][name])
                  for name, model in self.models.items()}
        if any(not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0) for p in scores.values()):
            raise ValueError('Invalid model probabilities')
        return (classify_events(scores['event'], self.manifest['event_thresholds']), scores['event'],
                scores['state'].argmax(axis=1).astype(np.int8) - 1, scores['state'])
