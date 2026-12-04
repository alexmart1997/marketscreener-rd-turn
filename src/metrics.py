"""Classification results and match-by-time diagnostics."""

import numpy as np

from src.common import EVENTS, MINUTE


def confusion(actual, predicted):
    return np.bincount((actual.astype(np.int64) + 1) * 3 + predicted + 1, minlength=9).reshape(3, 3)


def scores_from_matrix(matrix, names=EVENTS):
    correct = np.diag(matrix)
    labels = matrix.sum(axis=1)
    predictions = matrix.sum(axis=0)
    precision = correct / np.maximum(predictions, 1)
    recall = correct / np.maximum(labels, 1)
    f1 = 2 * correct / np.maximum(labels + predictions, 1)
    return {
        'macro_f1': float(f1.mean()),
        'balanced_accuracy': float(recall.mean()),
        'accuracy': float(correct.sum() / max(matrix.sum(), 1)),
        'false_turn_rate_given_no_turn': float((matrix[1, 0] + matrix[1, 2]) / max(labels[1], 1)),
        'predicted_neutral_rate': float(predictions[1] / max(matrix.sum(), 1)),
        'confusion_matrix': matrix.tolist(),
        'classes': {name: {'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i]),
                           'support': int(labels[i])} for i, name in enumerate(names.values())},
    }


def macro_f1(actual, predicted):
    matrix = confusion(actual, predicted)
    return float((2 * np.diag(matrix) / np.maximum(matrix.sum(axis=0) + matrix.sum(axis=1), 1)).mean())


def probability_metrics(actual, probability):
    target = actual.astype(np.int64) + 1
    true_p = probability[np.arange(len(actual)), target]
    return {'log_loss': float(-np.log(np.maximum(true_p, 1e-15)).mean()),
            'brier_multiclass': float((np.square(probability).sum(axis=1) - 2 * true_p + 1).mean())}


def causal_rule(x, names, threshold):
    d1, d2, d3 = (x[:, names.index(f'rd_change_{i}')] for i in (1, 2, 3))
    extreme = ((d1 > 0) & (d2 > 0) & (d3 > 0)) | ((d1 < 0) & (d2 < 0) & (d3 < 0))
    score = np.abs(d3) / (1.0 + np.abs(d1))
    return np.where(extreme & (score >= threshold), -np.sign(d3), 0).astype(np.int8)


def event_delay(actual, predicted, timestamp, symbol, horizon_minutes=3):
    delays = []
    limit = horizon_minutes * MINUTE
    for code in (-1, 1):
        for key in np.unique(symbol):
            mask = symbol == key
            targets = np.sort(timestamp[mask & (actual == code)])
            emitted = np.sort(timestamp[mask & (predicted == code)])
            i = j = 0
            while i < len(targets) and j < len(emitted):
                delta = emitted[j] - targets[i]
                if delta < 0:
                    j += 1
                elif delta > limit:
                    i += 1
                else:
                    delays.append(delta / MINUTE)
                    i += 1
                    j += 1
    event_count = int(np.count_nonzero(actual))
    prediction_count = int(np.count_nonzero(predicted))
    return {'matching_horizon_minutes': horizon_minutes, 'matches': len(delays),
            'precision': len(delays) / max(prediction_count, 1), 'recall': len(delays) / max(event_count, 1),
            'median_minutes': float(np.median(delays)) if delays else None,
            'p90_minutes': float(np.quantile(delays, 0.9)) if delays else None}
