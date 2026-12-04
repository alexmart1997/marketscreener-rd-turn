"""Measure dry-run decision cadence on frozen windows without network calls."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.adapter import DryRunAdapter, Memory
from src.common import load_json, save_json, sha256
from src.metrics import confusion, event_delay, scores_from_matrix
from src.model import Bundle
from src.train import read_partition


def transition_replay(table, event_codes, state_probability, config, horizon):
    order = np.lexsort((table['timestamp'], table['symbol']))
    current = None
    adapter = DryRunAdapter(':memory:', config)
    directions = np.zeros_like(event_codes)
    reasons = Counter()
    try:
        for i in order:
            symbol = int(table['symbol'][i])
            if symbol != current:
                current, memory = symbol, Memory()
            # Price has no role in the decision. Use a synthetic value; no payload is exported.
            reason, payload = adapter.transition(memory, str(symbol), int(table['timestamp'][i]),
                                                 int(event_codes[i]), tuple(map(float, state_probability[i])), 1.0)
            reasons[reason] += 1
            if payload is not None:
                directions[i] = event_codes[i]
    finally:
        adapter.close()
    target = table['event']
    emitted = int(np.count_nonzero(directions))
    exact_matches = int(np.count_nonzero((target == directions) & (directions != 0)))
    report = scores_from_matrix(confusion(target, directions))
    report.update({'transitions': emitted, 'windows': len(event_codes), 'transition_rate': emitted / len(event_codes),
                   'exact_directional_precision': exact_matches / max(1, emitted), 'reason_counts': dict(reasons),
                   'matched_events': event_delay(target, directions, table['timestamp'], table['symbol'], horizon)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/october-v2.json')
    parser.add_argument('--cache', type=Path, default=Path('artifacts/cache-v2'))
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/model-v2'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/reaudit/shadow-v2.json'))
    args = parser.parse_args()
    config = load_json(args.config)
    bundle = Bundle(args.bundle)
    dataset = load_json(args.cache / 'dataset-manifest.json')
    if (dataset['dataset_fingerprint_sha256'] != bundle.manifest['dataset_fingerprint_sha256']
            or sha256(str(config).encode()) != dataset['config_sha256']
            or dataset['config_sha256'] != bundle.manifest['config_sha256']):
        raise ValueError('Replay bundle, cache and configuration must belong to the same run')
    table = read_partition(args.cache, 'test')
    event, _, _, probability = bundle.predict(table['x'], threads=config['threads'])
    result = {}
    for mode in ('event', 'state'):
        policy = {**config['decision'], 'confirmation_basis': mode}
        result[mode] = transition_replay(table, event, probability, policy, config['label']['right'])
        print(f'{mode}: {result[mode]["transitions"]} transitions', flush=True)
    save_json(args.out, {'model_version': bundle.manifest['model_version'], 'dataset_fingerprint_sha256':
                         dataset['dataset_fingerprint_sha256'], 'policies': result})


if __name__ == '__main__':
    main()
