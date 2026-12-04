"""Local transactional compatibility shim. It only returns dry-run payloads."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from src.common import MINUTE


@dataclass
class Memory:
    timestamp: int = -1
    position: int = 0
    pending: int = 0
    count: int = 0
    last_transition: int = -1
    down: float = 0.0
    up: float = 0.0


class DryRunAdapter:
    def __init__(self, path, config):
        if str(path) != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.config = config
        self.db.execute('''CREATE TABLE IF NOT EXISTS decision_v1 (
            symbol TEXT PRIMARY KEY, timestamp INTEGER NOT NULL, position INTEGER NOT NULL,
            pending INTEGER NOT NULL, count INTEGER NOT NULL, last_transition INTEGER NOT NULL,
            down REAL NOT NULL, up REAL NOT NULL)''')

    def close(self):
        self.db.close()

    def apply(self, symbol, timestamp, event_code, state, close):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('''SELECT timestamp, position, pending, count, last_transition, down, up
                                     FROM decision_v1 WHERE symbol = ?''', (symbol,)).fetchone()
            memory = Memory(*row) if row is not None else Memory()
            if timestamp <= memory.timestamp:
                self.db.commit()
                return ('duplicate' if timestamp == memory.timestamp else 'out_of_order'), None
            reason, payload = self.transition(memory, symbol, timestamp, event_code, state, close)
            self.db.execute('INSERT OR REPLACE INTO decision_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                            (symbol, memory.timestamp, memory.position, memory.pending, memory.count,
                             memory.last_transition, memory.down, memory.up))
            self.db.commit()
            return reason, payload
        except BaseException:
            self.db.rollback()
            raise

    def transition(self, memory, symbol, timestamp, event_code, state, close):
        consecutive = timestamp == memory.timestamp + MINUTE
        alpha = self.config['smoothing_alpha'] if consecutive else 1.0
        memory.down = alpha * state[0] + (1.0 - alpha) * memory.down
        memory.up = alpha * state[2] + (1.0 - alpha) * memory.up
        memory.timestamp = timestamp
        if not consecutive:
            memory.pending = memory.count = 0
        if event_code == 0:
            memory.pending = memory.count = 0
            return 'no_turn', None
        if event_code == memory.position:
            memory.pending = memory.count = 0
            return 'same_direction', None
        if memory.pending != event_code:
            memory.pending = event_code
            memory.count = 0
        memory.count += 1
        if memory.count < self.config['confirmation_windows']:
            return 'confirmation_pending', None
        effective = memory.up if event_code == 1 else memory.down
        opposition = memory.down if event_code == 1 else memory.up
        neutral = max(0.0, 1.0 - effective - opposition)
        if (effective < self.config['min_state_probability']
                or effective - max(opposition, neutral) < self.config['min_state_margin']):
            return 'state_confidence_below_minimum', None
        if memory.last_transition >= 0 and timestamp - memory.last_transition < self.config['cooldown_minutes'] * MINUTE:
            return 'cooldown', None
        memory.position = event_code
        memory.last_transition = timestamp
        memory.pending = memory.count = 0
        return 'dry_run_transition', {
            'symbol': symbol, 'timestamp': timestamp, 'signal': 'BUY' if event_code == 1 else 'SELL',
            'price': close, 'rating': max(memory.down, memory.up), 'source': self.config['source'],
        }
