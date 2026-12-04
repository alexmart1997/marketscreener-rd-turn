"""Local transactional compatibility shim. It only returns dry-run payloads."""

import math
import sqlite3
import sys
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

from src.common import MINUTE

MAX_TIMESTAMP = 2**63 - 1


def validate_config(config):
    if not isinstance(config, dict) or config.get('confirmation_basis', 'event') not in ('event', 'state'):
        raise ValueError('Invalid decision config or confirmation basis')
    for name, minimum in (('confirmation_windows', 1), ('cooldown_minutes', 0)):
        value = config.get(name)
        if type(value) is not int or value < minimum:
            raise ValueError(f'Invalid {name}')
    for name in ('smoothing_alpha', 'min_state_probability', 'min_state_margin'):
        value = config.get(name)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f'Invalid {name}')
    if not isinstance(config.get('source'), str) or not config['source'].strip():
        raise ValueError('Invalid source')


def _valid_prediction(symbol, timestamp, event, state, close):
    if (not isinstance(symbol, str) or not symbol or isinstance(timestamp, bool) or not isinstance(timestamp, Integral)
            or not 0 <= timestamp <= MAX_TIMESTAMP or isinstance(event, bool) or not isinstance(event, Integral)
            or event not in (-1, 0, 1) or isinstance(close, bool) or not isinstance(close, Real)):
        return False
    if not 0 < close <= sys.float_info.max:
        return False
    return (len(state) == 3
            and all(isinstance(p, Real) and not isinstance(p, bool) and 0 <= p <= 1 for p in state)
            and math.isclose(sum(state), 1.0, rel_tol=0.0, abs_tol=1e-6))


@dataclass
class Memory:
    timestamp: int = -1
    position: int = 0
    pending: int = 0
    count: int = 0
    last_transition: int = -1
    down: float = 0.0
    up: float = 0.0
    basis: str = 'event'


class DryRunAdapter:
    def __init__(self, path, config):
        validate_config(config)
        if str(path) != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.config = config
        try:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('''CREATE TABLE IF NOT EXISTS decision_v1 (
                symbol TEXT PRIMARY KEY, timestamp INTEGER NOT NULL, position INTEGER NOT NULL,
                pending INTEGER NOT NULL, count INTEGER NOT NULL, last_transition INTEGER NOT NULL,
                down REAL NOT NULL, up REAL NOT NULL, basis TEXT NOT NULL DEFAULT 'event')''')
            columns = self.db.execute('PRAGMA table_info(decision_v1)').fetchall()
            if 'basis' not in {column[1] for column in columns}:
                self.db.execute("ALTER TABLE decision_v1 ADD COLUMN basis TEXT NOT NULL DEFAULT 'event'")
            self.db.commit()
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def apply(self, symbol, timestamp, event_code, state, close):
        try:
            state = tuple(state)
        except TypeError:
            return 'adapter_invalid_input', None
        if not _valid_prediction(symbol, timestamp, event_code, state, close):
            return 'adapter_invalid_input', None
        timestamp, event_code = int(timestamp), int(event_code)
        state = tuple(map(float, state))
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('''SELECT timestamp, position, pending, count, last_transition, down, up, basis
                                     FROM decision_v1 WHERE symbol = ?''', (symbol,)).fetchone()
            memory = Memory(*row) if row is not None else Memory()
            if timestamp <= memory.timestamp:
                self.db.commit()
                return ('duplicate' if timestamp == memory.timestamp else 'out_of_order'), None
            reason, payload = self.transition(memory, symbol, timestamp, event_code, state, close)
            self.db.execute('''INSERT OR REPLACE INTO decision_v1
                               (symbol, timestamp, position, pending, count, last_transition, down, up, basis)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                            (symbol, memory.timestamp, memory.position, memory.pending, memory.count,
                             memory.last_transition, memory.down, memory.up, memory.basis))
            self.db.commit()
            return reason, payload
        except BaseException:
            self.db.rollback()
            raise

    def transition(self, memory, symbol, timestamp, event_code, state, close):
        basis = self.config.get('confirmation_basis', 'event')
        consecutive = timestamp == memory.timestamp + MINUTE and basis == memory.basis
        alpha = self.config['smoothing_alpha'] if consecutive else 1.0
        memory.down = alpha * state[0] + (1.0 - alpha) * memory.down
        memory.up = alpha * state[2] + (1.0 - alpha) * memory.up
        memory.timestamp = timestamp
        memory.basis = basis
        if not consecutive:
            memory.pending = memory.count = 0
        if basis == 'state':
            side = 0
            if memory.up > memory.down:
                side = 1
            elif memory.down > memory.up:
                side = -1
            self.record_confirmation(memory, side if side and self.supports(memory, side) else 0)
        if event_code == 0:
            if basis == 'event':
                self.record_confirmation(memory, 0)
            return 'no_turn', None
        if event_code == memory.position:
            if basis == 'event':
                self.record_confirmation(memory, 0)
            return 'same_direction', None
        if basis == 'event':
            self.record_confirmation(memory, event_code)
        elif memory.pending != event_code:
            return 'state_confidence_below_minimum', None
        if memory.count < self.config['confirmation_windows']:
            return 'confirmation_pending', None
        if basis == 'event' and not self.supports(memory, event_code):
            return 'state_confidence_below_minimum', None
        if memory.last_transition >= 0 and timestamp - memory.last_transition < self.config['cooldown_minutes'] * MINUTE:
            return 'cooldown', None
        memory.position = event_code
        memory.last_transition = timestamp
        memory.pending = memory.count = 0
        return 'dry_run_transition', {
            'symbol': symbol, 'timestamp': timestamp, 'signal': 'BUY' if event_code == 1 else 'SELL',
            'price': float(close), 'rating': max(memory.down, memory.up), 'source': self.config['source'],
        }

    def supports(self, memory, side):
        effective, opposition = (memory.up, memory.down) if side == 1 else (memory.down, memory.up)
        neutral = max(0.0, 1.0 - effective - opposition)
        return (effective >= self.config['min_state_probability']
                and effective - max(opposition, neutral) >= self.config['min_state_margin'])

    @staticmethod
    def record_confirmation(memory, side):
        if side == 0:
            memory.count = 0
        elif memory.pending == side:
            memory.count += 1
        else:
            memory.count = 1
        memory.pending = side
