import hashlib
import json
from pathlib import Path

import numpy as np

WINDOW = 64
MINUTE = 60_000
FEATURE_VERSION = "causal-rd-ohlcv-v1"
ENHANCED_FEATURE_VERSION = "causal-rd-ohlcv-v2"
LABEL_VERSION = "rd-local-extrema-v1"
MODEL_VERSION = "rd-lightgbm-v1"
CONTRACT = "model-window-64x6-v1"
COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")
EVENTS = {-1: "TURN_DOWN", 0: "NO_TURN", 1: "TURN_UP"}
STATES = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
PARTITIONS = ("train", "selection", "calibration", "decision", "test")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def counts(labels):
    return {str(code): int(np.count_nonzero(labels == code)) for code in EVENTS}
