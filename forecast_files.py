"""Saved forecasts: compact storage and which ones are worth keeping.

data/predictions/<t0>/pred.npz holds the forecast as uint8 codes (the same
log scale as the radar cache, 0.01-200 mm/h in ~4% steps). That is ~30x smaller
than float16 and drops the model's near-zero noise, so rainy forecasts can be
kept for a year (config.RAINY_RETENTION_DAYS) while dry ones go after
config.PREDICTION_RETENTION_DAYS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from radar_store import decode_mm, encode_mm


def save_forecast(path: Path, mm: np.ndarray) -> None:
    np.savez_compressed(path, codes=encode_mm(mm))


def load_forecast(path: Path) -> np.ndarray:
    """(n_out, G, G) float32 mm/h; also reads the older float16 'mm' files."""
    with np.load(path) as z:
        return decode_mm(z["codes"]) if "codes" in z.files else z["mm"].astype(np.float32)


def is_rainy(meta: dict | None, metrics: dict | None) -> bool:
    """Rain was forecast or observed: worth keeping and showing in the 'rainy only' picker."""
    forecast_px = (meta or {}).get("rain_px") or 0
    observed_px = (metrics or {}).get("obs_rain_px") or 0
    return max(forecast_px, observed_px) >= config.KEEP_RAIN_PX
