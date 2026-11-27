"""Run the promoted model, with or without PyTorch.

models/current.json names the live model file:
* ``*.pt``   - PyTorch checkpoint (the training PC; uses the GPU if there is one)
* ``*.onnx`` - exported model run by OpenCV DNN, no PyTorch needed (benh-pi)

This module must not import torch at top level: the Pi has no PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import config


def read_pointer(pointer: Path | None = None) -> dict | None:
    """Contents of a model pointer file (default models/current.json)."""
    try:
        return json.loads(Path(pointer or config.CURRENT_MODEL_FILE).read_text())
    except (OSError, ValueError):
        return None


def current_model_info() -> dict | None:
    return read_pointer(config.CURRENT_MODEL_FILE)


def pointer_path(pointer: Path | None = None) -> Path | None:
    """Model file named by a pointer file, or None if unset or missing."""
    info = read_pointer(pointer)
    if not info or "file" not in info:
        return None
    p = config.MODELS_DIR / info["file"]
    return p if p.exists() else None


def current_model_path() -> Path | None:
    """Path of the promoted model from models/current.json, or None."""
    return pointer_path(config.CURRENT_MODEL_FILE)


def coord_channels(grid: int) -> np.ndarray:
    """(2, G, G) float32 row/column coordinates in [-1, 1], exactly as model.UNet._coords."""
    lin = np.linspace(-1, 1, grid, dtype=np.float32)
    return np.stack([np.repeat(lin[:, None], grid, axis=1), np.repeat(lin[None, :], grid, axis=0)])


def self_test(forecaster, grid: int = config.GRID) -> str | None:
    """None if the model forecasts rain for an obviously rainy input, else what went wrong.

    Catches runtime-specific breakage (e.g. an OpenCV version that misreads the
    model) that tests on the training PC cannot see.
    """
    frames = np.zeros((config.N_IN, grid, grid), np.float32)
    c, h = grid // 2, max(4, grid // 10)
    frames[:, c - h:c + h, c - h:c + h] = 8.0                 # a steady 8 mm/h storm in the middle
    try:
        out = forecaster.predict(frames)
    except Exception as e:  # noqa: BLE001 - any runtime failure is a failed self-test
        return f"{type(e).__name__}: {e}"
    if out.shape != (config.N_OUT, grid, grid) or not np.isfinite(out).all():
        return f"bad output shape/values {out.shape}"
    wet = int((out[0] >= 0.5).sum())
    if wet < (2 * h) ** 2 // 4:
        return f"forecasts no rain for a rainy input (max {float(out[0].max()):.3f} mm/h at 5 min)"
    return None


class OnnxForecaster:
    """OpenCV DNN runner for an exported model (works on 32-bit ARM).

    Input contract (model.export_onnx): 1 x (N_IN + 2) x G x G, the frames as
    log1p(mm/h) followed by the two coordinate channels.
    """

    def __init__(self, path: Path):
        import cv2
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.device = "cpu (OpenCV DNN)"
        self._coords: dict[int, np.ndarray] = {}

    def predict(self, inputs_mm: np.ndarray) -> np.ndarray:
        """(n_in, G, G) mm/h -> (n_out, G, G) mm/h."""
        g = inputs_mm.shape[-1]
        if g not in self._coords:
            self._coords[g] = coord_channels(g)
        frames = np.log1p(np.clip(inputs_mm, 0, None)).astype(np.float32)
        x = np.concatenate([frames, self._coords[g]])[None]
        self.net.setInput(np.ascontiguousarray(x))
        y = self.net.forward()
        return np.clip(np.expm1(y[0]), 0, None).astype(np.float32)


class TorchForecaster:
    def __init__(self, path: Path):
        from model import device, load_checkpoint
        self.dev = device()
        self.model, self.meta = load_checkpoint(path, self.dev)
        self.device = str(self.dev)

    def predict(self, inputs_mm: np.ndarray) -> np.ndarray:
        from model import predict_mm
        return predict_mm(self.model, inputs_mm, self.dev)


def load_forecaster(path: Path):
    """(forecaster, grid) for a .pt or .onnx model file."""
    path = Path(path)
    if path.suffix == ".onnx":
        info = current_model_info() or {}
        return OnnxForecaster(path), int(info.get("grid", config.GRID))
    f = TorchForecaster(path)
    return f, f.meta.get("grid")
