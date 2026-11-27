import numpy as np

import config
from forecaster import coord_channels, self_test


class Fake:
    def __init__(self, fn):
        self.fn = fn

    def predict(self, x):
        return self.fn(x)


def test_self_test_passes_a_sane_model():
    assert self_test(Fake(lambda x: np.repeat(x[-1:], config.N_OUT, axis=0)), grid=64) is None


def test_self_test_catches_a_model_that_sees_no_rain():
    msg = self_test(Fake(lambda x: np.full((config.N_OUT, 64, 64), 0.002, np.float32)), grid=64)
    assert msg and "no rain" in msg


def test_self_test_catches_runtime_errors_and_bad_shapes():
    def boom(x):
        raise RuntimeError("layer failed")
    assert "layer failed" in self_test(Fake(boom), grid=64)
    assert "shape" in self_test(Fake(lambda x: x[:3]), grid=64)


def test_coord_channels_range_and_orientation():
    c = coord_channels(8)
    assert c.shape == (2, 8, 8) and c.dtype == np.float32
    assert c[0, 0, 0] == -1 and c[0, -1, 0] == 1 and c[1, 0, -1] == 1   # rows, then columns
