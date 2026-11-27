import numpy as np
import pytest

torch = pytest.importorskip("torch")      # also skips where Windows blocks torch's DLL

from forecaster import OnnxForecaster, coord_channels, self_test  # noqa: E402
from model import UNet, export_onnx, predict_mm  # noqa: E402


def test_coord_channels_match_the_model():
    ref = UNet._coords(torch.zeros(1, 12, 64, 64))[0].numpy()
    assert np.allclose(coord_channels(64), ref, atol=1e-6)


def test_onnx_export_matches_torch_in_opencv(tmp_path):
    torch.manual_seed(0)
    net = UNet(base=8, depth=3, norm="batch")
    # give BatchNorm non-trivial running stats, as after training
    net.train()
    with torch.no_grad():
        for _ in range(3):
            net(torch.rand(4, 12, 64, 64))
    net.eval()
    path = export_onnx(net, tmp_path / "m.onnx", grid=64)
    # rain in only a few channels: OpenCV 4.10 lost these when coords were a constant inside the graph
    inputs = np.zeros((12, 64, 64), np.float32)
    inputs[-3:, 20:40, 10:30] = 6.0
    ref = predict_mm(net, inputs, torch.device("cpu"))
    out = OnnxForecaster(path).predict(inputs)
    assert out.shape == ref.shape == (12, 64, 64)
    assert np.allclose(out, ref, rtol=1e-3, atol=1e-4)
    import onnx
    graph = onnx.load(str(path)).graph
    assert graph.input[0].type.tensor_type.shape.dim[1].dim_value == 14
    assert not any(n.op_type == "Concat" and graph.input[0].name in n.input for n in graph.node)
