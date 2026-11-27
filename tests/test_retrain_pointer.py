import json

import numpy as np
import pytest

import config
from forecaster import pointer_path, read_pointer


def test_pointer_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    ptr = tmp_path / "pi_current.json"
    assert pointer_path(ptr) is None and read_pointer(ptr) is None
    ptr.write_text(json.dumps({"file": "m.pt"}))
    assert pointer_path(ptr) is None                       # named file missing
    (tmp_path / "m.pt").write_bytes(b"x")
    assert pointer_path(ptr) == tmp_path / "m.pt"


def test_promote_if_better_uses_pointer_and_keeps_push_record(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    ptr = tmp_path / "pi_current.json"
    (tmp_path / "old.pt").write_bytes(b"x")
    ptr.write_text(json.dumps({"file": "old.pt", "pushed_file": "old.pt", "pushed_at": 1}))

    class S:
        def __init__(self, v):
            self.v = v

        def mean_csi(self):
            return self.v
    scores = iter([0.30, 0.25])                            # new, then current
    monkeypatch.setattr(train, "evaluate_model", lambda tl, starts, model: S(next(scores)))
    monkeypatch.setattr(train, "load_checkpoint", lambda p, dev: (object(), {"grid": config.GRID}))
    d = train.promote_if_better(tmp_path / "new.pt", object(), None, np.arange(3), pointer=ptr)
    assert d["promoted"] and d["current_val_mean_csi"] == 0.25
    info = read_pointer(ptr)
    assert info["file"] == "new.pt" and info["pushed_file"] == "old.pt"   # retrain will push it
    assert not (tmp_path / "current.json").exists()                       # PC pointer untouched


def _run_retrain(tmp_path, monkeypatch, prev, sync_fails=False):
    import sys
    import backfill
    import retrain
    from common import read_json, write_json
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "PI_MODEL_FILE", tmp_path / "pi_current.json")
    (tmp_path / "m.pt").write_bytes(b"x")
    write_json(config.PI_MODEL_FILE, {"file": "m.pt", "pushed_file": "m.pt"})
    monkeypatch.setattr(retrain, "STATUS_FILE", tmp_path / "retrain.json")
    if prev:
        write_json(retrain.STATUS_FILE, prev)
    monkeypatch.setattr(retrain, "publish_status", lambda st: write_json(retrain.STATUS_FILE, st))
    monkeypatch.setattr(retrain, "new_rainy_frames", lambda store, since: 0)
    monkeypatch.setattr(retrain, "RadarStore", lambda: None)
    calls = []

    def fake_run(t_from, t_to, **kw):
        calls.append(t_from)
        if sync_fails:
            raise ConnectionError("IMS down")
    monkeypatch.setattr(backfill, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["retrain.py"])
    retrain.main()
    return calls, read_json(retrain.STATUS_FILE)


def test_retrain_catches_up_after_the_pc_was_off(tmp_path, monkeypatch):
    import time
    ten_days_ago = int(time.time()) - 10 * 86400
    calls, st = _run_retrain(tmp_path, monkeypatch, {"data_until": ten_days_ago, "synced_until": ten_days_ago})
    assert calls == [ten_days_ago]                          # downloads the whole missed stretch
    assert st["result"] == "skipped" and st["synced_until"] > ten_days_ago
    assert st["data_until"] == ten_days_ago                 # nothing learned yet: keep counting from there


def test_failed_download_is_retried_next_run(tmp_path, monkeypatch):
    import time
    ten_days_ago = int(time.time()) - 10 * 86400
    calls, st = _run_retrain(tmp_path, monkeypatch, {"data_until": ten_days_ago, "synced_until": ten_days_ago},
                             sync_fails=True)
    assert st["result"] == "failed" and "IMS download failed" in st["reason"]
    assert st["synced_until"] == ten_days_ago
