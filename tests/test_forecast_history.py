import time

import numpy as np

import config
from common import local_str, write_json
from forecast_files import is_rainy, load_forecast, save_forecast


def test_forecast_roundtrip_is_compact_and_reads_old_files(tmp_path):
    rng = np.random.default_rng(0)
    mm = (rng.random((12, 256, 256)) * 0.004).astype(np.float32)        # model noise everywhere
    mm[:, 100:140, 80:120] = 7.5
    save_forecast(tmp_path / "new.npz", mm)
    back = load_forecast(tmp_path / "new.npz")
    assert back.dtype == np.float32 and back.shape == mm.shape
    assert np.allclose(back[:, 110, 100], 7.5, rtol=0.05) and back[:, 0, 0].max() == 0   # noise dropped
    assert (tmp_path / "new.npz").stat().st_size < 30_000
    np.savez_compressed(tmp_path / "old.npz", mm=mm.astype(np.float16))             # pre-change format
    assert np.allclose(load_forecast(tmp_path / "old.npz"), mm, atol=1e-2)


def test_is_rainy_uses_forecast_or_observed():
    assert not is_rainy({"rain_px": 3}, {"obs_rain_px": 5})
    assert is_rainy({"rain_px": config.KEEP_RAIN_PX}, None)
    assert is_rainy({"rain_px": 0}, {"obs_rain_px": 500})
    assert not is_rainy(None, None)


def make_forecast(t0: int, rain_px: int, obs_px: int | None, csi=None):
    folder = config.PRED_DIR / str(t0)
    folder.mkdir(parents=True)
    write_json(folder / "meta.json", {"t0": t0, "rain_px": rain_px, "valid_times": [t0 + 300 * k for k in range(1, 13)]})
    if obs_px is not None:
        write_json(folder / "metrics.json", {"valid_leads": 12, "obs_rain_px": obs_px,
                                             "scores": {"model": {"mean_csi": csi}}})
    return folder


def test_prune_keeps_rainy_forecasts_longer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRED_DIR", tmp_path / "pred")
    monkeypatch.setattr(config, "PREDICTION_RETENTION_DAYS", 7)
    monkeypatch.setattr(config, "RAINY_RETENTION_DAYS", 365)
    import predictor
    now = int(time.time())
    dry_old = make_forecast(now - 10 * 86400, 0, 0)
    rainy_old = make_forecast(now - 10 * 86400 + 300, 0, 400)
    rainy_ancient = make_forecast(now - 400 * 86400, 900, 900)
    dry_new = make_forecast(now - 3600, 0, 0)
    p = predictor.Predictor.__new__(predictor.Predictor)       # just the pruning state
    p.kept = set()
    p.prune()
    assert not dry_old.exists() and not rainy_ancient.exists()
    assert rainy_old.exists() and dry_new.exists()
    p.prune()                                                   # second pass uses the remembered set
    assert rainy_old.exists()


def test_history_api_lists_days_and_filters_rainy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRED_DIR", tmp_path / "pred")
    import web_viewer
    web_viewer._index.clear()
    now = int(time.time()) // 300 * 300
    old_day = now - 20 * 86400
    make_forecast(old_day, 0, 600, csi=0.31)
    make_forecast(old_day + 300, 0, 0, csi=None)
    make_forecast(now - 600, 0, None)                           # not scored yet
    client = web_viewer.app.test_client()
    days = client.get("/api/forecast-days").get_json()
    assert [d["date"] for d in days] == sorted({local_str(now - 600, "%Y-%m-%d"),
                                                local_str(old_day, "%Y-%m-%d")}, reverse=True)
    old = next(d for d in days if d["date"] == local_str(old_day, "%Y-%m-%d"))
    assert old["forecasts"] == 2 and old["rainy"] == 1 and old["best_csi"] == 0.31
    day = local_str(old_day, "%Y-%m-%d")
    every = client.get(f"/api/forecasts?date={day}").get_json()
    assert [r["t0"] for r in every] == [old_day + 300, old_day]                      # newest first
    rainy = client.get(f"/api/forecasts?date={day}&rainy=1").get_json()
    assert [r["t0"] for r in rainy] == [old_day] and rainy[0]["mean_csi"] == 0.31
    recent = client.get("/api/forecasts?hours=2").get_json()
    assert [r["t0"] for r in recent] == [now - 600] and recent[0]["verified"] is False
    make_forecast(now - 300, 0, None)                            # a new forecast appears
    assert len(client.get("/api/forecasts?hours=2").get_json()) == 2
