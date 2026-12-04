import json
import time

import config
from common import write_json


def ledger_line(t0, model, obs_px, hits):
    """One ledger entry: `hits` cells right at every lead/threshold, 10 missed, 10 false alarms."""
    counts = {"thresholds": [0.5, 2.0, 5.0], "hits": [[hits] * 3] * 12, "misses": [[10] * 3] * 12,
              "false_alarms": [[10] * 3] * 12, "abs_err": [0.0] * 12, "pixels": [65536] * 12, "forecasts": 1}
    flow = {**counts, "hits": [[10] * 3] * 12}
    return json.dumps({"t0": t0, "model": model, "valid_leads": 12, "obs_rain_px": obs_px,
                       "counts": {"model": counts, "optflow": flow, "persistence": flow}})


def test_retrain_records_finished_runs_and_promoted_models(tmp_path, monkeypatch):
    import retrain
    monkeypatch.setattr(retrain, "STATUS_FILE", tmp_path / "retrain.json")
    monkeypatch.setattr(retrain, "HISTORY_FILE", tmp_path / "retrain_history.json")
    monkeypatch.setattr("push_model.deploy_target", lambda: ("nobody@nowhere.invalid", "~/x"))
    monkeypatch.setattr("push_model.run", lambda cmd, capture=False: "")
    base = {"target": "pi", "last_run": 100, "last_run_local": "2026-12-05 03:00"}
    retrain.publish_status({**base, "result": "running"})                       # not a finished run
    retrain.publish_status({**base, "result": "skipped", "new_rainy_frames": 4, "reason": "only 4"})
    retrain.publish_status({**base, "result": "promoted", "checkpoint": "nowcast_20261205_030000_pi.pt",
                            "new_val_mean_csi": 0.27, "current_val_mean_csi": 0.26, "pushed_to_pi": True,
                            "data_until": 5})
    hist = json.loads((tmp_path / "retrain_history.json").read_text())
    assert [r["result"] for r in hist["runs"]] == ["skipped", "promoted"]
    assert "data_until" not in hist["runs"][1]
    assert hist["models"]["nowcast_20261205_030000_pi"]["val_mean_csi"] == 0.27


def test_model_history_api(tmp_path, monkeypatch):
    import web_viewer
    monkeypatch.setattr(config, "STATUS_DIR", tmp_path / "status")
    monkeypatch.setattr(config, "CURRENT_MODEL_FILE", tmp_path / "current.json")
    monkeypatch.setattr(web_viewer, "LEDGER_FILE", tmp_path / "ledger.jsonl")
    web_viewer._ledger_cache.clear()
    web_viewer._versions_cache.clear()
    now = int(time.time())
    old, new = "nowcast_20261111_162157_pi", "nowcast_20261201_030558_pi"
    (tmp_path / "ledger.jsonl").write_text("\n".join([
        ledger_line(now - 9000, old, 500, 10),       # rainy, same as flow
        ledger_line(now - 8700, old, 3, 0),          # dry: counted, not scored
        ledger_line(now - 600, new, 500, 30)]) + "\n")
    write_json(config.CURRENT_MODEL_FILE, {"file": new + ".onnx"})
    write_json(config.STATUS_DIR / "retrain_history.json", {
        "runs": [{"last_run": 1, "result": "skipped"}, {"last_run": 2, "result": "promoted"}],
        "models": {new: {"val_mean_csi": 0.2601}, old: {"val_mean_csi": 0.2577, "note": "first"}}})
    h = web_viewer.app.test_client().get("/api/model-history").get_json()
    assert h["current"] == new and [r["last_run"] for r in h["runs"]] == [2, 1]
    cur, prev = h["versions"]
    assert cur["model"] == new and cur["current"] and cur["val_mean_csi"] == 0.2601
    assert cur["csi"]["model"] > cur["csi"]["optflow"]
    assert prev["forecasts"] == 2 and prev["rainy"] == 1 and prev["note"] == "first"
    assert abs(prev["csi"]["model"] - prev["csi"]["optflow"]) < 1e-9
