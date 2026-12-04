"""Scheduled, gated retraining (Windows Task Scheduler runs it nightly on the PC).

By default it improves the model benh-pi serves (models/pi_current.json):
1. downloads the latest rainy radar frames from the IMS archive;
2. does nothing unless enough new rain arrived since the last run (dry season);
3. fine-tunes the Pi model on all data;
4. keeps the result only if it beats the Pi's current model on the same
   validation windows (train.promote_if_better), then pushes it to the Pi
   (push_model.push: self-tested here and on the Pi, rolled back on failure);
5. copies data/status/retrain.json (latest outcome) and retrain_history.json
   (every run, plus the models that went live) to the Pi for the site.

    python retrain.py                    # respects the new-data threshold
    python retrain.py --force            # retrain regardless
    python retrain.py --target pc        # the PC's large model instead (no push)
    python retrain.py --log data/retrain.log   # append the log to a file (scheduled runs)
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from datetime import timedelta

import config
from common import local_str, read_json, setup_logging, write_json
from dataset import Q_RAIN, RAINY_GRID_PX
from forecaster import pointer_path, read_pointer
from radar_store import RadarStore, day_start, utc_day

log = logging.getLogger("retrain")
STATUS_FILE = config.STATUS_DIR / "retrain.json"
HISTORY_FILE = config.STATUS_DIR / "retrain_history.json"   # {"runs": [...], "models": {stem: {...}}}
HISTORY_KEYS = ("last_run", "last_run_local", "result", "reason", "new_rainy_frames", "checkpoint",
                "new_val_mean_csi", "current_val_mean_csi", "pushed_to_pi", "push_error")
MIN_NEW_RAINY_FRAMES = 36      # ~3 hours of rain


def new_rainy_frames(store: RadarStore, since: int) -> int:
    count, d, today = 0, utc_day(since), utc_day(int(time.time()))
    while d <= today:
        frames, present = store.load_day(d)
        start = day_start(d)
        for idx in range(len(present)):
            if present[idx] and start + idx * config.STEP > since:
                count += int((frames[idx] >= Q_RAIN).sum() >= RAINY_GRID_PX)
        d += timedelta(days=1)
    return count


def log_to_file(path: str) -> None:
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    root = logging.getLogger()
    if sys.stdout is None:            # pythonw (scheduled, no console)
        root.handlers.clear()
    root.addHandler(fh)


def record_history(status: dict) -> None:
    """Append a finished run (and a newly promoted model) to HISTORY_FILE."""
    hist = read_json(HISTORY_FILE, {}) or {}
    runs, models = hist.setdefault("runs", []), hist.setdefault("models", {})
    runs.append({k: status[k] for k in HISTORY_KEYS if status.get(k) is not None})
    if status.get("result") == "promoted" and status.get("checkpoint"):
        models[status["checkpoint"].rsplit(".", 1)[0]] = {
            "val_mean_csi": status.get("new_val_mean_csi"), "promoted_local": status["last_run_local"],
            "previous_val_mean_csi": status.get("current_val_mean_csi")}
    write_json(HISTORY_FILE, hist)


def publish_status(status: dict) -> None:
    """Best effort: show the outcome on the Pi's site (status strip and model history)."""
    write_json(STATUS_FILE, status)
    if status.get("result") != "running" and status.get("target") == "pi":
        record_history(status)
    try:
        from push_model import deploy_target, run
        target, path = deploy_target()
        files = [str(STATUS_FILE)] + ([str(HISTORY_FILE)] if HISTORY_FILE.exists() else [])
        run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *files,
             f"{target}:{path}/data/status/"])
    except Exception as e:
        log.warning("Could not copy the retrain status to the Pi: %s", e)


def push_to_pi(checkpoint: str, status: dict) -> None:
    from push_model import PushError, push
    try:
        status.update(push(config.MODELS_DIR / checkpoint))
        status["pushed_to_pi"] = True
    except (PushError, subprocess.SubprocessError, OSError) as e:
        status["pushed_to_pi"] = False
        status["push_error"] = str(e)
        log.warning("Pushing %s to the Pi failed: %s", checkpoint, e)


def main() -> None:
    setup_logging("retrain")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--target", choices=["pi", "pc"], default="pi", help="which model to improve")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--no-sync", action="store_true", help="skip downloading recent data from IMS first")
    ap.add_argument("--no-push", action="store_true", help="don't copy an improved model to the Pi")
    ap.add_argument("--log", help="also append the log to this file")
    a = ap.parse_args()
    if a.log:
        log_to_file(a.log)

    prev = read_json(STATUS_FILE, {}) or {}
    since = int(prev.get("data_until") or time.time() - 7 * 86400)
    now = int(time.time())
    pointer = config.PI_MODEL_FILE if a.target == "pi" else config.CURRENT_MODEL_FILE
    # data_until: newest data the model has learned from (moves only when training ran).
    # synced_until: how far the IMS download got (moves only when it succeeded). Both survive
    # missed nights, so a PC that was off catches up on everything at its next run.
    synced = int(prev.get("synced_until") or since)
    status = {"last_run": now, "last_run_local": local_str(now), "target": a.target,
              "data_until": prev.get("data_until"), "synced_until": prev.get("synced_until")}
    log.info("Retrain check for the %s model", a.target)

    init = pointer_path(pointer)
    if init is None:
        status.update(result="skipped", reason=f"no model in {pointer.name} - train one first")
        publish_status(status)
        log.info(status["reason"])
        return

    if a.target == "pi" and not a.no_push:     # a previous push failed or never happened: retry it
        info = read_pointer(pointer) or {}
        if info.get("file") != info.get("pushed_file"):
            log.info("The Pi is not running %s yet - pushing it", info.get("file"))
            push_to_pi(info["file"], status)

    if not a.no_sync:
        # The live fetcher runs on the Pi; bring this machine's archive up to date from IMS.
        from backfill import run as backfill_run
        start = min(synced, since, now - 2 * 86400)
        log.info("Syncing radar data since %s from the IMS archive", local_str(start))
        try:
            backfill_run(start, now, margin_h=3, rain_px=config.RAINY_PIXELS, all_frames=False)
        except Exception as e:
            log.exception("IMS sync failed")
            status.update(result="failed", reason=f"IMS download failed ({type(e).__name__}: {e}) - retrying next run")
            publish_status(status)
            return
        status["synced_until"] = now

    n_new = new_rainy_frames(RadarStore(), since)
    status["new_rainy_frames"] = n_new
    if n_new < MIN_NEW_RAINY_FRAMES and not a.force:
        status.update(result="skipped", reason=f"only {n_new} new rainy frames since {local_str(since)}")
        publish_status(status)
        log.info(status["reason"])
        return

    try:
        from train import train
    except ImportError as e:   # e.g. Windows Smart App Control blocking torch's DLL
        status.update(result="failed", reason=f"PyTorch could not load ({e}) - Smart App Control?")
        publish_status(status)
        log.error(status["reason"])
        return

    log.info("Retraining from %s (%d new rainy frames)", init.name, n_new)
    status.update(result="running")
    publish_status(status)
    try:
        decision = train(epochs=a.epochs, steps=500, lr=2e-4, patience=3, init=init,
                         tag="pi" if a.target == "pi" else "", pointer=pointer)
    except SystemExit as e:
        status.update(result="failed", reason=str(e))
        publish_status(status)
        return
    except Exception as e:
        log.exception("Training failed")
        status.update(result="failed", reason=f"{type(e).__name__}: {e}")
        publish_status(status)
        return
    status.update(result="promoted" if decision.get("promoted") else "kept_current",
                  data_until=now, **decision)
    if a.target == "pi" and decision.get("promoted") and not a.no_push:
        push_to_pi(decision["checkpoint"], status)
    publish_status(status)
    log.info("Retrain finished: %s", status["result"])


if __name__ == "__main__":
    main()
