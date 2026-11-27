"""Copy a trained Pi-compatible model to benh-pi and make it the live model there.

    python push_model.py                    # the model in models/pi_current.json
    python push_model.py models/x.pt        # a specific checkpoint (also becomes pi_current)

The model must use norm='batch' (OpenCV DNN can run it); its .onnx export is
created if missing.  Safety:
* the ONNX file must pass forecaster.self_test here before it is copied;
* the Pi's models/current.json is swapped atomically, keeping current.json.prev;
* the Pi's predictor then self-tests it too - if it refuses the model, the
  previous one is restored and this script fails.
Target host/path come from .claude/deploy.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import config
from common import local_str, read_json, setup_logging, write_json
from forecaster import pointer_path, read_pointer

log = logging.getLogger("push_model")
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0   # scheduled runs have no console
CONFIRM_SECONDS = 240          # predictor polls every 30 s; loading + self-test + a forecast take ~30 s


class PushError(RuntimeError):
    pass


def deploy_target() -> tuple[str, str]:
    cfg = read_json(config.PROJECT_DIR / ".claude" / "deploy.json") or {}
    return f"{cfg.get('user', 'benh')}@{cfg.get('host', 'benh-pi')}", cfg.get("path", "~/Weather")


def run(cmd: list[str], capture: bool = False) -> str:
    log.info("$ %s", " ".join(cmd))
    r = subprocess.run(cmd, check=True, timeout=300, text=True, creationflags=NO_WINDOW,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                       stderr=subprocess.PIPE)
    return r.stdout if capture else ""


def ssh(target: str, command: str, capture: bool = False) -> str:
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", target, command], capture)


def wait_for_pi(target: str, path: str, stem: str, since: int) -> dict:
    """The Pi predictor's status once it has loaded `stem` (or {} on timeout)."""
    deadline = time.time() + CONFIRM_SECONDS
    while time.time() < deadline:
        time.sleep(20)
        try:
            st = json.loads(ssh(target, f"cat {path}/data/status/predictor.json", capture=True))
        except (subprocess.SubprocessError, ValueError):
            continue
        if st.get("model") == stem and st.get("updated_at", 0) >= since:
            return st
    return {}


def push(ckpt: Path) -> dict:
    """Ship `ckpt` to the Pi. Returns a summary; raises PushError if it can't be made live."""
    from forecaster import OnnxForecaster, self_test
    from model import export_onnx, load_checkpoint

    model, meta = load_checkpoint(ckpt, "cpu")
    if model.hparams.get("norm") != "batch":
        raise PushError(f"{ckpt.name} uses norm={model.hparams.get('norm')!r}; the Pi needs a --norm batch model.")
    onnx = ckpt.with_suffix(".onnx")
    if not onnx.exists():
        export_onnx(model, onnx, meta["grid"])
    fault = self_test(OnnxForecaster(onnx), meta["grid"])
    if fault:
        raise PushError(f"{onnx.name} failed the self-test here: {fault}")

    target, path = deploy_target()
    val = (meta.get("val") or {}).get("mean_csi")
    now = int(time.time())
    current = {"file": onnx.name, "grid": meta["grid"], "source_checkpoint": ckpt.name,
               "promoted_at": now, "promoted_local": local_str(now), "val_mean_csi": val}
    with tempfile.TemporaryDirectory() as tmp:
        cur = Path(tmp) / "current.json.new"
        cur.write_text(json.dumps(current, indent=2))
        ssh(target, f"mkdir -p {path}/models")
        run(["scp", "-q", "-o", "BatchMode=yes", str(onnx), str(cur), f"{target}:{path}/models/"])
        ssh(target, f"cd {path}/models && cp -p current.json current.json.prev 2>/dev/null; "
                    f"mv current.json.new current.json")

    st = wait_for_pi(target, path, onnx.stem, now)
    if not st:
        log.warning("The Pi didn't confirm loading %s within %d s (forecasts paused?) - leaving it in place",
                    onnx.name, CONFIRM_SECONDS)
    elif str(st.get("detail") or "").startswith("model self-test failed"):
        ssh(target, f"cd {path}/models && mv current.json.prev current.json")
        raise PushError(f"the Pi rejected {onnx.name} ({st['detail']}); restored the previous model")
    else:
        log.info("The Pi loaded %s and passed its self-test (state %s)", onnx.name, st.get("state"))

    prev = read_pointer(config.PI_MODEL_FILE) or {}
    write_json(config.PI_MODEL_FILE, {**prev, "file": ckpt.name, "pushed_file": ckpt.name, "pushed_at": now,
                                      "pushed_local": local_str(now), "val_mean_csi": val,
                                      "confirmed_on_pi": bool(st)})
    log.info("Pi now serves %s (val mean CSI %s)", onnx.name, val)
    return {"pushed": ckpt.name, "confirmed_on_pi": bool(st)}


def main() -> None:
    setup_logging("push_model")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="a .pt checkpoint (default: models/pi_current.json)")
    a = ap.parse_args()
    ckpt = Path(a.checkpoint) if a.checkpoint else pointer_path(config.PI_MODEL_FILE)
    if ckpt is None or not ckpt.exists():
        sys.exit("No checkpoint to push (train a Pi model first: train.py --norm batch --base 16 --tag pi).")
    try:
        push(ckpt)
    except (PushError, subprocess.SubprocessError) as e:
        sys.exit(f"Push failed: {e}")


if __name__ == "__main__":
    main()
