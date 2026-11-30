"""GPU limiter (rules in docs/gpu.md), ported from the Liga project.

The machine is also used remotely, so no computation in this project runs the card flat out:

  1. memory: the torch allocator is capped at MEM_GB (5.5 GB; + CUDA context ~0.5 GB = ~6 GB per process),
     set when CUDA initialises -> going over is an out-of-memory error, not a full card;
  2. load: after every GPU step a pause, so the card computes on average at most DUTY (60%) of the time;
  3. sensors (nvidia-smi every SENSE_S s) are only a SIGNAL, card / fan settings are never changed:
     fan >= FAN_HOT % or temp >= TEMP_HOT -> cooling mode (DUTY_COOL) until <= FAN_OK / TEMP_OK;
     temp >= TEMP_STOP or fan >= FAN_STOP -> pause until TEMP_OK.

install() runs on `import nutrition5k` and hooks every torch optimizer step (also Lightning).
Loops without an optimizer (prediction, evaluation): call gpu.tick() after each batch.
Env vars: BIO_GPU_DUTY (1.0 = no pauses), BIO_GPU_MEM_GB (0 = no cap).
"""

import os
import subprocess
import sys
import time

DUTY = float(os.environ.get("BIO_GPU_DUTY", "0.6"))
DUTY_COOL = 0.4
MEM_GB = float(os.environ.get("BIO_GPU_MEM_GB", "5.5"))
SENSE_S = 5.0
FAN_HOT, TEMP_HOT = 65, 78  # enter cooling mode
FAN_OK, TEMP_OK = 55, 72  # leave cooling mode / end of pause
FAN_STOP, TEMP_STOP = 85, 84  # pause
MAX_PAUSE = 2.0  # s - longer work between ticks is not a GPU step (data loading etc.)
CHUNK_S = 1.0  # s of GPU work collected before one pause: sub-second pauses are invisible to nvidia-smi

_last = None
_installed = False
_state = {"mode": "normal", "sensed": 0.0, "mem_set": False, "work": 0.0}


def _log(msg):
    print(f"[gpu] {msg}", file=sys.stderr, flush=True)


def sensors():
    """-> dict temp (C), fan (%), util (%), mem_used (MB), or None without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        temp, fan, util, mem = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"temp": temp, "fan": fan, "util": util, "mem_used": mem}
    except Exception:  # noqa: BLE001 - missing sensors must not stop the computation
        return None


def _limit_memory():
    if _state["mem_set"] or MEM_GB <= 0:
        return
    try:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, MEM_GB / total), 0)
        _state["mem_set"] = True
    except Exception:  # noqa: BLE001
        pass


def _check_sensors():
    """Every SENSE_S s: normal / cooling / pause mode from temperature and fan speed."""
    now = time.time()
    if now - _state["sensed"] < SENSE_S:
        return
    _state["sensed"] = now
    s = sensors()
    if s is None:
        return
    mode = _state["mode"]
    if s["temp"] >= TEMP_STOP or s["fan"] >= FAN_STOP:
        _log(f"pause: {s['temp']:.0f} C, fan {s['fan']:.0f}% - waiting for <= {TEMP_OK} C")
        while True:
            time.sleep(SENSE_S)
            s = sensors()
            if s is None or s["temp"] <= TEMP_OK:
                break
        _state["mode"] = "cool"
        _state["sensed"] = time.time()
        return
    if s["fan"] >= FAN_HOT or s["temp"] >= TEMP_HOT:
        new = "cool"
    elif s["fan"] <= FAN_OK and s["temp"] <= TEMP_OK:
        new = "normal"
    else:
        new = mode  # hysteresis
    if new != mode:
        _log(f"{'cooling' if new == 'cool' else 'normal'} mode: {s['temp']:.0f} C, fan {s['fan']:.0f}%")
    _state["mode"] = new


def tick():
    """Call after a GPU step. Once ~CHUNK_S s of work has collected, pause work * (1 / duty - 1);
    duty depends on the sensors."""
    global _last
    if DUTY >= 1.0:
        return
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            _limit_memory()
            torch.cuda.synchronize()  # real GPU work time, not just queueing
    except Exception:  # noqa: BLE001
        pass
    _check_sensors()
    duty = DUTY_COOL if _state["mode"] == "cool" else DUTY
    now = time.perf_counter()
    if _last is not None:
        work = now - _last
        if work < MAX_PAUSE * duty / (1 - duty):
            _state["work"] += work
        if _state["work"] >= CHUNK_S:
            time.sleep(_state["work"] * (1.0 / duty - 1.0))
            _state["work"] = 0.0
    _last = time.perf_counter()


def install():
    """Once per process: memory cap at CUDA start + tick() after every step of every torch optimizer."""
    global _installed
    if _installed:
        return
    try:
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
    except Exception:  # noqa: BLE001 - no torch: nothing to limit
        return
    try:
        torch.cuda._lazy_call(_limit_memory)  # runs at CUDA init (before the first allocation)
    except Exception:  # noqa: BLE001
        pass
    if DUTY < 1.0:
        register_optimizer_step_post_hook(lambda opt, args, kwargs: tick())
    _installed = True
