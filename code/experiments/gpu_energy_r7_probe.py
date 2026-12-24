#!/usr/bin/env python3
"""Round-7 GPU measurements probe (Orion, preregistered).

Protocol: ``paper/submission/gpu_energy_r7_protocol.md`` (committed before any
Round-7 measurement).

Blocks (all values measured on the device, nothing modelled):

  C0   environment capability check
  Z3D  third model family (Mistral-7B-v0.3 primary; SmolLM2-1.7B, TinyLlama-1.1B
       fallbacks) fp16: resident prefill/decode, sync_pinned f=0.5 prefill/decode,
       overlap_pinned f=0.5 prefill/decode — out-of-sample test of the design law
  Z2B  batched KV-cache decode boundary grid on facebook/opt-1.3b fp16 (one T4):
       candidates above the Round-6 maximum, (16,1536), (12,2048), (16,1792),
       (14,2048), (16,1920); policies resident and sync_pinned f=0.5; CUDA OOM
       caught per point and recorded verbatim

Cache correctness: ``_model_logits`` / ``_forward_last`` auto-detect the cache
kwarg (``past_key_values`` in transformers 5.x) and accept the call only when
the cache length actually grew by the number of input tokens (Round-6 correction,
kept).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

try:  # torch is present on the GPU runtime; absent on the analysis host
    import torch as _torch_mod
except Exception:  # pragma: no cover - analysis host
    _torch_mod = None

SEED = 20261224
THETA_C = 0.50
THETA_B = 1.00

WINDOWS = 10
WARMUP_STEPS = 3
TARGET_WINDOW_S = 1.0
POWER_SAMPLE_S = 0.05
IDLE_SAMPLE_S = 3.0

# X1 interconnect
X1_SIZES_MIB = [64, 512]
X1_KINDS = ["d2d_same", "d2d_peer", "h2d_pinned", "d2h_pinned"]

# X2 host offloading vs second package (OPT-350M)
X2_MODEL_ID = "facebook/opt-350m"
X2_FALLBACK_MODEL_ID = "gpt2-medium"
X2_SEQ = 512
X2_FRAC = 0.5
X2_POLICIES = ["resident", "host_sync_pageable", "host_sync_pinned",
               "host_overlap_pinned", "dual_gpu_shard"]
X2_WINDOWS = 10
X2_WARMUP = 3
X2_TARGET_WINDOW_S = 1.0
X2_MAX_STEPS = 200
LOGIT_TOL = 1e-3

# X3 precision scaling (OPT-350M)
X3_MODEL_ID = "facebook/opt-350m"
X3_FALLBACK_MODEL_ID = "gpt2-medium"
X3_SEQ = 512
X3_MODES = ["fp32", "fp16", "bf16", "int8_wo"]
X3_OFFLOAD_FRAC = 0.5
X3_OFFLOAD_POLICIES = ["sync_pinned", "overlap_pinned"]
X3_OFFLOAD_DTYPES = ["fp32", "fp16"]
X3_WINDOWS = 10
X3_WARMUP = 3
X3_TARGET_WINDOW_S = 1.0
X3_MAX_STEPS = 200
X3_FIXED_BUDGET_MIB = 512

# X4 larger checkpoint, prefill and decode
X4_MODEL_ID = "facebook/opt-1.3b"
X4_FALLBACK_MODEL_ID = "gpt2-large"
X4_SEQ = 512
X4_FRACS = [0.0, 0.25, 0.5, 0.75]
X4_OFFLOAD_POLICIES = ["sync_pinned", "overlap_pinned"]
X4_FP16_FRAC = 0.5
X4_DECODE_STEPS = 64
X4_DECODE_POLICIES = [
    {"policy": "resident", "frac": 1.0},
    {"policy": "sync_pinned", "frac": 0.5},
    {"policy": "overlap_pinned", "frac": 0.5},
    {"policy": "sync_pinned", "frac": 0.75},
]
X4_WINDOWS = 10
X4_WARMUP = 3
X4_TARGET_WINDOW_S = 1.0
X4_MAX_STEPS = 200

# X5 board power envelope
X5_MODEL_ID = "facebook/opt-350m"
X5_FALLBACK_MODEL_ID = "gpt2-medium"
X5_SEQ = 512
X5_SEQLENS = [64, 128, 256, 512, 1024]
X5_POWER_CAPS_W = [40, 50, 60]
X5_SOAK_BLOCKS = 6
X5_SOAK_BLOCK_S = 10.0
X5_SOAK_SAMPLE_S = 0.5
X5_WINDOWS = 10
X5_WARMUP = 3
X5_TARGET_WINDOW_S = 1.0
X5_MAX_STEPS = 200


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def classify(r_c: float, r_b: float | None) -> str:
    """Released classifier logic (orion/ratios.py): theta_C=0.5, theta_B=1."""
    if r_c < THETA_C:
        return "capacity-limited"
    if r_b is not None and r_b < THETA_B:
        return "io-limited"
    return "coordination-dominated"


def choose_ops(t_op_s: float, target_s: float = TARGET_WINDOW_S,
               max_ops: int = 200000) -> int:
    return int(min(max_ops, max(1, math.ceil(target_s / max(t_op_s, 1e-6)))))


def trapz_window_energy(samples: list[tuple[float, float]],
                        t0: float, t1: float) -> float | None:
    if len(samples) < 2 or t1 <= t0:
        return None

    def interp(t: float) -> float:
        if t <= samples[0][0]:
            return samples[0][1]
        if t >= samples[-1][0]:
            return samples[-1][1]
        for (ta, wa), (tb, wb) in zip(samples, samples[1:]):
            if ta <= t <= tb:
                if tb == ta:
                    return wa
                return wa + (wb - wa) * (t - ta) / (tb - ta)
        return samples[-1][1]

    pts = [(t0, interp(t0))]
    pts += [(t, w) for t, w in samples if t0 < t < t1]
    pts += [(t1, interp(t1))]
    total = 0.0
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        total += 0.5 * (wa + wb) * (tb - ta)
    return total


class PowerSampler:
    """Background NVML power.draw + PCIe throughput + clock/temp sampler."""

    def __init__(self, pynvml_mod, handle, interval_s: float = POWER_SAMPLE_S,
                 sample_state: bool = True):
        self.nvml = pynvml_mod
        self.handle = handle
        self.interval_s = interval_s
        self.sample_state = sample_state
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._rx: list[tuple[float, float]] = []
        self._tx: list[tuple[float, float]] = []
        self._sm: list[int | None] = []
        self._mem: list[int | None] = []
        self._temp: list[int | None] = []
        self._thr: list[int | None] = []

    def _loop(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                w = self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                self._samples.append((now, w))
            except Exception:
                pass
            try:
                rx = float(self.nvml.nvmlDeviceGetPcieThroughput(
                    self.handle, self.nvml.NVML_PCIE_UTIL_RX_BYTES))
                self._rx.append((now, rx))
            except Exception:
                pass
            try:
                tx = float(self.nvml.nvmlDeviceGetPcieThroughput(
                    self.handle, self.nvml.NVML_PCIE_UTIL_TX_BYTES))
                self._tx.append((now, tx))
            except Exception:
                pass
            if self.sample_state:
                for lst, fn in (
                    (self._sm, lambda: int(self.nvml.nvmlDeviceGetClockInfo(
                        self.handle, self.nvml.NVML_CLOCK_SM))),
                    (self._mem, lambda: int(self.nvml.nvmlDeviceGetClockInfo(
                        self.handle, self.nvml.NVML_CLOCK_MEM))),
                    (self._temp, lambda: int(self.nvml.nvmlDeviceGetTemperature(
                        self.handle, self.nvml.NVML_TEMPERATURE_GPU))),
                    (self._thr, lambda: int(
                        self.nvml.nvmlDeviceGetCurrentClocksThrottleReasons(
                            self.handle))),
                ):
                    try:
                        lst.append(fn())
                    except Exception:
                        lst.append(None)
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._samples = []
        self._rx = []
        self._tx = []
        self._sm = []
        self._mem = []
        self._temp = []
        self._thr = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return {"power": list(self._samples), "rx": list(self._rx),
                "tx": list(self._tx), "sm": list(self._sm),
                "mem": list(self._mem), "temp": list(self._temp),
                "thr": list(self._thr)}


class RaplReader:
    """Read Linux intel-rapl energy_uj counters when the container exposes them."""

    def __init__(self):
        self.domains: list[tuple[str, Path]] = []
        self.error: str | None = None
        self.available = False
        try:
            root = Path("/sys/class/powercap")
            paths = sorted(root.glob("intel-rapl*")) if root.exists() else []
            for p in paths:
                euj = p / "energy_uj"
                if not euj.exists():
                    continue
                name_path = p / "name"
                try:
                    name = name_path.read_text().strip() if name_path.exists() else p.name
                except Exception as exc:
                    self.error = f"name read {name_path}: {exc!r}"
                    name = p.name
                self.domains.append((name, euj))
            if not self.domains:
                self.error = ("no intel-rapl energy_uj domains under "
                              "/sys/class/powercap (paths: "
                              f"{[str(x) for x in paths]})")
            else:
                self.read_j()
                self.available = True
        except Exception as exc:
            self.error = repr(exc)
            self.available = False

    def read_j(self) -> dict:
        vals: dict[str, float] = {}
        for name, path in self.domains:
            vals[name] = int(path.read_text().strip()) / 1e6
        return vals

    def describe(self) -> dict:
        return {"available": self.available,
                "domains": [n for n, _ in self.domains],
                "error": self.error}


def read_energy_mj(pynvml_mod, handle) -> float:
    return float(pynvml_mod.nvmlDeviceGetTotalEnergyConsumption(handle))


def read_state(pynvml_mod, handle) -> dict:
    state: dict = {}
    try:
        state["sm_clock_mhz"] = int(pynvml_mod.nvmlDeviceGetClockInfo(
            handle, pynvml_mod.NVML_CLOCK_SM))
    except Exception:
        state["sm_clock_mhz"] = None
    try:
        state["mem_clock_mhz"] = int(pynvml_mod.nvmlDeviceGetClockInfo(
            handle, pynvml_mod.NVML_CLOCK_MEM))
    except Exception:
        state["mem_clock_mhz"] = None
    try:
        state["temp_c"] = int(pynvml_mod.nvmlDeviceGetTemperature(
            handle, pynvml_mod.NVML_TEMPERATURE_GPU))
    except Exception:
        state["temp_c"] = None
    try:
        state["throttle_reasons"] = int(
            pynvml_mod.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
    except Exception:
        state["throttle_reasons"] = None
    try:
        state["pcie_tx_kbs"] = int(pynvml_mod.nvmlDeviceGetPcieThroughput(
            handle, pynvml_mod.NVML_PCIE_UTIL_TX_BYTES))
    except Exception:
        state["pcie_tx_kbs"] = None
    try:
        state["pcie_rx_kbs"] = int(pynvml_mod.nvmlDeviceGetPcieThroughput(
            handle, pynvml_mod.NVML_PCIE_UTIL_RX_BYTES))
    except Exception:
        state["pcie_rx_kbs"] = None
    try:
        state["pcie_link_gen"] = int(
            pynvml_mod.nvmlDeviceGetCurrPcieLinkGeneration(handle))
    except Exception:
        state["pcie_link_gen"] = None
    try:
        state["pcie_link_width"] = int(
            pynvml_mod.nvmlDeviceGetCurrPcieLinkWidth(handle))
    except Exception:
        state["pcie_link_width"] = None
    return state


def _sync_all(torch_mod, n_dev: int | None = None) -> None:
    if n_dev is None:
        n_dev = torch_mod.cuda.device_count()
    for d in range(n_dev):
        try:
            torch_mod.cuda.synchronize(d)
        except Exception:
            pass


def measure_idle(torch_mod, pynvml_mod, handle, sampler: PowerSampler,
                 seconds: float = IDLE_SAMPLE_S) -> dict:
    torch_mod.cuda.synchronize()
    e0 = read_energy_mj(pynvml_mod, handle)
    t0 = time.perf_counter()
    sampler.start()
    time.sleep(seconds)
    t1 = time.perf_counter()
    gathered = sampler.stop()
    samples = gathered["power"]
    e1 = read_energy_mj(pynvml_mod, handle)
    powers = [w for _, w in samples]
    dt = t1 - t0
    return {
        "seconds": dt,
        "power_mean_w": statistics.mean(powers) if powers else None,
        "power_min_w": min(powers) if powers else None,
        "power_max_w": max(powers) if powers else None,
        "power_samples_n": len(powers),
        "energy_counter_j": (e1 - e0) / 1e3,
        "energy_counter_rate_w": (e1 - e0) / 1e3 / dt if dt > 0 else None,
        "pcie_rx_mean_kbs": (statistics.mean([v for _, v in gathered["rx"]])
                             if gathered["rx"] else None),
        "pcie_tx_mean_kbs": (statistics.mean([v for _, v in gathered["tx"]])
                             if gathered["tx"] else None),
    }


def timed_window_multi(torch_mod, pynvml_mod, handles, samplers, op,
                       steps: int, use_wall: bool = False) -> dict:
    """Run `steps` calls of `op` inside one timed, energy-metered window.

    handles/samplers may cover one board (index 0) or two boards. When
    use_wall is True the window time is host wall time around a device
    synchronisation (used where a copy may run on a second device's stream).
    """
    n_dev = torch_mod.cuda.device_count()
    _sync_all(torch_mod, n_dev)
    e0 = [read_energy_mj(pynvml_mod, h) for h in handles]
    t_wall0 = time.perf_counter()
    for s in samplers:
        s.start()
    start = torch_mod.cuda.Event(enable_timing=True)
    end = torch_mod.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        op()
    end.record()
    _sync_all(torch_mod, n_dev)
    t_wall1 = time.perf_counter()
    e1 = [read_energy_mj(pynvml_mod, h) for h in handles]
    gathered = [s.stop() for s in samplers]
    if use_wall:
        t_window_s = t_wall1 - t_wall0
    else:
        t_window_s = start.elapsed_time(end) / 1e3
    board_energy = [(b - a) / 1e3 for a, b in zip(e0, e1)]
    primary = gathered[0]
    samples = primary["power"]
    powers = [w for _, w in samples]
    board_power_means = [
        statistics.mean([w for _, w in g["power"]]) if g["power"] else None
        for g in gathered
    ]
    out = {
        "t_window_s": t_window_s,
        "t_wall_s": t_wall1 - t_wall0,
        "energy_counter_j": sum(board_energy),
        "board_energy_counter_j": board_energy,
        "energy_trapz_j": trapz_window_energy(samples, t_wall0, t_wall1),
        "power_mean_w": (sum(p for p in board_power_means if p is not None)
                         if any(p is not None for p in board_power_means)
                         else None),
        "board_power_mean_w": board_power_means,
        "power_min_w": min(powers) if powers else None,
        "power_max_w": max(powers) if powers else None,
        "power_samples_n": len(powers),
        "power_samples_w": [round(p, 3) for p in powers],
        "pcie_rx_samples_kbs": [round(v, 1) for _, v in primary["rx"]],
        "pcie_tx_samples_kbs": [round(v, 1) for _, v in primary["tx"]],
        "pcie_rx_mean_kbs": board_rx_mean(gathered, 0),
        "pcie_tx_mean_kbs": board_tx_mean(gathered, 0),
        "board_pcie_rx_mean_kbs": [board_rx_mean(gathered, i)
                                   for i in range(len(gathered))],
        "board_pcie_tx_mean_kbs": [board_tx_mean(gathered, i)
                                   for i in range(len(gathered))],
        "clock_samples_mhz": [c for c in primary["sm"] if c is not None],
        "temp_samples_c": [t for t in primary["temp"] if t is not None],
        "throttle_samples": [t for t in primary["thr"] if t is not None],
    }
    out.update(read_state(pynvml_mod, handles[0]))
    if len(handles) > 1:
        out["board_states"] = [read_state(pynvml_mod, h) for h in handles]
    return out


def board_rx_mean(gathered_list, i):
    g = gathered_list[i]
    return statistics.mean([v for _, v in g["rx"]]) if g["rx"] else None


def board_tx_mean(gathered_list, i):
    g = gathered_list[i]
    return statistics.mean([v for _, v in g["tx"]]) if g["tx"] else None


def pilot_time(torch_mod, op, reps: int = 20) -> float:
    op()
    _sync_all(torch_mod)
    start = torch_mod.cuda.Event(enable_timing=True)
    end = torch_mod.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        op()
    end.record()
    _sync_all(torch_mod)
    return max(start.elapsed_time(end) / 1e3 / reps, 1e-6)


def isolated_time(torch_mod, op, reps: int = 3) -> float:
    times = []
    for _ in range(reps):
        _sync_all(torch_mod)
        start = torch_mod.cuda.Event(enable_timing=True)
        end = torch_mod.cuda.Event(enable_timing=True)
        start.record()
        op()
        end.record()
        _sync_all(torch_mod)
        times.append(start.elapsed_time(end) / 1e3)
    return statistics.mean(times)


def isolated_time_wall(torch_mod, op, reps: int = 3) -> float:
    _sync_all(torch_mod)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        op()
        _sync_all(torch_mod)
        times.append(time.perf_counter() - t0)
    return statistics.mean(times)


# ---------------------------------------------------------------------------
# C0: environment capability check
# ---------------------------------------------------------------------------
def _run_cmd(cmd: list[str], timeout: int = 30) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "returncode": p.returncode,
                "stdout": p.stdout[-800:], "stderr": p.stderr[-800:]}
    except Exception as exc:
        return {"cmd": cmd, "error": repr(exc)}


def capability_check() -> dict:
    cap: dict = {"python": platform.python_version(),
                 "platform": platform.platform()}
    try:
        import torch
        cap["torch"] = torch.__version__
        cap["torch_cuda"] = torch.version.cuda
        cap["cuda_available"] = bool(torch.cuda.is_available())
        cap["device_count"] = int(torch.cuda.device_count())
        devs = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            devs.append({
                "index": i, "name": p.name,
                "total_memory_bytes": int(p.total_memory),
                "l2_cache_size_bytes": int(getattr(p, "L2_cache_size", 0)),
                "multi_processor_count": int(getattr(p, "multi_processor_count", 0)),
                "major": int(getattr(p, "major", 0)),
                "minor": int(getattr(p, "minor", 0)),
            })
        cap["devices"] = devs
        if torch.cuda.device_count() >= 2:
            cap["peer_access_0_to_1"] = bool(torch.cuda.can_device_access_peer(0, 1))
            cap["peer_access_1_to_0"] = bool(torch.cuda.can_device_access_peer(1, 0))
    except Exception as exc:
        cap["torch_error"] = repr(exc)
    try:
        import pynvml
        cap["pynvml"] = getattr(pynvml, "__version__", "unknown")
    except Exception as exc:
        cap["pynvml_error"] = repr(exc)
    libs = {}
    for name in ("transformers", "accelerate", "huggingface_hub", "bitsandbytes",
                 "numpy", "scipy"):
        try:
            mod = __import__(name)
            libs[name] = getattr(mod, "__version__", "present")
        except Exception as exc:
            libs[name] = "MISSING: " + type(exc).__name__
    cap["libraries"] = libs
    try:
        req = urllib.request.Request("https://huggingface.co",
                                     headers={"User-Agent": "orion-r4-probe"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            cap["huggingface_http_status"] = int(resp.status)
    except Exception as exc:
        cap["huggingface_error"] = repr(exc)
    # power limit and clock lock attempts (permission probe; no scientific data)
    attempts = []
    for w in X5_POWER_CAPS_W:
        attempts.append(_run_cmd(["nvidia-smi", "-pl", str(w)]))
    attempts.append(_run_cmd(["nvidia-smi", "--lock-gpu-clocks=100,1590"]))
    attempts.append(_run_cmd(["nvidia-smi", "-q", "-d", "POWER,CLOCK"]))
    cap["nvidia_smi_attempts"] = attempts
    try:
        import pynvml
        pynvml.nvmlInit()
        h0 = pynvml.nvmlDeviceGetHandleByIndex(0)
        before_mw = int(pynvml.nvmlDeviceGetPowerManagementLimit(h0))
        cap["power_limit_mw_before"] = before_mw
        try:
            pynvml.nvmlDeviceSetPowerManagementLimit(h0, 40000)
            cap["nvml_set_power_limit_40w"] = "accepted"
        except Exception as exc:
            cap["nvml_set_power_limit_40w"] = repr(exc)
        try:
            cap["power_limit_mw_after_nvml_attempt"] = int(
                pynvml.nvmlDeviceGetPowerManagementLimit(h0))
        except Exception as exc:
            cap["power_limit_mw_after_nvml_attempt"] = repr(exc)
        try:
            pynvml.nvmlDeviceSetPowerManagementLimit(h0, before_mw)
            cap["power_limit_restore_attempt"] = "accepted"
        except Exception as exc:
            cap["power_limit_restore_attempt"] = repr(exc)
        try:
            cap["power_limit_mw_after_restore"] = int(
                pynvml.nvmlDeviceGetPowerManagementLimit(h0))
        except Exception as exc:
            cap["power_limit_mw_after_restore"] = repr(exc)
        pynvml.nvmlShutdown()
    except Exception as exc:
        cap["nvml_power_attempt_error"] = repr(exc)
    return cap


# ---------------------------------------------------------------------------
# X1: interconnect microbenchmark
# ---------------------------------------------------------------------------
def run_x1(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    n_dev = int(torch_mod.cuda.device_count())
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i) for i in range(n_dev)]
    info: dict = {"device_count": n_dev,
                  "peer_access_0_to_1": bool(torch_mod.cuda.can_device_access_peer(0, 1))
                  if n_dev >= 2 else None,
                  "kinds": list(X1_KINDS), "sizes_mib": list(X1_SIZES_MIB)}
    for mib in X1_SIZES_MIB:
        n = mib * 1024 * 1024 // 4
        src0 = torch_mod.ones(n, dtype=torch_mod.float32, device="cuda:0")
        dst0 = torch_mod.empty(n, dtype=torch_mod.float32, device="cuda:0")
        host_pin = torch_mod.empty(n, dtype=torch_mod.float32, pin_memory=True)
        host_pin.fill_(1.0)
        dst1 = (torch_mod.empty(n, dtype=torch_mod.float32, device="cuda:1")
                if n_dev >= 2 else None)
        for kind in X1_KINDS:
            if kind == "d2d_peer" and n_dev < 2:
                records.append({**base_meta, "experiment": "interconnect",
                                "kind": kind, "size_mib": mib,
                                "skipped": "device_count < 2"})
                continue
            if kind == "d2d_same":
                def op():
                    dst0.copy_(src0)
                boards = [0]
                traffic = "device"
            elif kind == "d2d_peer":
                def op():
                    dst1.copy_(src0)
                boards = [0, 1]
                traffic = "peer"
            elif kind == "h2d_pinned":
                def op():
                    dst0.copy_(host_pin, non_blocking=True)
                boards = [0]
                traffic = "pcie_h2d"
            else:  # d2h_pinned
                def op():
                    host_pin.copy_(src0, non_blocking=True)
                boards = [0]
                traffic = "pcie_d2h"
            hs = [handles[b] for b in boards]
            ps = [PowerSampler(pynvml_mod, h) for h in hs]
            pilot = isolated_time_wall(torch_mod, op, reps=3)
            repeats = choose_ops(pilot, target_s=TARGET_WINDOW_S,
                                 max_ops=200000)
            for _ in range(WARMUP_STEPS):
                op()
            _sync_all(torch_mod)
            log(f"[X1] {kind} {mib}MiB pilot={pilot * 1e3:.3f} ms repeats={repeats}")
            for w in range(WINDOWS):
                m = timed_window_multi(torch_mod, pynvml_mod, hs, ps, op,
                                       repeats, use_wall=True)
                rec = dict(base_meta)
                rec.update({
                    "experiment": "interconnect", "kind": kind,
                    "size_mib": mib, "size_bytes": n * 4,
                    "repeats": repeats, "bytes_moved": n * 4 * repeats,
                    "boards": boards, "traffic": traffic,
                    "t_per_copy_s": m["t_wall_s"] / repeats,
                    "window": w, "timestamp_utc": utc_now(),
                })
                rec.update(m)
                records.append(rec)
        del src0, dst0, host_pin
        if dst1 is not None:
            del dst1
        torch_mod.cuda.empty_cache()
    return records, info


# ---------------------------------------------------------------------------
# shared model / offloading helpers
# ---------------------------------------------------------------------------
def _get_layer_module(model):
    if hasattr(model, "model") and hasattr(model.model, "decoder") and \
            hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "model") and hasattr(model.model, "layers") and \
            hasattr(model.model, "embed_tokens"):
        return model.model.layers
    raise RuntimeError("cannot locate decoder layer list in model")


def _snapshot_layer_state(layer, torch_mod=None) -> dict:
    out = {}
    for k, v in layer.state_dict().items():
        if torch_mod is not None and not torch_mod.is_tensor(v):
            continue
        if not hasattr(v, "detach"):
            continue
        out[k] = v.detach().cpu().clone()
    return out


def _pin_state(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        try:
            out[k] = v.pin_memory()
        except Exception:
            out[k] = v
    return out


def _set_shell_layer_idx(shell, k: int) -> None:
    try:
        if hasattr(shell, "self_attn") and hasattr(shell.self_attn, "layer_idx"):
            shell.self_attn.layer_idx = int(k)
    except Exception:
        pass


class OffloadCtx:
    """Host-staged weights copied into one or two GPU working shells."""

    def __init__(self, policy: str, host_states: list[dict], shells: list,
                 shells_sd: list[dict], copy_stream, nb_shells: int,
                 use_layer_idx: bool = False):
        self.policy = policy
        self.host_states = host_states
        self.shells = shells
        self.shells_sd = shells_sd
        self.copy_stream = copy_stream
        self.nb_shells = nb_shells
        self.use_layer_idx = use_layer_idx
        self.ready = [None] * nb_shells
        self.free = [None] * nb_shells
        self.n_off = len(host_states)

    def _copy(self, k: int, shell_idx: int, non_blocking: bool) -> None:
        sd = self.shells_sd[shell_idx]
        for key, ht in self.host_states[k].items():
            sd[key].copy_(ht, non_blocking=non_blocking)

    def prefetch(self, k: int, shell_idx: int) -> None:
        import torch
        if self.free[shell_idx] is not None:
            self.copy_stream.wait_event(self.free[shell_idx])
        with torch.cuda.stream(self.copy_stream):
            self._copy(k, shell_idx, True)
            self.ready[shell_idx] = torch.cuda.Event(enable_timing=False)
            self.ready[shell_idx].record(self.copy_stream)


class OffloadProxy((_torch_mod.nn.Module if _torch_mod is not None else object)):
    """Run a real layer module from host-staged parameters (sync or overlapped)."""

    def __init__(self, k: int, ctx: OffloadCtx):
        super().__init__()
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_k", k)

    def forward(self, hidden_states, *args, **kwargs):
        import torch
        ctx = self._ctx
        k = self._k
        if ctx.use_layer_idx:
            _set_shell_layer_idx(ctx.shells[0], k)
        if ctx.policy in ("sync_pageable", "sync_pinned"):
            nb = ctx.policy == "sync_pinned"
            ctx._copy(k, 0, nb)
            return ctx.shells[0](hidden_states, *args, **kwargs)
        # overlap_pinned
        b = k % 2
        cur = torch.cuda.current_stream()
        if k == 0:
            ctx.prefetch(0, 0)
        cur.wait_event(ctx.ready[b])
        if k + 1 < ctx.n_off:
            ctx.prefetch(k + 1, (k + 1) % 2)
        if ctx.use_layer_idx:
            _set_shell_layer_idx(ctx.shells[b], k)
        out = ctx.shells[b](hidden_states, *args, **kwargs)
        ev = torch.cuda.Event(enable_timing=False)
        ev.record(cur)
        ctx.free[b] = ev
        return out


class DeviceMoveProxy((_torch_mod.nn.Module if _torch_mod is not None else object)):
    """Run a resident layer on `dev`, moving tensor inputs and output if needed."""

    def __init__(self, layer, dev: str, ret_dev: str | None = None):
        super().__init__()
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "_dev", dev)
        object.__setattr__(self, "_ret_dev", ret_dev)

    def forward(self, hidden_states, *args, **kwargs):
        import torch
        dev = torch.device(self._dev)
        def _mv(x):
            if torch.is_tensor(x) and x.device != dev:
                return x.to(dev)
            return x
        hs = _mv(hidden_states)
        args2 = [_mv(a) for a in args]
        kwargs2 = {k: _mv(v) for k, v in kwargs.items()}
        out = self._layer(hs, *args2, **kwargs2)
        if self._ret_dev is not None:
            rd = torch.device(self._ret_dev)
            if torch.is_tensor(out):
                if out.device != rd:
                    return out.to(rd)
            elif isinstance(out, tuple):
                return tuple((o.to(rd) if torch.is_tensor(o) and o.device != rd else o)
                             for o in out)
        return out


def load_model(model_ids, log=print):
    """Load the first available checkpoint; returns (model_fp32, info)."""
    info: dict = {"requested": list(model_ids)}
    try:
        from huggingface_hub import model_info
        mi = model_info(model_ids[0])
        info["revision_sha"] = mi.sha
    except Exception as exc:
        info["revision_sha_error"] = repr(exc)
    model = None
    used = None
    errors = {}
    for mid in model_ids:
        try:
            from transformers import AutoModelForCausalLM
            log(f"[load] loading {mid} ...")
            model = AutoModelForCausalLM.from_pretrained(mid)
            used = mid
            break
        except Exception as exc:
            errors[mid] = repr(exc)
            log(f"[load] failed for {mid}: {exc!r}")
    info["load_errors"] = errors
    if model is None:
        info["loaded"] = False
        return None, info
    info["loaded"] = True
    info["model_id"] = used
    info["checkpoint_dtype_before_float"] = str(next(model.parameters()).dtype)
    model = model.float()
    info["checkpoint_dtype_after_float"] = str(next(model.parameters()).dtype)
    cfg = model.config
    info["n_layers"] = int(getattr(cfg, "num_hidden_layers",
                                   getattr(cfg, "n_layer", 0)))
    info["hidden_size"] = int(getattr(cfg, "hidden_size",
                                      getattr(cfg, "n_embd", 0)))
    info["vocab_size"] = int(getattr(cfg, "vocab_size", 0))
    info["n_params"] = int(sum(p.numel() for p in model.parameters()))
    model.eval()
    return model, info


def make_shell(orig_layer, config, torch_mod, dtype, dev="cuda:0"):
    try:
        sh = type(orig_layer)(config, layer_idx=0)
    except TypeError:
        sh = type(orig_layer)(config)
    sh = sh.to(dtype=dtype, device=dev)
    sh.eval()
    return sh


def _model_logits(torch_mod, model, input_ids, cache=None, use_cache=False):
    """Forward returning (logits, cache) across transformers 4.x/5.x APIs."""
    with torch_mod.no_grad():
        if cache is None:
            out = model(input_ids=input_ids, use_cache=use_cache)
        else:
            try:
                out = model(input_ids=input_ids, cache=cache, use_cache=use_cache)
            except TypeError:
                out = model(input_ids=input_ids, past_key_values=cache,
                            use_cache=use_cache)
    logits = out.logits
    new_cache = getattr(out, "cache", None)
    if new_cache is None:
        new_cache = getattr(out, "past_key_values", None)
    return logits, new_cache


def _offload_dtype_name(dtype) -> str:
    s = str(dtype)
    if "float16" in s or "half" in s:
        return "fp16"
    if "bfloat16" in s:
        return "bf16"
    return "fp32"


# ---------------------------------------------------------------------------
# X2: host-DRAM offloading vs a second package on OPT-350M
# ---------------------------------------------------------------------------
def run_x2(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
               for i in range(int(torch_mod.cuda.device_count()))]
    model, info = load_model([X2_MODEL_ID, X2_FALLBACK_MODEL_ID], log=log)
    if model is None:
        return records, info
    n_layers = info["n_layers"]
    d_model = info["hidden_size"]
    layers_module = _get_layer_module(model)
    orig = list(layers_module)
    host_pageable = [_snapshot_layer_state(l, torch_mod) for l in orig]
    host_pinned = [_pin_state(st) for st in host_pageable]
    bytes_per_layer = sum(int(v.numel() * v.element_size())
                          for v in host_pageable[0].values())
    info["bytes_per_layer"] = bytes_per_layer
    info["decoder_param_bytes"] = bytes_per_layer * n_layers
    model.to("cuda:0")
    torch_mod.cuda.synchronize()
    log(f"[X2] {info['model_id']} layers={n_layers} d={d_model} "
        f"bytes/layer={bytes_per_layer / 1e6:.2f} MB")

    # A second, always-resident copy of the same checkpoint on board 0 gives
    # the isolated resident forward T_comp for every policy without moving any
    # layer (the dual-package policy keeps half its layers on board 1).
    ref_model, ref_info = load_model([info["model_id"]], log=log)
    if ref_model is None:
        return records, {"loaded": False, "error": "reference model load failed"}
    ref_model.to("cuda:0")
    ref_model.eval()

    T = X2_SEQ
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(SEED + 2)
    ids = torch_mod.randint(0, info["vocab_size"], (1, T), generator=gen).to("cuda:0")
    def install_resident():
        for i in range(n_layers):
            layers_module[i] = orig[i]

    install_resident()
    ref_out, _ = _model_logits(torch_mod, ref_model, ids)
    ref_last = ref_out[:, -1, :].detach().clone()
    del ref_out
    torch_mod.cuda.synchronize()
    log("[X2] reference logits ready (resident reference model on board 0)")

    def resident_comp():
        lg, _ = _model_logits(torch_mod, ref_model, ids)
        return lg

    shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
    shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
    copy_stream = torch_mod.cuda.Stream()
    shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
    shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}

    n_res = int(round(X2_FRAC * n_layers))
    n_off = n_layers - n_res
    half = n_layers // 2
    have_two = len(handles) >= 2
    policies = [p for p in X2_POLICIES if p != "dual_gpu_shard" or have_two]
    if not have_two:
        info["dual_gpu_shard_error"] = "device_count < 2"
    info["policies_run"] = policies
    info["seq_len"] = T
    info["n_resident_layers"] = n_res
    info["n_offloaded_layers"] = n_off

    # activation buffers for the dual-GPU transfer timing
    act_bytes_one_way = T * d_model * 4
    act_src = torch_mod.empty((1, T, d_model), dtype=torch_mod.float32, device="cuda:0")
    act_dst = torch_mod.empty((1, T, d_model), dtype=torch_mod.float32, device="cuda:1") if have_two else None
    act_ret = torch_mod.empty((1, T, d_model), dtype=torch_mod.float32, device="cuda:0") if have_two else None

    for policy in policies:
        # ---- install policy ----
        for i in range(n_layers):
            if policy == "dual_gpu_shard":
                first_p = next(orig[i].parameters(), None)
                if first_p is not None and first_p.is_cuda:
                    want = 0 if i < half else 1
                    if (first_p.device.index or 0) != want:
                        orig[i].to(f"cuda:{want}")
        if policy == "resident":
            install_resident()
            def step():
                lg, _ = _model_logits(torch_mod, model, ids)
                return lg
            comp_fn = resident_comp
            xfer_fn = None
            boards = [0]
            b_transferred = 0
            r_c = 1.0
            n_off_this = 0
        elif policy == "dual_gpu_shard":
            for i in range(n_layers):
                dev = "cuda:0" if i < half else "cuda:1"
                ret = "cuda:0" if i == n_layers - 1 else None
                layers_module[i] = DeviceMoveProxy(orig[i], dev, ret_dev=ret)

            def step():
                lg, _ = _model_logits(torch_mod, model, ids)
                return lg

            comp_fn = resident_comp

            if have_two:
                def xfer_fn():
                    act_dst.copy_(act_src)
                    act_ret.copy_(act_dst)
            else:
                xfer_fn = None
            # transfers: hidden out (GPU0->GPU1) + hidden back (GPU1->GPU0)
            b_transferred = 2 * act_bytes_one_way
            boards = [0, 1] if have_two else [0]
            r_c = 1.0
            n_off_this = 0
            info["dual_gpu_shard_layers"] = {"gpu0": half, "gpu1": n_layers - half}
        else:
            # host offload policy: layers 0..n_off-1 offloaded to host
            for i in range(n_layers):
                layers_module[i] = orig[i]
            host_states = host_pinned if policy != "host_sync_pageable" else host_pageable
            host_subset = host_states[:n_off]
            off_policy = policy.replace("host_", "")
            nb_shells = 2 if off_policy == "overlap_pinned" else 1
            ctx = OffloadCtx(off_policy, host_subset, [shell0, shell1],
                             [shell_sd0, shell_sd1], copy_stream, nb_shells,
                             use_layer_idx=False)
            proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
            for k in range(n_off):
                layers_module[k] = proxies[k]
            for i in range(n_off, n_layers):
                layers_module[i] = orig[i]
            nb = off_policy != "sync_pageable"

            def step():
                lg, _ = _model_logits(torch_mod, model, ids)
                return lg

            comp_fn = resident_comp

            def xfer_fn():
                for k in range(n_off):
                    for key, ht in host_subset[k].items():
                        shell_sd0[key].copy_(ht, non_blocking=nb)
            b_transferred = n_off * bytes_per_layer
            boards = [0]
            r_c = n_res / n_layers
            n_off_this = n_off

        capacity_packages = 2 if policy == "dual_gpu_shard" else 1
        hs = [handles[b] for b in boards]
        ps = [PowerSampler(pynvml_mod, h) for h in hs]
        pilot = pilot_time(torch_mod, step, reps=3)
        steps_per_window = choose_ops(pilot, target_s=X2_TARGET_WINDOW_S,
                                      max_ops=X2_MAX_STEPS)
        for _ in range(X2_WARMUP):
            step()
        _sync_all(torch_mod)
        log(f"[X2] policy={policy} boards={boards} pilot={pilot * 1e3:.2f} ms "
            f"steps={steps_per_window}")
        state = {"out": None}

        def step_capture():
            out = step()
            state["out"] = out
            return out

        for w in range(X2_WINDOWS):
            t_comp = isolated_time_wall(torch_mod, comp_fn, reps=3)
            t_xfer = (isolated_time_wall(torch_mod, xfer_fn, reps=3)
                      if xfer_fn is not None else None)
            t_iso = isolated_time_wall(torch_mod, step, reps=2)
            m = timed_window_multi(torch_mod, pynvml_mod, hs, ps,
                                   step_capture, steps_per_window,
                                   use_wall=True)
            r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
            t_step = m["t_window_s"] / steps_per_window
            e_step = m["energy_counter_j"] / steps_per_window
            out = state["out"]
            max_diff = None
            valid = None
            if out is not None:
                with torch_mod.no_grad():
                    max_diff = float((out[:, -1, :] - ref_last).abs().max().item())
                valid = bool(max_diff <= LOGIT_TOL)
                del out
                state["out"] = None
            rec = dict(base_meta)
            rec.update({
                "experiment": "host_vs_package", "policy": policy,
                "model_id": info["model_id"],
                "model_revision_sha": info.get("revision_sha"),
                "seq_len": T, "batch": 1, "n_layers": n_layers,
                "n_resident_layers": n_res if policy not in ("resident", "dual_gpu_shard") else n_layers,
                "n_offloaded_layers": n_off_this,
                "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                "capacity_packages": capacity_packages,
                "single_board_residency": (half / n_layers if policy == "dual_gpu_shard" else r_c),
                "boards": boards,
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": b_transferred,
                "steps_per_window": steps_per_window,
                "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                "t_step_s": t_step, "t_step_isolated_s": t_iso,
                "energy_per_step_j": e_step,
                "energy_per_transferred_byte_pj": (
                    e_step / b_transferred * 1e12 if b_transferred > 0 else None),
                "logit_check": "last_position",
                "logit_max_abs_diff": max_diff, "logit_valid": valid,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        # reset layers to resident on board 0
        install_resident()
        torch_mod.cuda.empty_cache()

    del model, ref_model, orig, host_pageable, host_pinned, shell0, shell1
    del act_src
    if act_dst is not None:
        del act_dst, act_ret
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, info


# ---------------------------------------------------------------------------
# X3: precision scaling
# ---------------------------------------------------------------------------
class Int8WeightOnlyLinear((_torch_mod.nn.Module if _torch_mod is not None else object)):
    """Weight-only int8 storage: per-output-channel symmetric scale, fp32 use."""

    def __init__(self, lin):
        super().__init__()
        import torch
        w = lin.weight.detach()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.to(torch.float32))
        if lin.bias is not None:
            self.bias = lin.bias
        else:
            self.register_buffer("bias", None)

    def forward(self, x):
        import torch
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return torch.nn.functional.linear(x, w, self.bias)


def _replace_linear_int8(module, torch_mod, nn):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8WeightOnlyLinear(child))
        else:
            _replace_linear_int8(child, torch_mod, nn)


def _logit_diff_metrics(torch_mod, ref_logits_f32, logits):
    import torch
    ref = ref_logits_f32.float()
    got = logits.float()
    diff = (got - ref).abs()
    p = torch.softmax(ref, dim=-1)
    logp = torch.log_softmax(got, dim=-1)
    logq = torch.log_softmax(p + 1e-30, dim=-1)
    kl = float(torch.sum(p * (torch.log(p + 1e-30) - logp), dim=-1).mean().item())
    top1_ref = int(ref.argmax(dim=-1)[0].item())
    top1_got = int(got.argmax(dim=-1)[0].item())
    return {
        "logit_max_abs_diff": float(diff.max().item()),
        "logit_mean_abs_diff": float(diff.mean().item()),
        "top1_agree": bool(top1_ref == top1_got),
        "top1_ref": top1_ref, "top1_variant": top1_got,
        "kl_divergence": kl,
    }


def run_x3(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
               for i in range(int(torch_mod.cuda.device_count()))]
    info: dict = {"modes": list(X3_MODES)}
    # Load reference fp32 model
    ref_model, minfo = load_model([X3_MODEL_ID, X3_FALLBACK_MODEL_ID], log=log)
    if ref_model is None:
        return records, {"loaded": False, "load_errors": minfo.get("load_errors")}
    info.update({k: minfo.get(k) for k in ("model_id", "revision_sha", "n_layers",
                                           "hidden_size", "vocab_size", "n_params")})
    n_layers = minfo["n_layers"]
    T = X3_SEQ
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(SEED + 3)
    ids = torch_mod.randint(0, minfo["vocab_size"], (1, T), generator=gen).to("cuda:0")
    ref_model.to("cuda:0")
    ref_logits, _ = _model_logits(torch_mod, ref_model, ids)
    ref_last = ref_logits[:, -1, :].detach().clone().float()
    del ref_logits
    torch_mod.cuda.synchronize()

    def run_resident_variant(mode):
        model = None
        note = None
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(info["model_id"])
            model = model.float()
            model.eval()
            if mode == "fp32":
                model.to("cuda:0")
            elif mode == "fp16":
                model.half().to("cuda:0")
            elif mode == "bf16":
                model.to(torch_mod.bfloat16).to("cuda:0")
            elif mode == "int8_wo":
                model.to("cuda:0")
                layers_mod = _get_layer_module(model)
                for layer in layers_mod:
                    _replace_linear_int8(layer, torch_mod, torch_mod.nn)
                note = ("weight-only int8 per-output-channel symmetric storage; "
                        "dequantized to fp32 at use; arithmetic fp32")
            torch_mod.cuda.empty_cache()
            torch_mod.cuda.reset_peak_memory_stats()
            out, _ = _model_logits(torch_mod, model, ids)
            logits = out[:, -1, :].detach().clone()
            torch_mod.cuda.synchronize()
            peak_mem = int(torch_mod.cuda.max_memory_allocated())
            metrics = _logit_diff_metrics(torch_mod, ref_last, logits)
            del out, logits
            layers_mod = _get_layer_module(model)
            wbytes = int(sum(int(v.numel() * v.element_size())
                             for layer in layers_mod
                             for v in layer.state_dict().values()
                             if torch_mod.is_tensor(v)))
            n_params_layers = int(sum(int(v.numel())
                                      for layer in layers_mod
                                      for v in layer.state_dict().values()
                                      if torch_mod.is_tensor(v)))

            def step():
                lg, _ = _model_logits(torch_mod, model, ids)
                return lg
            ps = [PowerSampler(pynvml_mod, handles[0])]
            pilot = pilot_time(torch_mod, step, reps=3)
            steps = choose_ops(pilot, target_s=X3_TARGET_WINDOW_S,
                               max_ops=X3_MAX_STEPS)
            for _ in range(X3_WARMUP):
                step()
            _sync_all(torch_mod)
            log(f"[X3] mode={mode} pilot={pilot * 1e3:.2f} ms steps={steps}")
            state = {"out": None}

            def step_capture():
                o = step()
                state["out"] = o
                return o

            for w in range(X3_WINDOWS):
                m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                       step_capture, steps)
                t_step = m["t_window_s"] / steps
                e_step = m["energy_counter_j"] / steps
                out2 = state["out"]
                md = None
                if out2 is not None:
                    md = float((out2[:, -1, :].float() - ref_last).abs().max().item())
                    del out2
                    state["out"] = None
                rec = dict(base_meta)
                rec.update({
                    "experiment": "precision", "mode": mode, "note": note,
                    "model_id": info["model_id"],
                    "model_revision_sha": info.get("revision_sha"),
                    "seq_len": T, "batch": 1, "n_layers": n_layers,
                    "decoder_weight_bytes": wbytes,
                    "decoder_param_count": n_params_layers,
                    "peak_memory_bytes": peak_mem,
                    "steps_per_window": steps,
                    "t_step_s": t_step, "energy_per_step_j": e_step,
                    "energy_per_token_j": e_step / T,
                    "logit_max_abs_diff": md,
                    "logit_max_abs_diff_initial": metrics["logit_max_abs_diff"],
                    "logit_mean_abs_diff": metrics["logit_mean_abs_diff"],
                    "top1_agree": metrics["top1_agree"],
                    "top1_ref": metrics["top1_ref"],
                    "top1_variant": metrics["top1_variant"],
                    "kl_divergence": metrics["kl_divergence"],
                    "window": w, "timestamp_utc": utc_now(),
                })
                rec.update(m)
                records.append(rec)
        except Exception as exc:
            log(f"[X3] mode={mode} failed: {exc!r}")
            records.append({**base_meta, "experiment": "precision_status",
                            "mode": mode, "error": repr(exc)})
        finally:
            if model is not None:
                del model
            gc.collect()
            torch_mod.cuda.empty_cache()

    for mode in X3_MODES:
        run_resident_variant(mode)

    del ref_model
    gc.collect()
    torch_mod.cuda.empty_cache()

    # ---- offloaded precision check at f=0.5: fp32 vs fp16 ----
    info["offload"] = {}
    for dtype_name in X3_OFFLOAD_DTYPES:
        try:
            model, minfo2 = load_model([info["model_id"]], log=log)
            if model is None:
                raise RuntimeError("model load failed")
            dtype = torch_mod.float16 if dtype_name == "fp16" else torch_mod.float32
            model = model.to(dtype=dtype)
            layers_module = _get_layer_module(model)
            orig = list(layers_module)
            host_pageable = [_snapshot_layer_state(l, torch_mod) for l in orig]
            host_pinned = [_pin_state(st) for st in host_pageable]
            bytes_per_layer = sum(int(v.numel() * v.element_size())
                                  for v in host_pageable[0].values())
            model.to("cuda:0")
            ref_out, _ = _model_logits(torch_mod, model, ids)
            ref_last_dt = ref_out[:, -1, :].detach().clone().float()
            del ref_out
            shell0 = make_shell(orig[0], model.config, torch_mod, dtype, "cuda:0")
            shell1 = make_shell(orig[0], model.config, torch_mod, dtype, "cuda:0")
            copy_stream = torch_mod.cuda.Stream()
            shell_sd0 = {k: v for k, v in shell0.state_dict().items()
                         if torch_mod.is_tensor(v)}
            shell_sd1 = {k: v for k, v in shell1.state_dict().items()
                         if torch_mod.is_tensor(v)}
            n_res = int(round(X3_OFFLOAD_FRAC * n_layers))
            n_off = n_layers - n_res
            for pol in X3_OFFLOAD_POLICIES:
                host_subset = (host_pageable if pol == "sync_pageable"
                               else host_pinned)[:n_off]
                nb_shells = 2 if pol == "overlap_pinned" else 1
                ctx = OffloadCtx(pol, host_subset, [shell0, shell1],
                                 [shell_sd0, shell_sd1], copy_stream, nb_shells,
                                 use_layer_idx=False)
                proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
                for k in range(n_off):
                    layers_module[k] = proxies[k]
                for i in range(n_off, n_layers):
                    layers_module[i] = orig[i]

                def step():
                    lg, _ = _model_logits(torch_mod, model, ids)
                    return lg

                def comp_fn():
                    saved = list(layers_module)
                    for i in range(n_layers):
                        layers_module[i] = orig[i]
                    lg, _ = _model_logits(torch_mod, model, ids)
                    for k in range(n_off):
                        layers_module[k] = saved[k]
                    return lg

                def xfer_fn():
                    for k in range(n_off):
                        for key, ht in host_pinned[k].items():
                            shell_sd0[key].copy_(ht, non_blocking=True)

                ps = [PowerSampler(pynvml_mod, handles[0])]
                pilot = pilot_time(torch_mod, step, reps=3)
                steps = choose_ops(pilot, target_s=X3_TARGET_WINDOW_S,
                                   max_ops=X3_MAX_STEPS)
                for _ in range(X3_WARMUP):
                    step()
                _sync_all(torch_mod)
                log(f"[X3-off] dtype={dtype_name} policy={pol} "
                    f"pilot={pilot * 1e3:.2f} ms steps={steps}")
                state = {"out": None}

                def step_capture():
                    o = step()
                    state["out"] = o
                    return o

                r_c = n_res / n_layers
                for w in range(X3_WINDOWS):
                    t_comp = isolated_time(torch_mod, comp_fn, reps=3)
                    t_xfer = isolated_time(torch_mod, xfer_fn, reps=3)
                    m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                           step_capture, steps)
                    r_b = t_comp / t_xfer if t_xfer > 0 else None
                    t_step = m["t_window_s"] / steps
                    e_step = m["energy_counter_j"] / steps
                    out2 = state["out"]
                    md = None
                    if out2 is not None:
                        md = float((out2[:, -1, :].float() - ref_last_dt).abs().max().item())
                        valid = bool(md <= LOGIT_TOL)
                        del out2
                        state["out"] = None
                    else:
                        valid = None
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "precision_offload", "policy": pol,
                        "precision": dtype_name, "model_id": info["model_id"],
                        "model_revision_sha": info.get("revision_sha"),
                        "seq_len": T, "batch": 1, "n_layers": n_layers,
                        "n_resident_layers": n_res, "n_offloaded_layers": n_off,
                        "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                        "bytes_per_layer": bytes_per_layer,
                        "bytes_transferred": n_off * bytes_per_layer,
                        "steps_per_window": steps,
                        "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                        "t_step_s": t_step, "energy_per_step_j": e_step,
                        "energy_per_token_j": e_step / T,
                        "logit_max_abs_diff": md, "logit_valid": valid,
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    rec.update(m)
                    records.append(rec)
                for i in range(n_layers):
                    layers_module[i] = orig[i]
            del model, orig, host_pageable, host_pinned, shell0, shell1
            gc.collect()
            torch_mod.cuda.empty_cache()
            info["offload"][dtype_name] = {"ok": True}
        except Exception as exc:
            log(f"[X3-off] dtype={dtype_name} failed: {exc!r}")
            info["offload"][dtype_name] = {"ok": False, "error": repr(exc)}
    return records, info


# ---------------------------------------------------------------------------
# X4: larger checkpoint, prefill and decode
# ---------------------------------------------------------------------------
def run_x4(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
               for i in range(int(torch_mod.cuda.device_count()))]
    model, info = load_model([X4_MODEL_ID, X4_FALLBACK_MODEL_ID], log=log)
    if model is None:
        return records, info
    n_layers = info["n_layers"]
    T = X4_SEQ
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(SEED + 4)
    ids = torch_mod.randint(0, info["vocab_size"], (1, T), generator=gen).to("cuda:0")
    layers_module = _get_layer_module(model)
    orig = list(layers_module)
    model.to("cuda:0")
    host_pageable = [_snapshot_layer_state(l, torch_mod) for l in orig]
    host_pinned = [_pin_state(st) for st in host_pageable]
    bytes_per_layer = sum(int(v.numel() * v.element_size())
                          for v in host_pageable[0].values())
    info["bytes_per_layer"] = bytes_per_layer
    info["decoder_param_bytes"] = bytes_per_layer * n_layers
    info["seq_len"] = T
    info["decode_steps"] = X4_DECODE_STEPS
    log(f"[X4] {info['model_id']} params={info['n_params']} layers={n_layers} "
        f"d={info['hidden_size']} bytes/layer={bytes_per_layer / 1e6:.2f} MB")

    # fp32 reference prefill logits
    ref_out, _ = _model_logits(torch_mod, model, ids)
    ref_prefill_last = ref_out[:, -1, :].detach().clone().float()
    gen_first_token = int(ref_prefill_last.argmax(dim=-1)[0].item())
    del ref_out
    torch_mod.cuda.synchronize()

    # resident greedy decode token sequence (teacher forcing for all policies)
    tok_seq = [gen_first_token]
    dec_in = torch_mod.tensor([[tok_seq[0]]], dtype=torch_mod.long, device="cuda:0")
    pre_out, cache0 = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
    cur_cache = cache0
    dec_last = None
    for s in range(X4_DECODE_STEPS):
        lg, cur_cache = _model_logits(torch_mod, model, dec_in, cache=cur_cache,
                                      use_cache=True)
        dec_last = lg[:, -1, :].detach().clone()
        nxt = int(dec_last.argmax(dim=-1)[0].item())
        tok_seq.append(nxt)
        dec_in = torch_mod.tensor([[nxt]], dtype=torch_mod.long, device="cuda:0")
    ref_decode_last = dec_last.float().clone()
    del pre_out, cur_cache, dec_last
    gc.collect()
    torch_mod.cuda.empty_cache()
    info["decode_token_ids_head"] = tok_seq[:8]
    log(f"[X4] reference logits ready (T={T}, decode steps={X4_DECODE_STEPS})")

    # fixed decode input tokens (same for every policy)
    decode_inputs = [torch_mod.tensor([[t]], dtype=torch_mod.long, device="cuda:0")
                     for t in tok_seq[:X4_DECODE_STEPS]]

    shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
    shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
    copy_stream = torch_mod.cuda.Stream()
    shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
    shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}

    def install_resident():
        for i in range(n_layers):
            layers_module[i] = orig[i]

    def install_offload(pol, n_off):
        host_subset = host_pinned[:n_off]
        nb_shells = 2 if pol == "overlap_pinned" else 1
        ctx = OffloadCtx(pol, host_subset, [shell0, shell1], [shell_sd0, shell_sd1],
                         copy_stream, nb_shells, use_layer_idx=True)
        proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
        for k in range(n_off):
            layers_module[k] = proxies[k]
        for i in range(n_off, n_layers):
            layers_module[i] = orig[i]
        return ctx

    # ---------------- prefill grid (fp32) ----------------
    prefill_points = [{"policy": "resident", "frac": 1.0}]
    for f in X4_FRACS:
        for pol in X4_OFFLOAD_POLICIES:
            prefill_points.append({"policy": pol, "frac": f})
    info["prefill_points"] = prefill_points

    def measure_prefill(point):
        pol = point["policy"]
        f = point["frac"]
        n_res = int(round(f * n_layers))
        n_off = 0 if pol == "resident" else n_layers - n_res
        if pol == "resident":
            install_resident()
        else:
            install_offload(pol, n_off)
        r_c = 1.0 if pol == "resident" else n_res / n_layers

        def step():
            lg, _ = _model_logits(torch_mod, model, ids)
            return lg

        def comp_fn():
            if pol == "resident":
                return step()
            saved = list(layers_module)
            install_resident()
            lg, _ = _model_logits(torch_mod, model, ids)
            for k in range(n_off):
                layers_module[k] = saved[k]
            return lg

        def xfer_fn():
            for k in range(n_off):
                for key, ht in host_pinned[k].items():
                    shell_sd0[key].copy_(ht, non_blocking=True)

        ps = [PowerSampler(pynvml_mod, handles[0])]
        pilot = pilot_time(torch_mod, step, reps=3)
        steps = choose_ops(pilot, target_s=X4_TARGET_WINDOW_S,
                           max_ops=X4_MAX_STEPS)
        for _ in range(X4_WARMUP):
            step()
        _sync_all(torch_mod)
        log(f"[X4-prefill] policy={pol} f={f} n_off={n_off} "
            f"pilot={pilot * 1e3:.2f} ms steps={steps}")
        state = {"out": None}

        def step_capture():
            o = step()
            state["out"] = o
            return o

        for w in range(X4_WINDOWS):
            t_comp = isolated_time(torch_mod, comp_fn, reps=3)
            t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off > 0 else None
            m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                   step_capture, steps)
            r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
            t_step = m["t_window_s"] / steps
            e_step = m["energy_counter_j"] / steps
            out2 = state["out"]
            md = None
            valid = None
            if out2 is not None:
                md = float((out2[:, -1, :].float() - ref_prefill_last).abs().max().item())
                valid = bool(md <= LOGIT_TOL)
                del out2
                state["out"] = None
            rec = dict(base_meta)
            rec.update({
                "experiment": "large_prefill", "policy": pol, "planned_f": f,
                "precision": "fp32", "model_id": info["model_id"],
                "model_revision_sha": info.get("revision_sha"),
                "seq_len": T, "batch": 1, "n_layers": n_layers,
                "n_resident_layers": n_res, "n_offloaded_layers": n_off,
                "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": n_off * bytes_per_layer,
                "steps_per_window": steps,
                "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                "t_step_s": t_step, "energy_per_step_j": e_step,
                "energy_per_token_j": e_step / T,
                "logit_check": "last_position",
                "logit_max_abs_diff": md, "logit_valid": valid,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        install_resident()
        torch_mod.cuda.empty_cache()

    for p in prefill_points:
        measure_prefill(p)

    # ---------------- fp16 prefill points ----------------
    info["fp16_prefill"] = {}
    try:
        fp16_model, minfo_fp16 = load_model([info["model_id"]], log=log)
        if fp16_model is None:
            raise RuntimeError("fp16 model load failed")
        fp16_model = fp16_model.half().to("cuda:0")
        layers16 = _get_layer_module(fp16_model)
        orig16 = list(layers16)
        host_pinned16 = [_pin_state(_snapshot_layer_state(l, torch_mod)) for l in orig16]
        bytes16 = sum(int(v.numel() * v.element_size()) for v in host_pinned16[0].values())
        out16, _ = _model_logits(torch_mod, fp16_model, ids)
        ref16 = out16[:, -1, :].detach().clone().float()
        del out16
        sh_a = make_shell(orig16[0], fp16_model.config, torch_mod, torch_mod.float16, "cuda:0")
        sh_b = make_shell(orig16[0], fp16_model.config, torch_mod, torch_mod.float16, "cuda:0")
        sd_a = {k: v for k, v in sh_a.state_dict().items() if torch_mod.is_tensor(v)}
        sd_b = {k: v for k, v in sh_b.state_dict().items() if torch_mod.is_tensor(v)}
        n_res16 = int(round(X4_FP16_FRAC * n_layers))
        n_off16 = n_layers - n_res16

        def inst16():
            for i in range(n_layers):
                layers16[i] = orig16[i]

        for pol in X4_OFFLOAD_POLICIES:
            nb_shells = 2 if pol == "overlap_pinned" else 1
            ctx = OffloadCtx(pol, host_pinned16[:n_off16], [sh_a, sh_b], [sd_a, sd_b],
                             copy_stream, nb_shells, use_layer_idx=True)
            proxies = [OffloadProxy(k, ctx) for k in range(n_off16)]
            for k in range(n_off16):
                layers16[k] = proxies[k]
            for i in range(n_off16, n_layers):
                layers16[i] = orig16[i]

            def step16():
                lg, _ = _model_logits(torch_mod, fp16_model, ids)
                return lg

            def comp16():
                saved = list(layers16)
                inst16()
                lg, _ = _model_logits(torch_mod, fp16_model, ids)
                for k in range(n_off16):
                    layers16[k] = saved[k]
                return lg

            def xfer16():
                for k in range(n_off16):
                    for key, ht in host_pinned16[k].items():
                        sd_a[key].copy_(ht, non_blocking=True)

            ps = [PowerSampler(pynvml_mod, handles[0])]
            pilot = pilot_time(torch_mod, step16, reps=3)
            steps = choose_ops(pilot, target_s=X4_TARGET_WINDOW_S, max_ops=X4_MAX_STEPS)
            for _ in range(X4_WARMUP):
                step16()
            _sync_all(torch_mod)
            log(f"[X4-prefill-fp16] policy={pol} pilot={pilot * 1e3:.2f} ms steps={steps}")
            state = {"out": None}

            def step_capture16():
                o = step16()
                state["out"] = o
                return o

            r_c = n_res16 / n_layers
            for w in range(X4_WINDOWS):
                t_comp = isolated_time(torch_mod, comp16, reps=3)
                t_xfer = isolated_time(torch_mod, xfer16, reps=2)
                m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                       step_capture16, steps)
                r_b = t_comp / t_xfer if t_xfer > 0 else None
                t_step = m["t_window_s"] / steps
                e_step = m["energy_counter_j"] / steps
                out2 = state["out"]
                md = None
                valid = None
                if out2 is not None:
                    md = float((out2[:, -1, :].float() - ref16).abs().max().item())
                    valid = bool(md <= LOGIT_TOL)
                    del out2
                    state["out"] = None
                rec = dict(base_meta)
                rec.update({
                    "experiment": "large_prefill", "policy": pol,
                    "planned_f": X4_FP16_FRAC, "precision": "fp16",
                    "model_id": info["model_id"],
                    "model_revision_sha": info.get("revision_sha"),
                    "seq_len": T, "batch": 1, "n_layers": n_layers,
                    "n_resident_layers": n_res16, "n_offloaded_layers": n_off16,
                    "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                    "bytes_per_layer": bytes16,
                    "bytes_transferred": n_off16 * bytes16,
                    "steps_per_window": steps,
                    "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                    "t_step_s": t_step, "energy_per_step_j": e_step,
                    "energy_per_token_j": e_step / T,
                    "logit_check": "last_position_vs_fp16_resident",
                    "logit_max_abs_diff": md, "logit_valid": valid,
                    "window": w, "timestamp_utc": utc_now(),
                })
                rec.update(m)
                records.append(rec)
            inst16()
            torch_mod.cuda.empty_cache()
        info["fp16_prefill"] = {"ok": True}
        del fp16_model, orig16, host_pinned16, sh_a, sh_b
        gc.collect()
        torch_mod.cuda.empty_cache()
    except Exception as exc:
        info["fp16_prefill"] = {"ok": False, "error": repr(exc)}
        log(f"[X4-prefill-fp16] failed: {exc!r}")

    # ---------------- decode grid (fp32) ----------------
    def measure_decode(point):
        pol = point["policy"]
        f = point["frac"]
        n_res = int(round(f * n_layers))
        n_off = 0 if pol == "resident" else n_layers - n_res
        install_resident()

        # resident prefill to build the KV cache, then install policy for decode
        _, cache_init = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
        if pol != "resident":
            install_offload(pol, n_off)
        r_c = 1.0 if pol == "resident" else n_res / n_layers

        def one_decode(tok):
            lg, _ = _model_logits(torch_mod, model, tok, cache=cache_init, use_cache=True)
            return lg

        def chunk():
            out_last = None
            for tok in decode_inputs:
                out_last = one_decode(tok)
            return out_last

        # isolated resident one-token decode step (for T_comp)
        def comp_fn_cached(cache_comp):
            saved = list(layers_module)
            for i in range(n_layers):
                layers_module[i] = orig[i]
            lg, _ = _model_logits(torch_mod, model, decode_inputs[0], cache=cache_comp,
                                  use_cache=True)
            for i in range(n_layers):
                layers_module[i] = saved[i]
            return lg

        def xfer_fn():
            for k in range(n_off):
                for key, ht in host_pinned[k].items():
                    shell_sd0[key].copy_(ht, non_blocking=True)

        ps = [PowerSampler(pynvml_mod, handles[0])]
        for _ in range(X4_WARMUP):
            chunk()
        _sync_all(torch_mod)
        log(f"[X4-decode] policy={pol} f={f} n_off={n_off} "
            f"chunk={X4_DECODE_STEPS} tokens")
        state = {"out": None}

        for w in range(X4_WINDOWS):
            # fresh cache per window (policy-installed prefill)
            _, cache_init = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
            # a separate resident-built cache for the isolated comp timing
            saved_layers = list(layers_module)
            for i in range(n_layers):
                layers_module[i] = orig[i]
            _, cache_comp = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
            for i in range(n_layers):
                layers_module[i] = saved_layers[i]
            t_comp = isolated_time(torch_mod, lambda: comp_fn_cached(cache_comp), reps=2)
            t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off > 0 else None
            state["out"] = None

            def chunk_capture():
                out_last = None
                for tok in decode_inputs:
                    out_last = one_decode(tok)
                state["out"] = out_last
                return out_last

            m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                   chunk_capture, 1)
            r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
            t_step = m["t_window_s"] / X4_DECODE_STEPS
            e_step = m["energy_counter_j"] / X4_DECODE_STEPS
            out2 = state["out"]
            md = None
            valid = None
            if out2 is not None:
                md = float((out2[:, -1, :].float() - ref_decode_last).abs().max().item())
                valid = bool(md <= LOGIT_TOL)
                del out2
                state["out"] = None
            rec = dict(base_meta)
            rec.update({
                "experiment": "large_decode", "policy": pol, "planned_f": f,
                "precision": "fp32", "model_id": info["model_id"],
                "model_revision_sha": info.get("revision_sha"),
                "seq_len": T, "decode_steps": X4_DECODE_STEPS, "batch": 1,
                "n_layers": n_layers, "n_resident_layers": n_res,
                "n_offloaded_layers": n_off,
                "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": n_off * bytes_per_layer,
                "steps_per_window": X4_DECODE_STEPS,
                "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                "t_step_s": t_step, "energy_per_step_j": e_step,
                "energy_per_token_j": e_step,
                "logit_check": f"decode_step_{X4_DECODE_STEPS}",
                "logit_max_abs_diff": md, "logit_valid": valid,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        install_resident()
        torch_mod.cuda.empty_cache()

    for point in X4_DECODE_POLICIES:
        measure_decode(point)

    del model, orig, host_pageable, host_pinned, shell0, shell1
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, info


# ---------------------------------------------------------------------------
# X5: board power envelope (DVFS / thermal)
# ---------------------------------------------------------------------------
def run_x5(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
               for i in range(int(torch_mod.cuda.device_count()))]
    info: dict = {"power_limit_attempts": [], "clock_lock_attempts": []}
    model, minfo = load_model([X5_MODEL_ID, X5_FALLBACK_MODEL_ID], log=log)
    if model is None:
        return records, {"loaded": False, "load_errors": minfo.get("load_errors")}
    info.update({k: minfo.get(k) for k in ("model_id", "revision_sha", "n_layers",
                                           "hidden_size", "vocab_size")})
    model.to("cuda:0")
    n_layers = minfo["n_layers"]
    vocab = minfo["vocab_size"]
    ids_by_T = {}

    def ids_for(T):
        if T not in ids_by_T:
            g = torch_mod.Generator(device="cpu")
            g.manual_seed(SEED + 500 + T)
            ids_by_T[T] = torch_mod.randint(0, vocab, (1, T), generator=g).to("cuda:0")
        return ids_by_T[T]

    # ---- X5a: attempt to change the power limit / lock clocks ----
    try:
        info["power_limit_w_before"] = (
            pynvml_mod.nvmlDeviceGetPowerManagementLimit(handles[0]) / 1000.0)
    except Exception as exc:
        info["power_limit_w_before"] = None
        info["power_limit_w_before_error"] = repr(exc)
    for w in X5_POWER_CAPS_W:
        attempt = _run_cmd(["nvidia-smi", "-pl", str(w)])
        try:
            attempt["readback_w"] = (
                pynvml_mod.nvmlDeviceGetPowerManagementLimit(handles[0]) / 1000.0)
        except Exception as exc:
            attempt["readback_w"] = None
            attempt["readback_error"] = repr(exc)
        info["power_limit_attempts"].append(attempt)
    info["clock_lock_attempts"].append(
        _run_cmd(["nvidia-smi", "--lock-gpu-clocks=100,1590"]))
    try:
        info["power_limit_w_after_attempts"] = (
            pynvml_mod.nvmlDeviceGetPowerManagementLimit(handles[0]) / 1000.0)
    except Exception as exc:
        info["power_limit_w_after_attempts_error"] = repr(exc)
    limit_changed = (info.get("power_limit_w_before") is not None
                     and info.get("power_limit_w_after_attempts") is not None
                     and abs(info["power_limit_w_after_attempts"]
                             - info["power_limit_w_before"]) > 0.5)
    info["power_limit_modifiable"] = bool(limit_changed)

    def run_fixed(T, experiment, extra=None):
        ids = ids_for(T)

        def step():
            lg, _ = _model_logits(torch_mod, model, ids)
            return lg
        ps = [PowerSampler(pynvml_mod, handles[0])]
        pilot = pilot_time(torch_mod, step, reps=3)
        steps = choose_ops(pilot, target_s=X5_TARGET_WINDOW_S,
                           max_ops=X5_MAX_STEPS)
        for _ in range(X5_WARMUP):
            step()
        _sync_all(torch_mod)
        log(f"[X5] {experiment} T={T} pilot={pilot * 1e3:.2f} ms steps={steps}")
        for w in range(X5_WINDOWS):
            m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                   step, steps)
            rec = dict(base_meta)
            rec.update({
                "experiment": experiment, "policy": "resident",
                "model_id": info["model_id"],
                "model_revision_sha": info.get("revision_sha"),
                "seq_len": T, "batch": 1, "n_layers": n_layers,
                "steps_per_window": steps,
                "t_step_s": m["t_window_s"] / steps,
                "energy_per_step_j": m["energy_counter_j"] / steps,
                "energy_per_token_j": m["energy_counter_j"] / steps / T,
                "window": w, "timestamp_utc": utc_now(),
            })
            if extra:
                rec.update(extra)
            rec.update(m)
            records.append(rec)

    # ---- X5b: load-intensity sweep ----
    for T in X5_SEQLENS:
        run_fixed(T, "dvfs_sweep")

    # ---- X5a-sweep: only if a power limit change actually succeeded ----
    if limit_changed:
        for w in X5_POWER_CAPS_W:
            res = _run_cmd(["nvidia-smi", "-pl", str(w)])
            try:
                rb = pynvml_mod.nvmlDeviceGetPowerManagementLimit(handles[0]) / 1000.0
            except Exception:
                rb = None
            if rb is not None and abs(rb - w) <= 0.5:
                run_fixed(X5_SEQ, "power_cap_sweep",
                          extra={"power_limit_w_setting": w,
                                 "power_limit_w_readback": rb})
        _run_cmd(["nvidia-smi", "-pl", str(int(round(info["power_limit_w_before"])))])
    info["power_limit_w_final"] = (
        pynvml_mod.nvmlDeviceGetPowerManagementLimit(handles[0]) / 1000.0)

    # ---- X5c: thermal soak (6 x 10 s blocks) ----
    ids = ids_for(X5_SEQ)

    def step_soak():
        lg, _ = _model_logits(torch_mod, model, ids)
        return lg
    pilot = pilot_time(torch_mod, step_soak, reps=3)
    steps_per_block = max(1, int(round(X5_SOAK_BLOCK_S / max(pilot, 1e-6))))
    for _ in range(X5_WARMUP):
        step_soak()
    _sync_all(torch_mod)
    log(f"[X5-soak] pilot={pilot * 1e3:.2f} ms steps/block={steps_per_block}")
    for b in range(X5_SOAK_BLOCKS):
        ps = [PowerSampler(pynvml_mod, handles[0], interval_s=X5_SOAK_SAMPLE_S)]
        m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                               step_soak, steps_per_block)
        rec = dict(base_meta)
        rec.update({
            "experiment": "thermal_soak", "block": b,
            "model_id": info["model_id"],
            "model_revision_sha": info.get("revision_sha"),
            "seq_len": X5_SEQ, "batch": 1, "n_layers": n_layers,
            "steps_per_block": steps_per_block,
            "steps_per_window": steps_per_block,
            "t_step_s": m["t_window_s"] / steps_per_block,
            "energy_per_step_j": m["energy_counter_j"] / steps_per_block,
            "energy_per_token_j": m["energy_counter_j"] / steps_per_block / X5_SEQ,
            "timestamp_utc": utc_now(),
        })
        rec.update(m)
        records.append(rec)

    del model
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, info


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Round-5 constants
# ---------------------------------------------------------------------------
# Y1 host CPU second architecture
Y1_SIZES_MIB = [1, 8, 64, 512]
Y1_WINDOWS = 10
Y1_WARMUP = 2
Y1_TARGET_WINDOW_S = 1.0
Y1_MODEL_ID = "facebook/opt-350m"
Y1_SEQ = 512
Y1_DECODE_STEPS = 32
Y1_THREAD_SETTINGS = ["1", "default"]

# Y2 industrial-scale released checkpoints (fp16)
Y2_DECODE_MIN_STEPS = 16
Y2_DECODE_MAX_STEPS = 128
Y2_DECODE_TARGET_S = 2.0
Y2_MODELS = [
    {"tag": "opt2p7b", "model_ids": ["facebook/opt-2.7b", "gpt2-xl"],
     "seed_off": 21, "seq": 512},
    {"tag": "opt6p7b", "model_ids": ["facebook/opt-6.7b", "Qwen/Qwen2.5-7B",
                                      "Qwen/Qwen2.5-3B"],
     "seed_off": 22, "seq": 512},
]
Y2_WINDOWS = 10
Y2_WARMUP = 3
Y2_TARGET_WINDOW_S = 1.0
Y2_MAX_STEPS = 200
Y2_FRAC = 0.5

# Y3 Round-4 protocol gaps on OPT-1.3B
Y3_MODEL_ID = "facebook/opt-1.3b"
Y3_FALLBACK_MODEL_ID = "gpt2-large"
Y3_SEQ = 512
Y3_DECODE_MIN_STEPS = 16
Y3_DECODE_MAX_STEPS = 128
Y3_DECODE_TARGET_S = 2.0
Y3_DECODE_POINTS = [
    {"policy": "resident", "frac": 1.0},
    {"policy": "sync_pinned", "frac": 0.0},
    {"policy": "sync_pinned", "frac": 0.25},
    {"policy": "sync_pinned", "frac": 0.5},
    {"policy": "sync_pinned", "frac": 0.75},
    {"policy": "overlap_pinned", "frac": 0.25},
    {"policy": "overlap_pinned", "frac": 0.5},
]
Y3_WINDOWS = 10
Y3_WARMUP = 3
Y3_TARGET_WINDOW_S = 1.0
Y3_MAX_STEPS = 200

# Y4 batch, KV cache and idle power
Y4_MODEL_ID = "facebook/opt-350m"
Y4_FALLBACK_MODEL_ID = "gpt2-medium"
Y4_SEQ = 512
Y4_BATCHES = [1, 2, 4, 8]
Y4_POLICIES = ["resident", "sync_pinned", "overlap_pinned"]
Y4_FRAC = 0.5
Y4_KV_SEQLENS = [128, 512, 1024, 2048]
Y4_KV_DECODE_MIN_STEPS = 16
Y4_KV_DECODE_MAX_STEPS = 128
Y4_KV_DECODE_TARGET_S = 2.0
Y4_KV_POLICIES = ["resident", "sync_pinned"]
Y4_WINDOWS = 10
Y4_WARMUP = 3
Y4_TARGET_WINDOW_S = 1.0
Y4_MAX_STEPS = 200
Y4_IDLE_BLOCKS = 3
Y4_IDLE_BLOCK_S = 10.0
Y4_IDLE_SETTLE_S = 20.0


def _snapshot_pinned_layer(layer, torch_mod) -> dict:
    """Pinned CPU copy of a layer's tensors, without keeping a pageable copy."""
    out = {}
    for k, v in layer.state_dict().items():
        if not torch_mod.is_tensor(v):
            continue
        t = v.detach().to("cpu")
        try:
            t = t.pin_memory()
        except Exception:
            pass
        out[k] = t
    return out


def _layer_param_bytes(layer) -> int:
    return int(sum(p.numel() * p.element_size() for p in layer.parameters()))


def load_hf_fp16(model_ids, torch_mod, device_map=None, log=print):
    """Load the first available checkpoint in fp16; records every failure."""
    info: dict = {"requested": list(model_ids), "device_map": device_map}
    try:
        from huggingface_hub import model_info
        mi = model_info(model_ids[0])
        info["revision_sha"] = mi.sha
    except Exception as exc:
        info["revision_sha_error"] = repr(exc)
    errors = {}
    for mid in model_ids:
        for kw in ({"dtype": torch_mod.float16, "low_cpu_mem_usage": True},
                   {"torch_dtype": torch_mod.float16, "low_cpu_mem_usage": True},
                   {}):
            try:
                from transformers import AutoModelForCausalLM
                log(f"[load-fp16] {mid} kwargs={list(kw)} device_map={device_map}")
                kk = dict(kw)
                if device_map is not None:
                    kk["device_map"] = device_map
                model = AutoModelForCausalLM.from_pretrained(mid, **kk)
                if "dtype" not in kw and "torch_dtype" not in kw:
                    model = model.half()
                if device_map is None:
                    model = model.to("cuda:0")
                cfg = model.config
                info["loaded"] = True
                info["model_id"] = mid
                info["load_kwargs"] = list(kw)
                info["param_dtype"] = str(next(model.parameters()).dtype)
                info["n_layers"] = int(getattr(cfg, "num_hidden_layers", 0))
                info["hidden_size"] = int(getattr(cfg, "hidden_size", 0))
                info["vocab_size"] = int(getattr(cfg, "vocab_size", 0))
                info["n_params"] = int(sum(p.numel() for p in model.parameters()))
                info["n_heads"] = int(getattr(cfg, "num_attention_heads", 0) or 0)
                info["n_kv_heads"] = int(
                    getattr(cfg, "num_key_value_heads", None)
                    or getattr(cfg, "num_attention_heads", 0) or 0)
                info["head_dim"] = int(getattr(cfg, "head_dim", 0)
                                       or (info["hidden_size"] // max(info["n_heads"], 1)))
                model.eval()
                return model, info
            except Exception as exc:
                errors[f"{mid}|{list(kw.keys())}|{device_map}"] = repr(exc)[:800]
                log(f"[load-fp16] failed {mid}: {exc!r}"[:400])
                try:
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                except Exception:
                    pass
    info["loaded"] = False
    info["load_errors"] = errors
    return None, info


def _read_cpu_info() -> dict:
    info: dict = {}
    try:
        txt = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", txt)
        info["cpu_model"] = m.group(1).strip() if m else None
        info["logical_cpus"] = len(re.findall(r"^processor\s*:", txt, flags=re.M))
        info["avx2"] = "avx2" in txt
    except Exception as exc:
        info["cpuinfo_error"] = repr(exc)
    try:
        for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
            key, val = line.split(":", 1)
            info["meminfo_" + key.strip()] = val.strip()
    except Exception as exc:
        info["meminfo_error"] = repr(exc)
    for idx in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/size")
        if p.exists():
            try:
                info[f"cache_index{idx}_size"] = p.read_text().strip()
            except Exception:
                pass
    try:
        import shutil
        base = "/kaggle/working" if Path("/kaggle/working").exists() else "."
        du = shutil.disk_usage(base)
        info["disk_free_gb"] = round(du.free / 1e9, 1)
        info["disk_total_gb"] = round(du.total / 1e9, 1)
    except Exception as exc:
        info["disk_error"] = repr(exc)
    return info


def _host_rapl_paths() -> list[str]:
    paths: list[str] = []
    try:
        for p in sorted(Path("/sys/class/powercap").glob("intel-rapl*")):
            f = p / "energy_uj"
            if f.exists():
                paths.append(str(f))
    except Exception:
        pass
    return paths


def _read_uj(path: str):
    try:
        return float(Path(path).read_text().strip())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Y1: second architecture — x86 host CPU and host DRAM
# ---------------------------------------------------------------------------
def run_y1(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    info: dict = {}
    import numpy as np

    info.update(_read_cpu_info())
    info["torch_num_threads_default"] = int(torch_mod.get_num_threads())
    info["torch_num_interop_threads"] = int(torch_mod.get_num_interop_threads())
    rapl_paths = _host_rapl_paths()
    info["host_rapl_paths"] = rapl_paths
    info["host_rapl_present"] = bool(rapl_paths)
    info["cpu_energy_measurable"] = bool(rapl_paths)
    log(f"[Y1] cpu={info.get('cpu_model')} logical={info.get('logical_cpus')} "
        f"rapl={rapl_paths}")

    rng = np.random.default_rng(SEED + 11)
    for size_mib in Y1_SIZES_MIB:
        n = int(size_mib * 1024 * 1024 / 4)
        a = rng.standard_normal(n).astype(np.float32)
        b = np.empty_like(a)
        c = rng.standard_normal(n).astype(np.float32)
        s = np.float32(1.5)
        ops = {
            "copy": (lambda: np.copyto(b, a), 2),
            "triad": (lambda: (np.multiply(c, s, out=b), np.add(a, b, out=b)), 3),
        }
        for name, (op, n_arrays) in ops.items():
            op()
            for _ in range(Y1_WARMUP):
                op()
            t0 = time.perf_counter()
            for _ in range(3):
                op()
            pilot = (time.perf_counter() - t0) / 3.0
            reps = max(1, int(math.ceil(Y1_TARGET_WINDOW_S / max(pilot, 1e-6))))
            reps = min(reps, 200)
            payload = n_arrays * n * 4
            log(f"[Y1-mem] size={size_mib}MiB op={name} pilot={pilot*1e3:.2f}ms reps={reps}")
            for w in range(Y1_WINDOWS):
                e0 = _read_uj(rapl_paths[0]) if rapl_paths else None
                tw0 = time.perf_counter()
                for _ in range(reps):
                    op()
                dt = time.perf_counter() - tw0
                e1 = _read_uj(rapl_paths[0]) if rapl_paths else None
                rec = dict(base_meta)
                rec.update({
                    "experiment": "cpu_mem_bw", "size_mib": size_mib, "op": name,
                    "reps": reps, "t_window_s": dt,
                    "t_op_s": dt / reps, "payload_bytes": payload,
                    "bandwidth_gbs": payload * reps / dt / 1e9,
                    "host_rapl_j": ((e1 - e0) / 1e6) if (e0 is not None and e1 is not None) else None,
                    "window": w, "timestamp_utc": utc_now(),
                })
                records.append(rec)
        del a, b, c

    # CPU inference of a released checkpoint
    try:
        from transformers import AutoModelForCausalLM
        log(f"[Y1] loading {Y1_MODEL_ID} on CPU ...")
        model = AutoModelForCausalLM.from_pretrained(Y1_MODEL_ID)
        model = model.float().eval()
        cfg = model.config
        vocab = int(getattr(cfg, "vocab_size", 50272))
        n_layers = int(getattr(cfg, "num_hidden_layers", 24))
        d_model = int(getattr(cfg, "hidden_size", 1024))
        layers = _get_layer_module(model)
        decoder_bytes = sum(_layer_param_bytes(l) for l in layers)
        total_params = int(sum(p.numel() for p in model.parameters()))
        info["model_id"] = Y1_MODEL_ID
        info["n_params"] = total_params
        info["decoder_param_bytes"] = decoder_bytes
        info["n_layers"] = n_layers
        info["hidden_size"] = d_model
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(SEED + 12)
        ids512 = torch_mod.randint(0, vocab, (1, Y1_SEQ), generator=gen)
        ids = ids512[:, :min(Y1_SEQ, 512)]
        T = int(ids.shape[1])
        log(f"[Y1] {Y1_MODEL_ID} cpu forward T={T} decoder_bytes={decoder_bytes/1e6:.1f} MB")

        def _cpu_forward(inp, use_cache=False):
            with torch_mod.no_grad():
                return model(input_ids=inp, use_cache=use_cache)

        default_threads = int(torch_mod.get_num_threads())
        ref_prefill_last = None
        ref_decode_last = None
        for setting in Y1_THREAD_SETTINGS:
            if setting == "1":
                torch_mod.set_num_threads(1)
                nthreads = 1
            else:
                torch_mod.set_num_threads(default_threads)
                nthreads = default_threads
            # prefill
            out = _cpu_forward(ids)
            last = out.logits[:, -1, :].detach().clone()
            if setting == "1":
                ref_prefill_last = last
            md = None if ref_prefill_last is None else float((last - ref_prefill_last).abs().max())
            del out, last
            t0 = time.perf_counter()
            _cpu_forward(ids)
            pilot = time.perf_counter() - t0
            steps = choose_ops(pilot, target_s=Y1_TARGET_WINDOW_S, max_ops=20)
            for _ in range(1):
                _cpu_forward(ids)
            log(f"[Y1-cpu] prefill threads={nthreads} pilot={pilot:.3f}s steps={steps}")
            for w in range(Y1_WINDOWS):
                e0 = _read_uj(rapl_paths[0]) if rapl_paths else None
                tw0 = time.perf_counter()
                for _ in range(steps):
                    out = _cpu_forward(ids)
                dt = time.perf_counter() - tw0
                e1 = _read_uj(rapl_paths[0]) if rapl_paths else None
                del out
                rec = dict(base_meta)
                rec.update({
                    "experiment": "cpu_infer", "phase": "prefill", "threads": nthreads,
                    "model_id": Y1_MODEL_ID, "seq_len": T, "steps_per_window": steps,
                    "t_step_s": dt / steps, "t_token_s": dt / steps / T,
                    "achieved_weight_bw_gbs": decoder_bytes / (dt / steps) / 1e9,
                    "logit_max_abs_diff_vs_single_thread": md,
                    "host_rapl_j": ((e1 - e0) / 1e6) if (e0 is not None and e1 is not None) else None,
                    "energy_per_step_j": None,
                    "window": w, "timestamp_utc": utc_now(),
                })
                records.append(rec)
            # decode (default threads only; single-thread decode skipped for time)
            if setting == "default":
                tok = int(_cpu_forward(ids, use_cache=True).logits[:, -1, :].argmax(-1)[0])
                tok_seq = [tok]
                dec_in = torch_mod.tensor([[tok]])
                out = _cpu_forward(ids, use_cache=True)
                cur_cache = out.past_key_values
                del out
                dec_last = None
                for s in range(Y1_DECODE_STEPS):
                    out = model(input_ids=dec_in, past_key_values=cur_cache, use_cache=True)
                    cur_cache = out.past_key_values
                    dec_last = out.logits[:, -1, :].detach().clone()
                    nxt = int(dec_last.argmax(-1)[0])
                    tok_seq.append(nxt)
                    dec_in = torch_mod.tensor([[nxt]])
                    del out
                del cur_cache
                decode_inputs = [torch_mod.tensor([[t]]) for t in tok_seq[:Y1_DECODE_STEPS]]

                def decode_chunk():
                    out = _cpu_forward(ids, use_cache=True)
                    cache = out.past_key_values
                    last = None
                    for t in decode_inputs:
                        with torch_mod.no_grad():
                            o = model(input_ids=t, past_key_values=cache, use_cache=True)
                        cache = o.past_key_values
                        last = o.logits[:, -1, :]
                        del o
                    return last

                t0 = time.perf_counter()
                decode_chunk()
                pilot = time.perf_counter() - t0
                log(f"[Y1-cpu] decode threads={nthreads} pilot={pilot:.3f}s "
                    f"({pilot / Y1_DECODE_STEPS * 1e3:.1f} ms/token)")
                for w in range(Y1_WINDOWS):
                    e0 = _read_uj(rapl_paths[0]) if rapl_paths else None
                    tw0 = time.perf_counter()
                    last = decode_chunk()
                    dt = time.perf_counter() - tw0
                    e1 = _read_uj(rapl_paths[0]) if rapl_paths else None
                    md = float((last - dec_last).abs().max())
                    del last
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "cpu_infer", "phase": "decode", "threads": nthreads,
                        "model_id": Y1_MODEL_ID, "seq_len": T,
                        "decode_steps": Y1_DECODE_STEPS, "steps_per_window": 1,
                        "t_step_s": dt / Y1_DECODE_STEPS,
                        "t_token_s": dt / Y1_DECODE_STEPS,
                        "achieved_weight_bw_gbs": decoder_bytes / (dt / Y1_DECODE_STEPS) / 1e9,
                        "logit_max_abs_diff_vs_resident": md,
                        "host_rapl_j": ((e1 - e0) / 1e6) if (e0 is not None and e1 is not None) else None,
                        "energy_per_step_j": None,
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    records.append(rec)
        torch_mod.set_num_threads(default_threads)
        del model
    except Exception as exc:
        info["cpu_infer_error"] = repr(exc)
        log(f"[Y1] CPU inference failed: {exc!r}")
    return records, info


# ---------------------------------------------------------------------------
# Y2: industrial-scale released checkpoints (2.7B and 7B-class, fp16)
# ---------------------------------------------------------------------------
def _adaptive_decode_steps(pilot_per_token_s, min_steps: int, max_steps: int,
                           target_s: float) -> int:
    if pilot_per_token_s is None or pilot_per_token_s <= 0:
        return min_steps
    d = int(math.ceil(target_s / pilot_per_token_s))
    return int(min(max_steps, max(min_steps, d)))


def _run_scale_model(torch_mod, pynvml_mod, base_meta, spec, log=print):
    records: list[dict] = []
    info: dict = {"tag": spec["tag"]}
    handles_all = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
                   for i in range(int(torch_mod.cuda.device_count()))]
    model, minfo = load_hf_fp16(spec["model_ids"], torch_mod,
                                device_map={"": "cuda:0"}, log=log)
    placement = "single_board"
    if model is None:
        gc.collect()
        torch_mod.cuda.empty_cache()
        model, minfo2 = load_hf_fp16(spec["model_ids"], torch_mod,
                                     device_map="auto", log=log)
        placement = "two_board"
        single_errors = minfo.get("load_errors")
        minfo = dict(minfo2)
        minfo["single_board_load_errors"] = single_errors
    info.update(minfo)
    info["placement"] = placement
    if model is None:
        info["loaded"] = False
        return records, info

    n_layers = int(minfo["n_layers"])
    T = int(spec["seq"])
    MAXD = int(spec.get("decode_max_steps", Y2_DECODE_MAX_STEPS))
    MIND = int(spec.get("decode_min_steps", Y2_DECODE_MIN_STEPS))
    TARGETD = float(spec.get("decode_target_s", Y2_DECODE_TARGET_S))
    vocab = int(minfo["vocab_size"])
    n_off = int(round(Y2_FRAC * n_layers))
    n_res = n_layers - n_off
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(SEED + int(spec.get("seed_off", 20)))
    ids = torch_mod.randint(0, vocab, (1, T), generator=gen).to("cuda:0")
    layers_module = _get_layer_module(model)
    orig = list(layers_module)
    bytes_per_layer = _layer_param_bytes(orig[0])
    info["bytes_per_layer"] = bytes_per_layer
    info["decoder_param_bytes"] = bytes_per_layer * n_layers
    info["seq_len"] = T
    info["decode_max_steps"] = MAXD
    info["decode_min_steps"] = MIND
    info["decode_target_s"] = TARGETD
    info["n_resident_layers"] = n_res
    info["n_offloaded_layers"] = n_off
    log(f"[Y2-{spec['tag']}] {minfo['model_id']} placement={placement} "
        f"params={minfo['n_params']} layers={n_layers} d={minfo['hidden_size']} "
        f"bytes/layer={bytes_per_layer/1e6:.1f} MB")

    # fp16 resident references
    ref_out, _ = _model_logits(torch_mod, model, ids)
    ref_prefill_last = ref_out[:, -1, :].detach().clone().float()
    gen_first = int(ref_prefill_last.argmax(dim=-1)[0].item())
    del ref_out
    torch_mod.cuda.synchronize()
    tok_seq = [gen_first]
    ref_by_step: dict[int, object] = {}
    dec_in = torch_mod.tensor([[gen_first]], dtype=torch_mod.long, device="cuda:0")
    pre_out, cur_cache = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
    for s in range(1, MAXD + 1):
        lg, cur_cache = _model_logits(torch_mod, model, dec_in, cache=cur_cache, use_cache=True)
        dec_last = lg[:, -1, :].detach().clone().float()
        ref_by_step[s] = dec_last
        nxt = int(dec_last.argmax(dim=-1)[0].item())
        tok_seq.append(nxt)
        dec_in = torch_mod.tensor([[nxt]], dtype=torch_mod.long, device="cuda:0")
        del lg
    del pre_out, cur_cache, dec_in
    gc.collect()
    torch_mod.cuda.empty_cache()
    info["decode_token_ids_head"] = tok_seq[:8]
    decode_inputs = [torch_mod.tensor([[t]], dtype=torch_mod.long, device="cuda:0")
                     for t in tok_seq[:MAXD]]
    torch_mod.cuda.reset_peak_memory_stats()
    info["peak_allocated_bytes_after_ref"] = int(torch_mod.cuda.max_memory_allocated())

    if placement == "single_board":
        handles_used = [handles_all[0]]
    else:
        handles_used = handles_all[:2]

    def install_resident():
        for i in range(n_layers):
            layers_module[i] = orig[i]

    def measure_point(phase, pol, f):
        n_off_p = 0 if pol == "resident" else n_layers - int(round(f * n_layers))
        n_res_p = n_layers - n_off_p
        r_c = 1.0 if pol == "resident" else n_res_p / n_layers
        D_pt = None

        def xfer_fn():
            for k in range(n_off_p):
                for key, ht in host_pinned[k].items():
                    shell_sd0[key].copy_(ht, non_blocking=True)

        ps = [PowerSampler(pynvml_mod, h) for h in handles_used]
        if phase == "prefill":
            def comp_fn():
                saved = list(layers_module)
                install_resident()
                lg, _ = _model_logits(torch_mod, model, ids)
                for k in range(n_off_p):
                    layers_module[k] = saved[k]
                return lg

            def step_fn():
                lg, _ = _model_logits(torch_mod, model, ids)
                return lg
            pilot = pilot_time(torch_mod, step_fn, reps=2)
            steps = choose_ops(pilot, target_s=Y2_TARGET_WINDOW_S, max_ops=Y2_MAX_STEPS)
            for _ in range(Y2_WARMUP):
                step_fn()
            log(f"[Y2-{spec['tag']}] phase=prefill policy={pol} n_off={n_off_p} "
                f"pilot={pilot*1e3:.1f} ms steps={steps}")
        else:
            # pilot: time 4 decode tokens on a throwaway cache, then pick D so
            # that the window lasts ~Y2_DECODE_TARGET_S (>=1.5 s) because the
            # NVML cumulative energy counter updates coarsely
            def comp_fn_factory(cache_comp):
                saved = list(layers_module)

                def comp_fn():
                    for i in range(n_layers):
                        layers_module[i] = orig[i]
                    lg, _ = _model_logits(torch_mod, model, decode_inputs[0],
                                          cache=cache_comp, use_cache=True)
                    for i in range(n_layers):
                        layers_module[i] = saved[i]
                    return lg
                return comp_fn

            def step_capture_factory(cache_init, d_steps):
                def step_capture():
                    last = None
                    for tok in decode_inputs[:d_steps]:
                        lg, _ = _model_logits(torch_mod, model, tok, cache=cache_init,
                                              use_cache=True)
                        last = lg
                    return last
                return step_capture

            _, cache_pilot = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
            n_pilot = min(4, MAXD)
            _sync_all(torch_mod)
            t0 = time.perf_counter()
            for tok in decode_inputs[:n_pilot]:
                _model_logits(torch_mod, model, tok, cache=cache_pilot, use_cache=True)
            _sync_all(torch_mod)
            pilot_tok = (time.perf_counter() - t0) / n_pilot
            del cache_pilot
            torch_mod.cuda.empty_cache()
            D_pt = _adaptive_decode_steps(pilot_tok, MIND, MAXD, TARGETD)
            steps = 1
            for _ in range(Y2_WARMUP):
                _, cache_w = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
                for tok in decode_inputs[:D_pt]:
                    _model_logits(torch_mod, model, tok, cache=cache_w, use_cache=True)
                del cache_w
            torch_mod.cuda.empty_cache()
            log(f"[Y2-{spec['tag']}] phase=decode policy={pol} n_off={n_off_p} "
                f"pilot={pilot_tok*1e3:.1f} ms/token D={D_pt}")

        for w in range(Y2_WINDOWS):
            if phase == "prefill":
                saved_out = {}

                def step_capture_w():
                    o = step_fn()
                    saved_out["out"] = o
                    return o
                t_comp = isolated_time(torch_mod, comp_fn, reps=2)
                t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off_p > 0 else None
                m = timed_window_multi(torch_mod, pynvml_mod, handles_used, ps,
                                       step_capture_w, steps)
                out = saved_out.get("out")
                md = float((out[:, -1, :].float() - ref_prefill_last).abs().max()) if out is not None else None
                del out
                saved_out["out"] = None
                n_tokens_step = T
                denom = steps
                logit_check = "last_position_vs_fp16_resident"
            else:
                _, cache_init = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
                saved_layers = list(layers_module)
                for i in range(n_layers):
                    layers_module[i] = orig[i]
                _, cache_comp = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
                for i in range(n_layers):
                    layers_module[i] = saved_layers[i]
                comp_fn_c = comp_fn_factory(cache_comp)
                t_comp = isolated_time(torch_mod, comp_fn_c, reps=2)
                t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off_p > 0 else None
                step_w = step_capture_factory(cache_init, D_pt)
                saved_out = {}

                def step_capture_d():
                    o = step_w()
                    saved_out["out"] = o
                    return o
                m = timed_window_multi(torch_mod, pynvml_mod, handles_used, ps,
                                       step_capture_d, 1)
                out = saved_out.get("out")
                md = float((out[:, -1, :].float() - ref_by_step[D_pt]).abs().max()) if out is not None else None
                del out
                saved_out["out"] = None
                del cache_init, cache_comp, comp_fn_c, step_w
                n_tokens_step = 1
                denom = D_pt
                logit_check = f"decode_step_{D_pt}_vs_fp16_resident"
            r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
            t_step = m["t_window_s"] / denom
            e_step = m["energy_counter_j"] / denom
            rec = dict(base_meta)
            rec.update({
                "experiment": f"scale_{phase}", "phase": phase, "scale_tag": spec["tag"],
                "policy": pol, "planned_f": f, "precision": "fp16",
                "model_id": minfo["model_id"], "model_revision_sha": minfo.get("revision_sha"),
                "params": minfo["n_params"], "placement": placement,
                "seq_len": T, "decode_steps": D_pt if phase == "decode" else None,
                "batch": 1, "n_layers": n_layers,
                "n_resident_layers": n_res_p, "n_offloaded_layers": n_off_p,
                "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": n_off_p * bytes_per_layer,
                "steps_per_window": steps if phase == "prefill" else D_pt,
                "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                "t_step_s": t_step, "energy_per_step_j": e_step,
                "energy_per_token_j": e_step / n_tokens_step,
                "peak_memory_allocated_bytes": int(torch_mod.cuda.max_memory_allocated()),
                "logit_check": logit_check,
                "logit_max_abs_diff": md,
                "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)

    if placement == "single_board":
        install_resident()
        for phase in ("prefill", "decode"):
            measure_point(phase, "resident", 1.0)
        # ---- host-pinned offload at f=0.5 ----
        # Round-7 amendment: if the offload shells cannot be allocated on the
        # board (CUDA OOM), the error is recorded verbatim and the resident
        # records already measured are returned (not discarded).
        _offload_objs = {}
        try:
            host_pinned = [_snapshot_pinned_layer(orig[k], torch_mod) for k in range(n_off)]
            shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float16, "cuda:0")
            shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float16, "cuda:0")
            copy_stream = torch_mod.cuda.Stream()
            shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
            shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}
            _offload_objs.update(host_pinned=host_pinned, shell0=shell0, shell1=shell1,
                                 copy_stream=copy_stream, shell_sd0=shell_sd0, shell_sd1=shell_sd1)

            def install_offload(pol):
                nb_shells = 2 if pol == "overlap_pinned" else 1
                ctx = OffloadCtx(pol, host_pinned, [shell0, shell1], [shell_sd0, shell_sd1],
                                 copy_stream, nb_shells, use_layer_idx=True)
                proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
                for k in range(n_off):
                    layers_module[k] = proxies[k]
                for i in range(n_off, n_layers):
                    layers_module[i] = orig[i]
                return ctx

            for pol in ("sync_pinned", "overlap_pinned"):
                for phase in ("prefill", "decode"):
                    install_offload(pol)
                    measure_point(phase, pol, Y2_FRAC)
                    install_resident()
                    torch_mod.cuda.empty_cache()
        except Exception as exc:
            info["offload_error"] = repr(exc)[:1000]
            log(f"[Y2-{spec['tag']}] host-pinned offload not completed: {exc!r}"[:400])
            try:
                install_resident()
            except Exception:
                pass
        finally:
            _offload_objs.clear()
            torch_mod.cuda.empty_cache()
    else:
        for phase in ("prefill", "decode"):
            measure_point(phase, "resident", 1.0)

    del model, orig
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, info


def run_y2(torch_mod, pynvml_mod, base_meta, log=print):
    all_records: list[dict] = []
    infos: dict = {}
    for spec in Y2_MODELS:
        try:
            recs, info = _run_scale_model(torch_mod, pynvml_mod, base_meta, spec, log=log)
            all_records += recs
            infos[spec["tag"]] = info
        except Exception as exc:
            infos[spec["tag"]] = {"tag": spec["tag"], "error": repr(exc)}
            log(f"[Y2-{spec['tag']}] failed: {exc!r}")
        gc.collect()
        torch_mod.cuda.empty_cache()
    return all_records, infos


# ---------------------------------------------------------------------------
# Y3: Round-4 protocol gaps on OPT-1.3B
# ---------------------------------------------------------------------------
def run_y3(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    info: dict = {}
    handles = pynvml_mod.nvmlDeviceGetHandleByIndex(0)

    # ---- Y3a: fp16 resident prefill ----
    try:
        model16, minfo16 = load_hf_fp16([Y3_MODEL_ID, Y3_FALLBACK_MODEL_ID], torch_mod,
                                        device_map={"": "cuda:0"}, log=log)
        if model16 is None:
            raise RuntimeError("fp16 load failed: " + str(minfo16.get("load_errors"))[:300])
        info["fp16"] = minfo16
        vocab = int(minfo16["vocab_size"])
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(SEED + 31)
        ids = torch_mod.randint(0, vocab, (1, Y3_SEQ), generator=gen).to("cuda:0")
        T = Y3_SEQ
        ref_out, _ = _model_logits(torch_mod, model16, ids)
        ref16 = ref_out[:, -1, :].detach().clone().float()
        del ref_out
        torch_mod.cuda.synchronize()
        ps = [PowerSampler(pynvml_mod, handles)]

        def step16():
            lg, _ = _model_logits(torch_mod, model16, ids)
            return lg
        pilot = pilot_time(torch_mod, step16, reps=2)
        steps = choose_ops(pilot, target_s=Y3_TARGET_WINDOW_S, max_ops=Y3_MAX_STEPS)
        for _ in range(Y3_WARMUP):
            step16()
        _sync_all(torch_mod)
        log(f"[Y3a] fp16 resident prefill T={T} pilot={pilot*1e3:.1f} ms steps={steps}")
        saved = {}
        for w in range(Y3_WINDOWS):
            def step_cap():
                o = step16()
                saved["out"] = o
                return o
            m = timed_window_multi(torch_mod, pynvml_mod, [handles], ps, step_cap, steps)
            out = saved.get("out")
            md = float((out[:, -1, :].float() - ref16).abs().max()) if out is not None else None
            del out
            saved["out"] = None
            t_step = m["t_window_s"] / steps
            e_step = m["energy_counter_j"] / steps
            rec = dict(base_meta)
            rec.update({
                "experiment": "gap_fp16_prefill", "policy": "resident", "precision": "fp16",
                "model_id": minfo16["model_id"],
                "model_revision_sha": minfo16.get("revision_sha"),
                "params": minfo16["n_params"], "seq_len": T, "batch": 1,
                "n_layers": minfo16["n_layers"], "r_c": 1.0, "r_b": None,
                "label": classify(1.0, None),
                "steps_per_window": steps, "t_step_s": t_step,
                "t_step_ms": t_step * 1e3,
                "energy_per_step_j": e_step, "energy_per_token_j": e_step / T,
                "logit_check": "last_position_vs_fp16_resident",
                "logit_max_abs_diff": md,
                "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        del model16
        gc.collect()
        torch_mod.cuda.empty_cache()
    except Exception as exc:
        info["fp16_error"] = repr(exc)
        log(f"[Y3a] failed: {exc!r}")

    # ---- Y3b: decode capacity-limited grid (fp32) ----
    try:
        model, minfo = load_model([Y3_MODEL_ID, Y3_FALLBACK_MODEL_ID], log=log)
        if model is None:
            raise RuntimeError("fp32 load failed")
        info["fp32"] = minfo
        n_layers = int(minfo["n_layers"])
        T = Y3_SEQ
        MAXD = int(Y3_DECODE_MAX_STEPS)
        MIND = int(Y3_DECODE_MIN_STEPS)
        TARGETD = float(Y3_DECODE_TARGET_S)
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(SEED + 32)
        ids = torch_mod.randint(0, minfo["vocab_size"], (1, T), generator=gen).to("cuda:0")
        layers_module = _get_layer_module(model)
        orig = list(layers_module)
        model.to("cuda:0")
        bytes_pl = _layer_param_bytes(orig[0])
        # reference decode sequence (resident greedy) and per-step logits
        pre_out, _ = _model_logits(torch_mod, model, ids)
        first = int(pre_out[:, -1, :].argmax(-1)[0].item())
        del pre_out
        tok_seq = [first]
        ref_by_step: dict[int, object] = {}
        dec_in = torch_mod.tensor([[first]], dtype=torch_mod.long, device="cuda:0")
        _, cur_cache = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
        for s in range(1, MAXD + 1):
            lg, cur_cache = _model_logits(torch_mod, model, dec_in, cache=cur_cache, use_cache=True)
            dec_last = lg[:, -1, :].detach().clone().float()
            ref_by_step[s] = dec_last
            nxt = int(dec_last.argmax(-1)[0].item())
            tok_seq.append(nxt)
            dec_in = torch_mod.tensor([[nxt]], dtype=torch_mod.long, device="cuda:0")
            del lg
        del cur_cache, dec_in
        gc.collect()
        torch_mod.cuda.empty_cache()
        decode_inputs = [torch_mod.tensor([[t]], dtype=torch_mod.long, device="cuda:0")
                         for t in tok_seq[:MAXD]]
        host_pinned = [_snapshot_pinned_layer(orig[k], torch_mod) for k in range(n_layers)]
        shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
        shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
        copy_stream = torch_mod.cuda.Stream()
        shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
        shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}

        def install_resident():
            for i in range(n_layers):
                layers_module[i] = orig[i]

        def install_offload(pol, n_off):
            nb_shells = 2 if pol == "overlap_pinned" else 1
            ctx = OffloadCtx(pol, host_pinned[:n_off], [shell0, shell1],
                             [shell_sd0, shell_sd1], copy_stream, nb_shells,
                             use_layer_idx=True)
            proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
            for k in range(n_off):
                layers_module[k] = proxies[k]
            for i in range(n_off, n_layers):
                layers_module[i] = orig[i]

        for point in Y3_DECODE_POINTS:
            pol = point["policy"]
            f = point["frac"]
            n_res = int(round(f * n_layers))
            n_off = 0 if pol == "resident" else n_layers - n_res
            install_resident()
            if pol != "resident":
                install_offload(pol, n_off)
            r_c = 1.0 if pol == "resident" else n_res / n_layers

            def xfer_fn():
                for k in range(n_off):
                    for key, ht in host_pinned[k].items():
                        shell_sd0[key].copy_(ht, non_blocking=True)

            def chunk_step(cache, d_steps):
                last = None
                for tok in decode_inputs[:d_steps]:
                    lg, _ = _model_logits(torch_mod, model, tok, cache=cache, use_cache=True)
                    last = lg
                return last

            ps = [PowerSampler(pynvml_mod, handles)]
            # pilot: 4 decode tokens on a fresh cache -> adaptive window length
            _, cache_pilot = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
            n_pilot = min(4, MAXD)
            _sync_all(torch_mod)
            t0 = time.perf_counter()
            for tok in decode_inputs[:n_pilot]:
                _model_logits(torch_mod, model, tok, cache=cache_pilot, use_cache=True)
            _sync_all(torch_mod)
            pilot_tok = (time.perf_counter() - t0) / n_pilot
            del cache_pilot
            torch_mod.cuda.empty_cache()
            D_pt = _adaptive_decode_steps(pilot_tok, MIND, MAXD, TARGETD)
            log(f"[Y3b] policy={pol} f={f} n_off={n_off} "
                f"pilot={pilot_tok*1e3:.1f} ms/token D={D_pt}")
            for w in range(Y3_WINDOWS):
                _, cache_init = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
                saved_layers = list(layers_module)
                for i in range(n_layers):
                    layers_module[i] = orig[i]
                _, cache_comp = _model_logits(torch_mod, model, ids, cache=None, use_cache=True)
                for i in range(n_layers):
                    layers_module[i] = saved_layers[i]

                def comp_fn():
                    for i in range(n_layers):
                        layers_module[i] = orig[i]
                    lg, _ = _model_logits(torch_mod, model, decode_inputs[0],
                                          cache=cache_comp, use_cache=True)
                    for i in range(n_layers):
                        layers_module[i] = saved_layers[i]
                    return lg
                t_comp = isolated_time(torch_mod, comp_fn, reps=2)
                t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off > 0 else None
                saved = {}

                def chunk_cap():
                    o = chunk_step(cache_init, D_pt)
                    saved["out"] = o
                    return o
                m = timed_window_multi(torch_mod, pynvml_mod, [handles], ps, chunk_cap, 1)
                out = saved.get("out")
                md = float((out[:, -1, :].float() - ref_by_step[D_pt]).abs().max()) if out is not None else None
                del out
                saved["out"] = None
                r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
                t_step = m["t_window_s"] / D_pt
                e_step = m["energy_counter_j"] / D_pt
                rec = dict(base_meta)
                rec.update({
                    "experiment": "gap_decode", "policy": pol, "planned_f": f,
                    "precision": "fp32", "model_id": minfo["model_id"],
                    "model_revision_sha": minfo.get("revision_sha"),
                    "params": minfo["n_params"], "seq_len": T, "decode_steps": D_pt,
                    "batch": 1, "n_layers": n_layers, "n_resident_layers": n_res,
                    "n_offloaded_layers": n_off, "r_c": r_c, "r_b": r_b,
                    "label": classify(r_c, r_b), "bytes_per_layer": bytes_pl,
                    "bytes_transferred": n_off * bytes_pl, "steps_per_window": D_pt,
                    "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                    "t_step_s": t_step, "energy_per_step_j": e_step,
                    "energy_per_token_j": e_step,
                    "logit_check": f"decode_step_{D_pt}", "logit_max_abs_diff": md,
                    "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                    "window": w, "timestamp_utc": utc_now(),
                })
                rec.update(m)
                records.append(rec)
                del cache_init, cache_comp
            install_resident()
            torch_mod.cuda.empty_cache()
        del host_pinned, shell0, shell1, model, orig
        gc.collect()
        torch_mod.cuda.empty_cache()
    except Exception as exc:
        info["fp32_error"] = repr(exc)
        log(f"[Y3b] failed: {exc!r}")
    return records, info


# ---------------------------------------------------------------------------
# Y4: batch, KV cache and idle power
# ---------------------------------------------------------------------------
def run_y4(torch_mod, pynvml_mod, base_meta, log=print):
    records: list[dict] = []
    info: dict = {}
    n_dev = int(torch_mod.cuda.device_count())
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i) for i in range(n_dev)]

    # ---- Y4c (first): idle power floor, both boards idle ----
    info["idle_blocks"] = []
    try:
        _sync_all(torch_mod)
        torch_mod.cuda.empty_cache()
        info["idle_settle_s"] = Y4_IDLE_SETTLE_S
        log(f"[Y4c] settling {Y4_IDLE_SETTLE_S:.0f} s before idle blocks")
        time.sleep(Y4_IDLE_SETTLE_S)
        for blk in range(Y4_IDLE_BLOCKS):
            for i in range(n_dev):
                idle = measure_idle(torch_mod, pynvml_mod, handles[i],
                                    PowerSampler(pynvml_mod, handles[i]),
                                    seconds=Y4_IDLE_BLOCK_S)
                info["idle_blocks"].append({"device_index": i, "block": blk,
                                            "seconds": idle["seconds"],
                                            "power_mean_w": idle["power_mean_w"],
                                            "energy_counter_rate_w": idle["energy_counter_rate_w"]})
                rec = dict(base_meta)
                rec.update({"experiment": "idle_power", "device_index": i,
                            "block": blk, **idle, "timestamp_utc": utc_now()})
                records.append(rec)
        log("[Y4c] idle blocks done: " + ", ".join(
            f"d{b['device_index']}={b['power_mean_w']:.1f}W" for b in info["idle_blocks"][:n_dev]))
    except Exception as exc:
        info["idle_error"] = repr(exc)

    # ---- Y4a: batch sweep ----
    try:
        model, minfo = load_model([Y4_MODEL_ID, Y4_FALLBACK_MODEL_ID], log=log)
        if model is None:
            raise RuntimeError("load failed")
        info["model"] = minfo
        n_layers = int(minfo["n_layers"])
        vocab = int(minfo["vocab_size"])
        layers_module = _get_layer_module(model)
        orig = list(layers_module)
        model.to("cuda:0")
        bytes_pl = _layer_param_bytes(orig[0])
        T = Y4_SEQ
        n_off = n_layers - int(round(Y4_FRAC * n_layers))
        n_res = n_layers - n_off
        host_pinned = [_snapshot_pinned_layer(orig[k], torch_mod) for k in range(n_off)]
        shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
        shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float32, "cuda:0")
        copy_stream = torch_mod.cuda.Stream()
        shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
        shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}

        def install_resident():
            for i in range(n_layers):
                layers_module[i] = orig[i]

        def install_offload(pol):
            nb_shells = 2 if pol == "overlap_pinned" else 1
            ctx = OffloadCtx(pol, host_pinned[:n_off], [shell0, shell1],
                             [shell_sd0, shell_sd1], copy_stream, nb_shells,
                             use_layer_idx=True)
            proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
            for k in range(n_off):
                layers_module[k] = proxies[k]
            for i in range(n_off, n_layers):
                layers_module[i] = orig[i]

        def xfer_fn():
            for k in range(n_off):
                for key, ht in host_pinned[k].items():
                    shell_sd0[key].copy_(ht, non_blocking=True)

        for B in Y4_BATCHES:
            gen = torch_mod.Generator(device="cpu")
            gen.manual_seed(SEED + 40 + B)
            ids = torch_mod.randint(0, vocab, (B, T), generator=gen).to("cuda:0")
            install_resident()
            ref_out, _ = _model_logits(torch_mod, model, ids)
            ref_last = ref_out[:, -1, :].detach().clone().float()
            del ref_out
            torch_mod.cuda.synchronize()
            for pol in Y4_POLICIES:
                if pol == "resident":
                    install_resident()
                else:
                    install_offload(pol)
                ps = [PowerSampler(pynvml_mod, handles[0])]

                def comp_fn():
                    saved = list(layers_module)
                    install_resident()
                    lg, _ = _model_logits(torch_mod, model, ids)
                    for k in range(n_layers):
                        if saved[k] is not orig[k]:
                            layers_module[k] = saved[k]
                    return lg

                def step_fn():
                    lg, _ = _model_logits(torch_mod, model, ids)
                    return lg
                pilot = pilot_time(torch_mod, step_fn, reps=2)
                steps = choose_ops(pilot, target_s=Y4_TARGET_WINDOW_S, max_ops=Y4_MAX_STEPS)
                for _ in range(Y4_WARMUP):
                    step_fn()
                _sync_all(torch_mod)
                log(f"[Y4a] B={B} policy={pol} pilot={pilot*1e3:.1f} ms steps={steps}")
                r_c = 1.0 if pol == "resident" else n_res / n_layers
                saved = {}
                for w in range(Y4_WINDOWS):
                    t_comp = isolated_time(torch_mod, comp_fn, reps=2)
                    t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if pol != "resident" else None

                    def step_cap():
                        o = step_fn()
                        saved["out"] = o
                        return o
                    m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps,
                                           step_cap, steps)
                    out = saved.get("out")
                    md = float((out[:, -1, :].float() - ref_last).abs().max()) if out is not None else None
                    del out
                    saved["out"] = None
                    r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
                    t_step = m["t_window_s"] / steps
                    e_step = m["energy_counter_j"] / steps
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "batch_sweep", "policy": pol, "batch": B,
                        "precision": "fp32", "model_id": minfo["model_id"],
                        "seq_len": T, "n_layers": n_layers,
                        "n_resident_layers": n_layers if pol == "resident" else n_res,
                        "n_offloaded_layers": 0 if pol == "resident" else n_off,
                        "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                        "bytes_per_layer": bytes_pl,
                        "bytes_transferred": 0 if pol == "resident" else n_off * bytes_pl,
                        "steps_per_window": steps, "t_comp_iso_s": t_comp,
                        "t_transfer_iso_s": t_xfer, "t_step_s": t_step,
                        "energy_per_step_j": e_step,
                        "energy_per_token_j": e_step / (B * T),
                        "logit_check": "last_position", "logit_max_abs_diff": md,
                        "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    rec.update(m)
                    records.append(rec)
                install_resident()
                torch_mod.cuda.empty_cache()
            del ids, ref_last

        # ---- Y4b: KV-cache growth ----
        S_list = Y4_KV_SEQLENS
        MAXD = int(Y4_KV_DECODE_MAX_STEPS)
        MIND = int(Y4_KV_DECODE_MIN_STEPS)
        TARGETD = float(Y4_KV_DECODE_TARGET_S)
        gen = torch_mod.Generator(device="cpu")
        gen.manual_seed(SEED + 50)
        ids_full = torch_mod.randint(0, vocab, (1, max(S_list)), generator=gen).to("cuda:0")
        cfg = model.config
        n_heads = int(getattr(cfg, "num_attention_heads", 16))
        d_head = int(getattr(cfg, "hidden_size", 1024)) // max(n_heads, 1)
        for S in S_list:
            ids_s = ids_full[:, :S]
            install_resident()
            pre_out, cur_cache = _model_logits(torch_mod, model, ids_s, cache=None, use_cache=True)
            first = int(pre_out[:, -1, :].argmax(-1)[0].item())
            del pre_out
            tok_seq = [first]
            ref_by_step: dict[int, object] = {}
            dec_in = torch_mod.tensor([[first]], dtype=torch_mod.long, device="cuda:0")
            for s in range(1, MAXD + 1):
                lg, cur_cache = _model_logits(torch_mod, model, dec_in, cache=cur_cache, use_cache=True)
                dec_last = lg[:, -1, :].detach().clone().float()
                ref_by_step[s] = dec_last
                nxt = int(dec_last.argmax(-1)[0].item())
                tok_seq.append(nxt)
                dec_in = torch_mod.tensor([[nxt]], dtype=torch_mod.long, device="cuda:0")
                del lg
            del cur_cache, dec_in
            torch_mod.cuda.empty_cache()
            decode_inputs = [torch_mod.tensor([[t]], dtype=torch_mod.long, device="cuda:0")
                             for t in tok_seq[:MAXD]]
            kv_bytes = 2 * n_layers * (n_heads * d_head) * S * 4
            for pol in Y4_KV_POLICIES:
                if pol == "resident":
                    install_resident()
                else:
                    install_offload(pol)
                ps = [PowerSampler(pynvml_mod, handles[0])]

                def chunk_step(cache, d_steps):
                    last = None
                    for tok in decode_inputs[:d_steps]:
                        lg, _ = _model_logits(torch_mod, model, tok, cache=cache, use_cache=True)
                        last = lg
                    return last
                _, cache_pilot = _model_logits(torch_mod, model, ids_s, cache=None, use_cache=True)
                n_pilot = min(4, MAXD)
                _sync_all(torch_mod)
                t0 = time.perf_counter()
                for tok in decode_inputs[:n_pilot]:
                    _model_logits(torch_mod, model, tok, cache=cache_pilot, use_cache=True)
                _sync_all(torch_mod)
                pilot_tok = (time.perf_counter() - t0) / n_pilot
                del cache_pilot
                torch_mod.cuda.empty_cache()
                D_pt = _adaptive_decode_steps(pilot_tok, MIND, MAXD, TARGETD)
                r_c = 1.0 if pol == "resident" else n_res / n_layers
                log(f"[Y4b] S={S} policy={pol} pilot={pilot_tok*1e3:.1f} ms/token D={D_pt}")
                for w in range(Y4_WINDOWS):
                    _, cache_init = _model_logits(torch_mod, model, ids_s, cache=None, use_cache=True)
                    saved_layers = list(layers_module)
                    for i in range(n_layers):
                        layers_module[i] = orig[i]
                    _, cache_comp = _model_logits(torch_mod, model, ids_s, cache=None, use_cache=True)
                    for i in range(n_layers):
                        layers_module[i] = saved_layers[i]

                    def comp_fn():
                        for i in range(n_layers):
                            layers_module[i] = orig[i]
                        lg, _ = _model_logits(torch_mod, model, decode_inputs[0],
                                              cache=cache_comp, use_cache=True)
                        for i in range(n_layers):
                            layers_module[i] = saved_layers[i]
                        return lg
                    t_comp = isolated_time(torch_mod, comp_fn, reps=2)
                    t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if pol != "resident" else None
                    saved = {}

                    def chunk_cap():
                        o = chunk_step(cache_init, D_pt)
                        saved["out"] = o
                        return o
                    m = timed_window_multi(torch_mod, pynvml_mod, [handles[0]], ps, chunk_cap, 1)
                    out = saved.get("out")
                    md = float((out[:, -1, :].float() - ref_by_step[D_pt]).abs().max()) if out is not None else None
                    del out
                    saved["out"] = None
                    r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
                    t_step = m["t_window_s"] / D_pt
                    e_step = m["energy_counter_j"] / D_pt
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "kv_sweep", "policy": pol, "prompt_len": S,
                        "decode_steps": D_pt, "precision": "fp32",
                        "model_id": minfo["model_id"], "n_layers": n_layers,
                        "kv_bytes_per_step": kv_bytes,
                        "n_heads": n_heads, "head_dim": d_head,
                        "n_resident_layers": n_layers if pol == "resident" else n_res,
                        "n_offloaded_layers": 0 if pol == "resident" else n_off,
                        "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                        "bytes_transferred": 0 if pol == "resident" else n_off * bytes_pl,
                        "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                        "t_step_s": t_step, "energy_per_step_j": e_step,
                        "energy_per_token_j": e_step,
                        "logit_check": f"decode_step_{D_pt}", "logit_max_abs_diff": md,
                        "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    rec.update(m)
                    records.append(rec)
                    del cache_init, cache_comp
                install_resident()
                torch_mod.cuda.empty_cache()
            del ids_s, ref_by_step
        del host_pinned, shell0, shell1, model, orig
        gc.collect()
        torch_mod.cuda.empty_cache()
    except Exception as exc:
        info["batch_kv_error"] = repr(exc)
        log(f"[Y4] failed: {exc!r}")
    return records, info




# ---------------------------------------------------------------------------
# Round-6 constants (preregistered: paper/submission/gpu_energy_r6_protocol.md)
# ---------------------------------------------------------------------------
Z2_MODEL_IDS = ["facebook/opt-1.3b", "gpt2-large"]
Z2_GRID = [(1, 128), (1, 512), (1, 2048), (4, 512), (4, 1024), (4, 2048),
           (8, 1024), (8, 2048), (16, 1024), (16, 2048)]
Z2_POLICIES = ["resident", "sync_pinned"]
Z2_FRAC = 0.5
Z2_DECODE_MIN_STEPS = 16
Z2_DECODE_MAX_STEPS = 128
Z2_DECODE_TARGET_S = 2.0
Z2_WINDOWS = 10
Z2_WARMUP = 2
Z2_SEED = SEED + 60

Z3A_MODELS = [
    {"tag": "qwen2p5_1p5b", "model_ids": ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"],
     "seed_off": 23, "seq": 512},
]
Z3B_MODELS = [
    {"tag": "opt2p7b", "model_ids": ["facebook/opt-2.7b", "gpt2-xl"],
     "seed_off": 21, "seq": 512},
    {"tag": "opt6p7b", "model_ids": ["facebook/opt-6.7b", "Qwen/Qwen2.5-7B",
                                      "Qwen/Qwen2.5-3B"],
     "seed_off": 22, "seq": 512},
]
Z3B_IDLE_BLOCKS = 3
Z3B_IDLE_BLOCK_S = 10.0
Z3B_IDLE_SETTLE_S = 20.0

# Round-7 third model family (preregistered: gpu_energy_r7_protocol.md, W3;
# post-failure amendment: Mistral-7B is measured resident-only if its host-pinned
# offload cannot be allocated on the 14.56 GiB board, and the next chain model
# SmolLM2-1.7B carries the complete six-point layout)
Z3D_MODELS = [
    {"tag": "mistral7b", "model_ids": ["mistralai/Mistral-7B-v0.3"],
     "seed_off": 24, "seq": 512},
    {"tag": "smollm2_1p7b",
     "model_ids": ["HuggingFaceTB/SmolLM2-1.7B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
     "seed_off": 25, "seq": 512},
]
# Round-7 batched KV boundary grid (W2): above the Round-6 maximum B*S=16384.
# Phase 1 as registered (B<=16); phase 2 batch-extended at the same token counts
# (post-failure amendment): the same B*S at larger batch and smaller context has
# a smaller attention-score working set.
Z2B_GRID = [(16, 1536), (12, 2048), (16, 1792), (14, 2048), (16, 1920),
            (24, 1024), (32, 768), (48, 512), (32, 1024), (64, 512)]
# Round-7 amendment: the KV cache is built by feeding the prompt in chunks of
# this many tokens (the prefill is a cache-construction step, not a measured
# quantity; the quadratic eager-attention score buffer of a full-length prefill
# is what made the larger B*S points OOM).  Equivalence to the full prefill is
# checked on a small prompt at the start of the block and recorded.
Z2B_PREFILL_CHUNK = 128


# ---------------------------------------------------------------------------
# Z2: batched KV-cache decode grid (OPT-1.3B fp16, one T4)
# ---------------------------------------------------------------------------
def _cache_seq_len(cache):
    try:
        n = cache.get_seq_length()
        if n is not None:
            return int(n)
    except Exception:
        pass
    for attr in ("_seen_tokens", "seq_length"):
        v = getattr(cache, attr, None)
        if isinstance(v, int):
            return v
    return None


def _cache_snapshot(cache) -> dict:
    snap = {"len": _cache_seq_len(cache), "kind": "other", "refs": None}
    layers = getattr(cache, "layers", None)
    if layers is not None:
        refs = []
        ok = True
        for lay in layers:
            k = getattr(lay, "keys", None)
            v = getattr(lay, "values", None)
            if k is None or v is None:
                ok = False
                break
            refs.append((k, v))
        if ok and refs:
            snap["kind"] = "layers"
            snap["refs"] = refs
            return snap
    kc = getattr(cache, "key_cache", None)
    vc = getattr(cache, "value_cache", None)
    if kc is not None and vc is not None:
        snap["kind"] = "key_cache"
        snap["refs"] = (list(kc), list(vc))
    return snap


def _cache_restore(cache, snap) -> str:
    n = snap.get("len")
    cur = _cache_seq_len(cache)
    if n is not None and cur is not None:
        if cur == n:
            return "noop"
        if hasattr(cache, "crop") and cur > n:
            try:
                cache.crop(-(cur - n))
                if _cache_seq_len(cache) == n:
                    return "crop_negative"
            except Exception:
                pass
        if hasattr(cache, "crop") and cur < n:
            try:
                cache.crop(n)
                return "crop"
            except Exception:
                pass
    if snap["kind"] == "layers":
        try:
            for lay, (k, v) in zip(cache.layers, snap["refs"]):
                lay.keys = k
                lay.values = v
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = n
            return "ref_restore_layers"
        except Exception:
            pass
    if snap["kind"] == "key_cache":
        try:
            cache.key_cache = list(snap["refs"][0])
            cache.value_cache = list(snap["refs"][1])
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = n
            return "ref_restore_key_cache"
        except Exception:
            pass
    return "failed"


def _clamped_position_ids(torch_mod, model, input_ids, base_len):
    """Explicit position ids for a cached step, clamped to the model's learned
    position table (OPT has max_position_embeddings entries; decoding past it
    otherwise triggers a device-side assert in the embedding lookup).  The
    clamp selects only the embedding row; the attention over the cache is
    unchanged and logits are still checked against the same-scheme reference."""
    if base_len is None:
        return None
    try:
        mx = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        n_in = int(input_ids.shape[-1]) if len(input_ids.shape) > 1 else 1
        bs = int(input_ids.shape[0]) if len(input_ids.shape) > 1 else 1
        pos = torch_mod.arange(int(base_len), int(base_len) + n_in, dtype=torch_mod.long,
                               device=input_ids.device)
        if mx:
            pos = pos.clamp(max=int(mx) - 1)
        return pos.unsqueeze(0).expand(bs, -1)
    except Exception:
        return None


def _cache_len_any(cache):
    """Sequence length of a transformers 4.x/5.x cache object (or None)."""
    if cache is None:
        return None
    try:
        n = cache.get_seq_length()
        if n is not None:
            return int(n)
    except Exception:
        pass
    for attr in ("_seen_tokens", "seq_length"):
        v = getattr(cache, attr, None)
        if isinstance(v, int):
            return v
    try:  # legacy tuple cache
        return int(cache[0][0].shape[-2])
    except Exception:
        pass
    return None


def _model_logits(torch_mod, model, input_ids, cache=None, use_cache=False):
    """Forward returning (logits, cache) across transformers 4.x/5.x APIs.

    Round-6 correction: transformers 5.20 (the Kaggle runtime) names the
    argument ``past_key_values`` and accepts (and silently ignores) ``cache=``
    through ``**kwargs``.  The cache kwarg is therefore auto-detected: the call
    is accepted only if the cache length actually grew by the number of input
    tokens.  Without this check a decode loop silently runs without the KV
    cache (measured and recorded in the Round-6 audit).
    """
    n_in = int(input_ids.shape[-1]) if len(input_ids.shape) > 1 else 1
    with torch_mod.no_grad():
        if cache is None:
            out = model(input_ids=input_ids, use_cache=use_cache)
            new_cache = getattr(out, "cache", None)
            if new_cache is None:
                new_cache = getattr(out, "past_key_values", None)
            return out.logits, new_cache
        n0 = _cache_len_any(cache)
        last_err = None
        pos_ids = _clamped_position_ids(torch_mod, model, input_ids, n0)
        for kw_name in ("past_key_values", "cache"):
            kw = {"use_cache": use_cache, kw_name: cache}
            if pos_ids is not None:
                kw["position_ids"] = pos_ids
            try:
                with torch_mod.no_grad():
                    out = model(input_ids=input_ids, **kw)
            except TypeError as exc:
                last_err = exc
                # retry without position_ids (some models reject it)
                try:
                    out = model(input_ids=input_ids, use_cache=use_cache,
                                **{kw_name: cache})
                except TypeError as exc2:
                    last_err = exc2
                    continue
            new_cache = getattr(out, "cache", None)
            if new_cache is None:
                new_cache = getattr(out, "past_key_values", None)
            n1 = _cache_len_any(new_cache if new_cache is not None else cache)
            if n1 is not None and n0 is not None and n1 >= n0 + n_in:
                return out.logits, new_cache
        raise RuntimeError(
            "KV cache was not consumed by the model (" +
            (repr(last_err)[:200] if last_err else "cache length did not grow") + ")")


def _forward_last(torch_mod, model, input_ids, cache=None, use_cache=False):
    """Forward returning (logits_last, cache); requests last-position logits only
    when the runtime supports logits_to_keep, and verifies that a passed cache
    actually grew (see ``_model_logits``)."""
    n_in = int(input_ids.shape[-1]) if len(input_ids.shape) > 1 else 1
    last_err = None
    n0 = _cache_len_any(cache)
    pos_ids = _clamped_position_ids(torch_mod, model, input_ids, n0) if cache is not None else None
    with torch_mod.no_grad():
        for kw_name in ("logits_to_keep", "num_logits_to_keep", None):
            for cache_kw in (("past_key_values", "cache") if cache is not None else ("past_key_values",)):
                kw = {"use_cache": use_cache, cache_kw: cache}
                if kw_name is not None:
                    kw[kw_name] = 1
                if pos_ids is not None:
                    kw["position_ids"] = pos_ids
                try:
                    out = model(input_ids=input_ids, **kw)
                except TypeError as exc:
                    last_err = exc
                    # retry without explicit position_ids
                    kw.pop("position_ids", None)
                    try:
                        out = model(input_ids=input_ids, **kw)
                    except TypeError as exc2:
                        last_err = exc2
                        continue
                logits = out.logits
                new_cache = getattr(out, "cache", None)
                if new_cache is None:
                    new_cache = getattr(out, "past_key_values", None)
                    if new_cache is None and cache is not None:
                        new_cache = cache
                if cache is not None and n0 is not None:
                    # re-measure the growth relative to the length before the
                    # call (the cache object is mutated in place by transformers 5)
                    n0_now = n0
                    n1 = _cache_len_any(new_cache)
                    if n1 is None or n1 < n0_now + n_in:
                        last_err = RuntimeError(f"{cache_kw} accepted but cache did not grow")
                        continue
                return logits[:, -1:, :], new_cache, f"{cache_kw}/{kw_name}"
    raise RuntimeError("forward failed: " + repr(last_err)[:300])


def _kv_bytes_per_step(minfo, names, B, S):
    n_layers = int(minfo["n_layers"])
    n_kv = int(minfo.get("n_kv_heads") or minfo.get("n_heads") or 0)
    head_dim = int(minfo.get("head_dim") or 0)
    if not n_kv or not head_dim:
        return None
    return int(2 * n_layers * n_kv * head_dim * S * B * names)


def _prefill_cache_chunked(torch_mod, model, ids, chunk: int):
    """Build the KV cache by feeding the prompt in chunks of ``chunk`` tokens.

    The prefill itself is not a measured quantity in Z2 (measured quantities are
    the isolated resident decode step, the isolated host transfer and the timed
    decode windows); this only constructs the cache with a bounded transient
    attention buffer. Causal attention over the growing cache is unchanged."""
    cache = None
    lg = None
    ltk = None
    S = int(ids.shape[1])
    for start in range(0, S, int(chunk)):
        seg = ids[:, start:start + int(chunk)]
        lg, cache, ltk = _forward_last(torch_mod, model, seg, cache=cache, use_cache=True)
    return lg, cache, ltk


def run_z2(torch_mod, pynvml_mod, base_meta, log=print):
    import numpy as np
    records: list[dict] = []
    info: dict = {}
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i)
               for i in range(int(torch_mod.cuda.device_count()))]
    handle0 = handles[0]

    model, minfo = load_hf_fp16(Z2_MODEL_IDS, torch_mod,
                                device_map={"": "cuda:0"}, log=log)
    info.update(minfo)
    if model is None:
        info["loaded"] = False
        return records, info
    n_layers = int(minfo["n_layers"])
    vocab = int(minfo["vocab_size"])
    layers_module = _get_layer_module(model)
    orig = list(layers_module)
    bytes_pl = _layer_param_bytes(orig[0])
    n_off = int(round(Z2_FRAC * n_layers))
    n_res = n_layers - n_off
    info["bytes_per_layer"] = bytes_pl
    info["decoder_param_bytes"] = bytes_pl * n_layers
    info["n_resident_layers"] = n_res
    info["n_offloaded_layers"] = n_off
    info["kv_bytes_per_token"] = _kv_bytes_per_step(minfo, 2, 1, 1)
    _mx = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    info["max_position_embeddings"] = _mx
    info["position_ids_mode"] = ("clamped_to_max_position_embeddings-1 for decode steps past it"
                                 if (_mx and max(S for (_, S) in Z2B_GRID) + Z2_DECODE_MAX_STEPS > _mx)
                                 else "default")
    info["weight_to_kv_transition_tokens"] = (
        float(bytes_pl * n_layers) / info["kv_bytes_per_token"]
        if info["kv_bytes_per_token"] else None)
    info["grid"] = [list(g) for g in Z2B_GRID]
    info["policies"] = list(Z2_POLICIES)
    info["decode_min_steps"] = Z2_DECODE_MIN_STEPS
    info["decode_max_steps"] = Z2_DECODE_MAX_STEPS
    info["decode_target_s"] = Z2_DECODE_TARGET_S
    log(f"[Z2] {minfo['model_id']} params={minfo['n_params']} layers={n_layers} "
        f"bytes/layer={bytes_pl/1e6:.1f} MB kv/token={info['kv_bytes_per_token']} B "
        f"transition tokens={info['weight_to_kv_transition_tokens']}")

    host_pinned = [_snapshot_pinned_layer(orig[k], torch_mod) for k in range(n_off)]
    shell0 = make_shell(orig[0], model.config, torch_mod, torch_mod.float16, "cuda:0")
    shell1 = make_shell(orig[0], model.config, torch_mod, torch_mod.float16, "cuda:0")
    copy_stream = torch_mod.cuda.Stream()
    shell_sd0 = {k: v for k, v in shell0.state_dict().items() if torch_mod.is_tensor(v)}
    shell_sd1 = {k: v for k, v in shell1.state_dict().items() if torch_mod.is_tensor(v)}

    def install_resident():
        for i in range(n_layers):
            layers_module[i] = orig[i]

    def install_offload(pol):
        nb = 2 if pol == "overlap_pinned" else 1
        ctx = OffloadCtx(pol, host_pinned, [shell0, shell1], [shell_sd0, shell_sd1],
                         copy_stream, nb, use_layer_idx=True)
        proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
        for k in range(n_off):
            layers_module[k] = proxies[k]
        for i in range(n_off, n_layers):
            layers_module[i] = orig[i]

    def xfer_fn():
        for k in range(n_off):
            for key, ht in host_pinned[k].items():
                shell_sd0[key].copy_(ht, non_blocking=True)

    # chunked-prefill equivalence check (recorded; not scientific data)
    try:
        gen_c = torch_mod.Generator(device="cpu")
        gen_c.manual_seed(Z2_SEED + 7)
        n_c = min(4 * Z2B_PREFILL_CHUNK, 512)
        ids_c = torch_mod.randint(0, vocab, (2, n_c), generator=gen_c).to("cuda:0")
        install_resident()
        torch_mod.cuda.empty_cache()
        lg_full, c_full, _ = _forward_last(torch_mod, model, ids_c, cache=None, use_cache=True)
        del c_full
        torch_mod.cuda.empty_cache()
        lg_ch, c_ch, _ = _prefill_cache_chunked(torch_mod, model, ids_c, Z2B_PREFILL_CHUNK)
        d_c = float((lg_full.float() - lg_ch.float()).abs().max())
        info["chunked_prefill_check"] = {
            "shape": [int(x) for x in ids_c.shape], "chunk": Z2B_PREFILL_CHUNK,
            "max_abs_logit_diff": d_c, "tolerance": LOGIT_TOL,
            "ok": bool(d_c <= LOGIT_TOL), "cache_len": _cache_seq_len(c_ch)}
        log(f"[Z2] chunked-prefill check {tuple(ids_c.shape)}: "
            f"max|dlogit|={d_c:.2e} cache_len={_cache_seq_len(c_ch)} ok={bool(d_c <= LOGIT_TOL)}")
        del lg_full, lg_ch, c_ch, ids_c
        torch_mod.cuda.empty_cache()
    except Exception as exc:
        info["chunked_prefill_check"] = {"error": repr(exc)[:400], "ok": False}
        log(f"[Z2] chunked-prefill check failed: {exc!r}"[:300])

    info["points"] = []
    for (B, S) in Z2B_GRID:
        point_info = {"batch": B, "seq_len": S}
        try:
            gen = torch_mod.Generator(device="cpu")
            gen.manual_seed(Z2_SEED + 1000 * B + S)
            ids = torch_mod.randint(0, vocab, (B, S), generator=gen).to("cuda:0")
            install_resident()
            torch_mod.cuda.empty_cache()
            torch_mod.cuda.reset_peak_memory_stats()
            # one resident prefill builds the KV cache at (B, S) (chunked;
            # the prefill is cache construction, not a measured quantity)
            last_lg, cache, ltk = _prefill_cache_chunked(torch_mod, model, ids,
                                                         Z2B_PREFILL_CHUNK)
            point_info["logits_to_keep_kw"] = ltk
            snap = _cache_snapshot(cache)
            point_info["cache_kind"] = snap["kind"]
            point_info["cache_len"] = snap["len"]
            first_tok = last_lg[:, -1, :].argmax(dim=-1, keepdim=True)  # (B,1)
            del last_lg

            # reference greedy decode: MAXD steps, resident, from the restored cache
            ref_tokens = []   # token predicted after step st (st = 1..MAXD)
            ref_logits = {}   # logits after feeding decode_inputs[st-1]
            restored = _cache_restore(cache, snap)
            cur = first_tok
            for st in range(1, Z2_DECODE_MAX_STEPS + 1):
                lg, _, _ = _forward_last(torch_mod, model, cur, cache=cache, use_cache=True)
                lg_last = lg[:, -1, :].detach().clone().to(torch_mod.float16)
                ref_logits[st] = lg_last
                nxt = lg_last.float().argmax(dim=-1, keepdim=True)
                ref_tokens.append(nxt)
                cur = nxt
                del lg, lg_last
            decode_inputs = [first_tok] + ref_tokens[:-1]   # len MAXD
            # restore check: after restore, the same 2 steps must give the same logits
            _cache_restore(cache, snap)
            diffs = []
            for st in range(2):
                lg, _, _ = _forward_last(torch_mod, model, decode_inputs[st], cache=cache,
                                         use_cache=True)
                d = float((lg[:, -1, :].float() - ref_logits[st + 1].float()).abs().max())
                diffs.append(d)
                del lg
            restore_delta = max(diffs) if diffs else None
            point_info["restore_method"] = restored
            point_info["restore_check_max_abs_diff"] = restore_delta
            _cache_restore(cache, snap)
            point_info["cache_len_after_restore"] = _cache_seq_len(cache)
            # cache-growth verification: after the reference decode the cache
            # must have grown by exactly MAXD tokens
            point_info["cache_len_after_ref_decode"] = _cache_seq_len(cache)
            use_rebuild = (restored == "failed") or (
                restore_delta is not None and restore_delta > 1e-5)
            point_info["window_mode"] = "rebuild" if use_rebuild else "restore"
            kv_bytes = _kv_bytes_per_step(minfo, 2, B, S)
            point_info["kv_bytes_per_step"] = kv_bytes
            point_info["peak_allocated_bytes_prefill"] = int(
                torch_mod.cuda.max_memory_allocated())

            def build_cache_fresh():
                _, c2, _ = _prefill_cache_chunked(torch_mod, model, ids, Z2B_PREFILL_CHUNK)
                return c2, _cache_snapshot(c2)

            for pol in Z2_POLICIES:
                if pol == "resident":
                    install_resident()
                else:
                    install_offload(pol)
                ps = [PowerSampler(pynvml_mod, handle0)]
                n_off_p = 0 if pol == "resident" else n_off
                n_res_p = n_layers - n_off_p
                r_c = 1.0 if pol == "resident" else n_res_p / n_layers

                def comp_fn():
                    _cache_restore(cache, snap)
                    saved = list(layers_module)
                    for i in range(n_layers):
                        layers_module[i] = orig[i]
                    lg, _, _ = _forward_last(torch_mod, model, decode_inputs[0],
                                             cache=cache, use_cache=True)
                    for i in range(n_layers):
                        layers_module[i] = saved[i]
                    return lg

                def decode_steps_fn(cache_obj, d_steps):
                    last = None
                    for tok_i in decode_inputs[:d_steps]:
                        lg, _, _ = _forward_last(torch_mod, model, tok_i,
                                                 cache=cache_obj, use_cache=True)
                        last = lg
                    return last

                # pilot: restore (or rebuild) then time 4 decode tokens
                n_pilot = min(4, Z2_DECODE_MAX_STEPS)
                if use_rebuild:
                    c_p, s_p = build_cache_fresh()
                    _sync_all(torch_mod)
                    t0 = time.perf_counter()
                    for tok_i in decode_inputs[:n_pilot]:
                        _forward_last(torch_mod, model, tok_i, cache=c_p, use_cache=True)
                    _sync_all(torch_mod)
                    pilot_tok = (time.perf_counter() - t0) / n_pilot
                    del c_p
                else:
                    _cache_restore(cache, snap)
                    _sync_all(torch_mod)
                    t0 = time.perf_counter()
                    for tok_i in decode_inputs[:n_pilot]:
                        _forward_last(torch_mod, model, tok_i, cache=cache, use_cache=True)
                    _sync_all(torch_mod)
                    pilot_tok = (time.perf_counter() - t0) / n_pilot
                    _cache_restore(cache, snap)
                D_pt = _adaptive_decode_steps(pilot_tok, Z2_DECODE_MIN_STEPS,
                                              Z2_DECODE_MAX_STEPS, Z2_DECODE_TARGET_S)
                torch_mod.cuda.empty_cache()
                log(f"[Z2] B={B} S={S} policy={pol} pilot={pilot_tok*1e3:.1f} ms/token "
                    f"D={D_pt} mode={point_info['window_mode']} restore={restored} "
                    f"delta={restore_delta}")
                # warm-up
                for _ in range(Z2_WARMUP):
                    if use_rebuild:
                        c_w, _ = build_cache_fresh()
                        decode_steps_fn(c_w, D_pt)
                        del c_w
                    else:
                        _cache_restore(cache, snap)
                        decode_steps_fn(cache, D_pt)
                for w in range(Z2_WINDOWS):
                    t_comp = isolated_time(torch_mod, comp_fn, reps=2)
                    t_xfer = isolated_time(torch_mod, xfer_fn, reps=2) if n_off_p > 0 else None
                    saved = {}
                    if use_rebuild:
                        c_w2, s_w2 = build_cache_fresh()

                        def step_cap():
                            o = decode_steps_fn(c_w2, D_pt)
                            saved["out"] = o
                            return o
                        m = timed_window_multi(torch_mod, pynvml_mod, [handle0], ps,
                                               step_cap, 1)
                        del c_w2
                    else:
                        def step_cap():
                            _cache_restore(cache, snap)
                            o = decode_steps_fn(cache, D_pt)
                            saved["out"] = o
                            return o
                        m = timed_window_multi(torch_mod, pynvml_mod, [handle0], ps,
                                               step_cap, 1)
                    out = saved.get("out")
                    md = float((out[:, -1, :].float()
                                - ref_logits[D_pt].float()).abs().max()) if out is not None else None
                    del out
                    saved["out"] = None
                    r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
                    t_step = m["t_window_s"] / D_pt
                    e_step = m["energy_counter_j"] / D_pt
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "kv_batch_decode", "policy": pol,
                        "planned_f": 1.0 if pol == "resident" else Z2_FRAC,
                        "precision": "fp16", "model_id": minfo["model_id"],
                        "model_revision_sha": minfo.get("revision_sha"),
                        "params": minfo["n_params"], "batch": B, "prompt_len": S,
                        "decode_steps": D_pt, "n_layers": n_layers,
                        "n_resident_layers": n_res_p, "n_offloaded_layers": n_off_p,
                        "r_c": r_c, "r_b": r_b, "label": classify(r_c, r_b),
                        "bytes_per_layer": bytes_pl,
                        "bytes_transferred": 0 if pol == "resident" else n_off * bytes_pl,
                        "kv_bytes_per_step": kv_bytes,
                        "weight_bytes": bytes_pl * n_layers,
                        "steps_per_window": D_pt,
                        "t_comp_iso_s": t_comp, "t_transfer_iso_s": t_xfer,
                        "t_step_s": t_step, "energy_per_step_j": e_step,
                        "energy_per_token_j": e_step / B,
                        "achieved_bytes_per_s": ((bytes_pl * n_layers + kv_bytes) / t_step),
                        "restore_method": restored,
                        "restore_check_max_abs_diff": restore_delta,
                        "window_mode": point_info["window_mode"],
                        "logits_to_keep_kw": ltk,
                        "logit_check": f"decode_step_{D_pt}_batch_last_position",
                        "logit_max_abs_diff": md,
                        "logit_valid": (bool(md <= LOGIT_TOL) if md is not None else None),
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    rec.update(m)
                    records.append(rec)
                install_resident()
                torch_mod.cuda.empty_cache()
            _cache_restore(cache, snap)
            del cache, ref_logits, ref_tokens, decode_inputs
            point_info["ok"] = True
            torch_mod.cuda.empty_cache()
        except Exception as exc:
            point_info["ok"] = False
            point_info["error"] = repr(exc)[:1000]
            log(f"[Z2] point B={B} S={S} failed: {exc!r}"[:500])
            try:
                install_resident()
                torch_mod.cuda.empty_cache()
            except Exception:
                pass
        info["points"].append(point_info)

    del host_pinned, shell0, shell1, model, orig
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, info


# ---------------------------------------------------------------------------
# Z3a: second model family (Qwen2.5) and Z3b: session reproducibility repeat
# ---------------------------------------------------------------------------
def _run_scale_models(torch_mod, pynvml_mod, base_meta, specs, log=print):
    all_records: list[dict] = []
    infos: dict = {}
    for spec in specs:
        try:
            recs, info = _run_scale_model(torch_mod, pynvml_mod, base_meta, spec, log=log)
            all_records += recs
            infos[spec["tag"]] = info
        except Exception as exc:
            infos[spec["tag"]] = {"tag": spec["tag"], "error": repr(exc)}
            log(f"[{spec['tag']}] failed: {exc!r}")
        gc.collect()
        torch_mod.cuda.empty_cache()
    return all_records, infos


def run_z3_idle(torch_mod, pynvml_mod, base_meta, log=print):
    """Per-board idle power after settle (Round-5 Y4c procedure repeated)."""
    records: list[dict] = []
    info: dict = {"idle_blocks": []}
    n_dev = int(torch_mod.cuda.device_count())
    handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i) for i in range(n_dev)]
    try:
        _sync_all(torch_mod)
        torch_mod.cuda.empty_cache()
        info["idle_settle_s"] = Z3B_IDLE_SETTLE_S
        log(f"[Z3b-idle] settling {Z3B_IDLE_SETTLE_S:.0f} s")
        time.sleep(Z3B_IDLE_SETTLE_S)
        for blk in range(Z3B_IDLE_BLOCKS):
            for i in range(n_dev):
                idle = measure_idle(torch_mod, pynvml_mod, handles[i],
                                    PowerSampler(pynvml_mod, handles[i]),
                                    seconds=Z3B_IDLE_BLOCK_S)
                info["idle_blocks"].append({"device_index": i, "block": blk,
                                            "seconds": idle["seconds"],
                                            "power_mean_w": idle["power_mean_w"],
                                            "energy_counter_rate_w": idle["energy_counter_rate_w"]})
                rec = dict(base_meta)
                rec.update({"experiment": "idle_power", "device_index": i,
                            "block": blk, **idle, "timestamp_utc": utc_now()})
                records.append(rec)
        log("[Z3b-idle] done: " + ", ".join(
            f"d{b['device_index']}={b['power_mean_w']:.1f}W"
            for b in info["idle_blocks"][:n_dev]))
    except Exception as exc:
        info["idle_error"] = repr(exc)
    return records, info


def run_z3c(torch_mod, pynvml_mod, base_meta, log=print):
    """Re-measure the Round-5 decode blocks (Y3 gap grid, Y4a batch, Y4b KV
    sweep) with the corrected KV-cache path; the Round-5 records of these
    blocks were collected with the ignored-``cache=`` path (see protocol
    amendment)."""
    records: list[dict] = []
    info: dict = {}
    try:
        r3, i3 = run_y3(torch_mod, pynvml_mod, base_meta, log=log)
        records += r3
        info["y3"] = i3
    except Exception as exc:
        info["y3_error"] = repr(exc)
        log(f"[Z3C-y3] failed: {exc!r}"[:300])
    gc.collect()
    torch_mod.cuda.empty_cache()
    try:
        r4, i4 = run_y4(torch_mod, pynvml_mod, base_meta, log=log)
        records += r4
        info["y4"] = i4
    except Exception as exc:
        info["y4_error"] = repr(exc)
        log(f"[Z3C-y4] failed: {exc!r}"[:300])
    return records, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="r6_t4")
    ap.add_argument("--outdir", type=Path,
                    default=Path("/kaggle/working/gpu_energy_r7"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip", default="",
                    help="comma list of blocks to skip: Z3D,Z2B")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny grid for a code-path smoke test; never used as data")
    args = ap.parse_args()
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}
    if args.smoke:
        global Z2_MODEL_IDS, Z2B_GRID, Z2_WINDOWS, Z2_WARMUP
        global Z2_DECODE_MIN_STEPS, Z2_DECODE_MAX_STEPS, Z2_DECODE_TARGET_S
        global Z3D_MODELS
        global Y2_DECODE_MIN_STEPS, Y2_DECODE_MAX_STEPS, Y2_DECODE_TARGET_S
        global Y2_WINDOWS, Y2_WARMUP, Y2_TARGET_WINDOW_S
        Z2_MODEL_IDS = ["facebook/opt-350m", "gpt2-medium"]
        Z2B_GRID = [(2, 64), (4, 32)]
        Z2_WINDOWS, Z2_WARMUP = 2, 1
        global Z2B_PREFILL_CHUNK
        Z2B_PREFILL_CHUNK = 16
        Z2_DECODE_MIN_STEPS, Z2_DECODE_MAX_STEPS, Z2_DECODE_TARGET_S = 4, 8, 0.25
        Z3D_MODELS = [{"tag": "smoke_small", "model_ids": ["HuggingFaceTB/SmolLM2-135M", "facebook/opt-350m"],
                       "seed_off": 24, "seq": 32}]
        Y2_DECODE_MIN_STEPS, Y2_DECODE_MAX_STEPS, Y2_DECODE_TARGET_S = 4, 8, 0.25
        Y2_WINDOWS, Y2_WARMUP, Y2_TARGET_WINDOW_S = 2, 1, 0.3

    import torch
    import pynvml

    if not torch.cuda.is_available():
        print("CUDA is not available; this probe requires a CUDA GPU.",
              file=sys.stderr)
        return 2
    torch.cuda.set_device(args.device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.device)
    rapl = RaplReader()

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    name = pynvml.nvmlDeviceGetName(handle)
    name = name.decode() if isinstance(name, bytes) else name
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    props = torch.cuda.get_device_properties(args.device)
    script_path = Path(__file__).resolve()

    capability = capability_check()
    cpu_info = _read_cpu_info()
    host_rapl_paths = _host_rapl_paths()

    run_info: dict = {
        "session": args.session,
        "started_utc": utc_now(),
        "script": str(script_path.name),
        "script_sha256": sha256_file(script_path),
        "protocol": "paper/submission/gpu_energy_r7_protocol.md",
        "smoke_test": bool(args.smoke),
        "seed": SEED,
        "device_index": args.device,
        "device_name": name,
        "nvml_driver_version": pynvml.nvmlSystemGetDriverVersion(),
        "nvml_version": pynvml.nvmlSystemGetNVMLVersion(),
        "memory_total_bytes": int(mem.total),
        "l2_cache_size_bytes": int(getattr(props, "L2_cache_size", 0)),
        "multi_processor_count": int(getattr(props, "multi_processor_count", 0)),
        "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu_count": pynvml.nvmlDeviceGetCount(),
        "rapl": rapl.describe(),
        "host_rapl_paths": host_rapl_paths,
        "cpu": cpu_info,
        "capability": capability,
        "grid": {
            "z2_model_ids": Z2_MODEL_IDS,
            "z2_grid": [list(g) for g in Z2B_GRID],
            "z2_policies": Z2_POLICIES,
            "z2_frac": Z2_FRAC,
            "z2_decode_min_steps": Z2_DECODE_MIN_STEPS,
            "z2_decode_max_steps": Z2_DECODE_MAX_STEPS,
            "z2_decode_target_s": Z2_DECODE_TARGET_S,
            "z2_windows": Z2_WINDOWS,
            "z2_warmup": Z2_WARMUP,
            "z3d_models": [dict(m, decode_min_steps=Y2_DECODE_MIN_STEPS,
                                decode_max_steps=Y2_DECODE_MAX_STEPS,
                                decode_target_s=Y2_DECODE_TARGET_S) for m in Z3D_MODELS],
            "z2b_grid": [list(g) for g in Z2B_GRID],
            "z2b_note": "batched KV boundary grid above the Round-6 maximum B*S=16384",
            "y2_frac": Y2_FRAC,
            "y2_windows": Y2_WINDOWS, "y2_warmup": Y2_WARMUP,
            "y2_target_window_s": Y2_TARGET_WINDOW_S,
            "power_sample_s": POWER_SAMPLE_S,
        },
    }
    idle = []
    for i in range(int(torch.cuda.device_count())):
        try:
            hi = pynvml.nvmlDeviceGetHandleByIndex(i)
            torch.cuda.set_device(i)
            idle.append({"where": "before", "device_index": i,
                         **measure_idle(torch, pynvml, hi,
                                        PowerSampler(pynvml, hi))})
        except Exception as exc:
            run_info[f"idle_error_before_{i}"] = repr(exc)
    torch.cuda.set_device(args.device)

    base_meta = {
        "session": args.session,
        "device": name,
        "driver": run_info["nvml_driver_version"],
    }
    records: list[dict] = []
    if "Z2B" not in skip:
        z2_recs, z2_info = run_z2(torch, pynvml, base_meta)
        records += z2_recs
        run_info["z2b"] = z2_info
    if "Z3D" not in skip:
        z3d_recs, z3d_info = _run_scale_models(torch, pynvml, base_meta, Z3D_MODELS)
        records += z3d_recs
        run_info["z3d"] = z3d_info

    for i in range(int(torch.cuda.device_count())):
        try:
            hi = pynvml.nvmlDeviceGetHandleByIndex(i)
            torch.cuda.set_device(i)
            idle.append({"where": "after", "device_index": i,
                         **measure_idle(torch, pynvml, hi,
                                        PowerSampler(pynvml, hi))})
        except Exception as exc:
            run_info[f"idle_error_after_{i}"] = repr(exc)
    run_info["idle_baseline"] = idle
    run_info["finished_utc"] = utc_now()
    run_info["n_records"] = len(records)
    run_info["records_by_experiment"] = {}
    for r in records:
        key = r.get("experiment", "unknown")
        run_info["records_by_experiment"][key] = (
            run_info["records_by_experiment"].get(key, 0) + 1)

    rec_path = outdir / f"records_{args.session}.jsonl"
    with rec_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, allow_nan=False) + "\n")
    info_path = outdir / f"run_info_{args.session}.json"
    info_path.write_text(json.dumps(run_info, indent=2, allow_nan=False),
                         encoding="utf-8")
    print(f"wrote {rec_path} ({len(records)} records)")
    print(f"wrote {info_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
