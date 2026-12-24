#!/usr/bin/env python3
"""Round-3 GPU measurements probe (Orion, preregistered).

Protocol: ``paper/submission/gpu_energy_r3_protocol.md`` (committed before any
Round-3 measurement was taken).

Blocks (all values measured on the device, nothing modelled):

  C0  environment capability check (device, NVML support, RAPL, libraries, HF)
  P1  device-memory streaming across the cache boundary (Round-2 grid)
  P1b float16 vs float32 streaming sensitivity
  P2  host->device (PCIe) copies, with NVML PCIe throughput sampled per window
  P3  layered probe across (R_C, R_B) with the fixed policy set (Round-2 grid)
  G1  multi-GPU topology and concurrent two-board streaming (T4 x2 fallback)
  M1  real open-weight checkpoint (facebook/opt-350m) decoder forward with
      resident / sync_pageable / sync_pinned / overlap_pinned policies (and an
      optional accelerate device_map reference)

Energy is the NVML cumulative counter difference around every timed window;
power.draw is sampled at ~50 ms as a trapezoidal cross-check; host RAPL energy
is recorded beside it only if an intel-rapl energy_uj file is readable.

Usage (on the GPU runtime):
    python gpu_energy_r3_probe.py --session r3_t4 --outdir /kaggle/working/gpu_energy_r3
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

# Round-2 grid (unchanged; fixed by paper/submission/gpu_energy_protocol.md)
STREAM_SIZES_MIB = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
H2D_SIZES_MIB = [4, 16, 64, 256, 512]
LAYER_D = 2048
LAYER_N = 24
LAYER_BATCH = 8
RC_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]
RB_REPS = [1, 2, 4, 6, 8, 12, 16, 24]
RB_FIXED_FRAC = 0.6
POLICIES = ["sync_pageable", "sync_pinned", "overlap_pinned"]
WINDOWS = 10
WARMUP_STEPS = 3
TARGET_WINDOW_S = 1.0
POWER_SAMPLE_S = 0.05
IDLE_SAMPLE_S = 3.0

# Round-3 additions (fixed by paper/submission/gpu_energy_r3_protocol.md)
P1B_SIZE_MIB = 512
P1B_DTYPES = [("float32", "float32", 1.0), ("float16", "float16", 1e-4)]
MG_SIZES_MIB = [4, 512]
MODEL_ID = "facebook/opt-350m"
FALLBACK_MODEL_ID = "gpt2-medium"
M1_SEQ_RESIDENCY = 512
M1_FRACS = [0.0, 0.25, 0.5, 0.75]
M1_OFFLOAD_POLICIES = ["sync_pageable", "sync_pinned", "overlap_pinned"]
M1_RB_FRAC = 0.5
M1_RB_SEQLENS = [64, 128, 256, 512, 1024, 2048]
M1_RB_POLICIES = ["sync_pinned", "overlap_pinned"]
M1_WINDOWS = 10
M1_WARMUP = 3
M1_TARGET_WINDOW_S = 1.0
M1_MAX_STEPS = 200
M1_LOGIT_TOL = 1e-3
ACCELERATE_MAX_GPU = "300MiB"
ACCELERATE_MAX_CPU = "12GiB"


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
    """Background NVML power.draw + PCIe RX/TX throughput sampler."""

    def __init__(self, pynvml_mod, handle, interval_s: float = POWER_SAMPLE_S):
        self.nvml = pynvml_mod
        self.handle = handle
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._rx: list[tuple[float, float]] = []
        self._tx: list[tuple[float, float]] = []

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
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._samples = []
        self._rx = []
        self._tx = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return {"power": list(self._samples), "rx": list(self._rx),
                "tx": list(self._tx)}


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


def measure_idle(torch_mod, pynvml_mod, handle, sampler: PowerSampler,
                 rapl: RaplReader | None = None,
                 seconds: float = IDLE_SAMPLE_S) -> dict:
    torch_mod.cuda.synchronize()
    torch_mod.cuda._sleep(1)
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
    out = {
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
    return out


def timed_window(torch_mod, pynvml_mod, handle, sampler: PowerSampler,
                 op, steps: int, rapl: RaplReader | None = None) -> dict:
    """Run `steps` calls of `op` inside one timed, energy-metered window."""
    torch_mod.cuda.synchronize()
    if rapl is not None and rapl.available:
        try:
            h0 = rapl.read_j()
        except Exception:
            h0 = None
    else:
        h0 = None
    e0 = read_energy_mj(pynvml_mod, handle)
    t_wall0 = time.perf_counter()
    sampler.start()
    start = torch_mod.cuda.Event(enable_timing=True)
    end = torch_mod.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        op()
    end.record()
    torch_mod.cuda.synchronize()
    t_wall1 = time.perf_counter()
    e1 = read_energy_mj(pynvml_mod, handle)
    gathered = sampler.stop()
    if rapl is not None and rapl.available and h0 is not None:
        try:
            h1 = rapl.read_j()
            host_delta = {k: h1.get(k, 0.0) - h0.get(k, 0.0) for k in h0}
        except Exception:
            host_delta = None
    else:
        host_delta = None
    t_window_s = start.elapsed_time(end) / 1e3
    samples = gathered["power"]
    powers = [w for _, w in samples]
    out = {
        "t_window_s": t_window_s,
        "t_wall_s": t_wall1 - t_wall0,
        "energy_counter_j": (e1 - e0) / 1e3,
        "energy_trapz_j": trapz_window_energy(samples, t_wall0, t_wall1),
        "power_mean_w": statistics.mean(powers) if powers else None,
        "power_min_w": min(powers) if powers else None,
        "power_max_w": max(powers) if powers else None,
        "power_samples_n": len(powers),
        "power_samples_w": [round(p, 3) for p in powers],
        "pcie_rx_samples_kbs": [round(v, 1) for _, v in gathered["rx"]],
        "pcie_tx_samples_kbs": [round(v, 1) for _, v in gathered["tx"]],
        "pcie_rx_mean_kbs": (statistics.mean([v for _, v in gathered["rx"]])
                             if gathered["rx"] else None),
        "pcie_tx_mean_kbs": (statistics.mean([v for _, v in gathered["tx"]])
                             if gathered["tx"] else None),
    }
    if host_delta is not None:
        out["host_rapl_delta_j"] = host_delta
    out.update(read_state(pynvml_mod, handle))
    return out


def pilot_time(torch_mod, op, reps: int = 20) -> float:
    op()
    torch_mod.cuda.synchronize()
    start = torch_mod.cuda.Event(enable_timing=True)
    end = torch_mod.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        op()
    end.record()
    torch_mod.cuda.synchronize()
    return max(start.elapsed_time(end) / 1e3 / reps, 1e-6)


def isolated_time(torch_mod, op, reps: int = 3) -> float:
    times = []
    for _ in range(reps):
        torch_mod.cuda.synchronize()
        start = torch_mod.cuda.Event(enable_timing=True)
        end = torch_mod.cuda.Event(enable_timing=True)
        start.record()
        op()
        end.record()
        torch_mod.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return statistics.mean(times)


# ---------------------------------------------------------------------------
# C0: capability check
# ---------------------------------------------------------------------------
def capability_check() -> dict:
    out: dict = {"python": platform.python_version(),
                 "platform": platform.platform(),
                 "checked_utc": utc_now()}
    try:
        mi = Path("/proc/meminfo").read_text().splitlines()
        out["meminfo"] = [l for l in mi if l.startswith(("MemTotal", "MemAvailable"))]
    except Exception as exc:
        out["meminfo_error"] = repr(exc)
    try:
        out["cpu_model"] = [l.split(":", 1)[1].strip()
                            for l in Path("/proc/cpuinfo").read_text().splitlines()
                            if l.startswith("model name")][:1]
    except Exception as exc:
        out["cpu_model_error"] = repr(exc)
    out["libs"] = {}
    for mod in ("torch", "transformers", "accelerate", "huggingface_hub",
                "safetensors", "numpy", "pynvml"):
        try:
            m = __import__(mod)
            out["libs"][mod] = getattr(m, "__version__", "present")
        except Exception as exc:
            out["libs"][mod] = "MISSING: " + repr(exc)
    try:
        with urllib.request.urlopen(
                "https://huggingface.co/api/models/facebook/opt-350m",
                timeout=20) as r:
            data = json.loads(r.read().decode())
            out["hf_opt350m_sha"] = data.get("sha")
    except Exception as exc:
        out["hf_opt350m_error"] = repr(exc)
    try:
        import torch
        n = torch.cuda.device_count()
        devs = []
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            devs.append({"index": i, "name": p.name,
                         "total_memory": int(p.total_memory),
                         "l2_cache_size": int(getattr(p, "L2_cache_size", 0)),
                         "multi_processor_count": int(getattr(p, "multi_processor_count", 0)),
                         "major": int(p.major), "minor": int(p.minor)})
        out["torch"] = torch.__version__
        out["torch_cuda"] = torch.version.cuda
        out["cuda_device_count"] = n
        out["devices"] = devs
    except Exception as exc:
        out["torch_device_error"] = repr(exc)
    try:
        import pynvml as nvml
        nvml.nvmlInit()
        out["nvml_driver"] = nvml.nvmlSystemGetDriverVersion()
        out["nvml_count"] = nvml.nvmlDeviceGetCount()
        nds = []
        for i in range(nvml.nvmlDeviceGetCount()):
            h = nvml.nvmlDeviceGetHandleByIndex(i)
            name = nvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            d = {"index": i, "name": name}
            for key, fn in (
                ("memory_total", lambda: int(nvml.nvmlDeviceGetMemoryInfo(h).total)),
                ("power_limit_mw", lambda: int(nvml.nvmlDeviceGetPowerManagementLimit(h))),
                ("power_usage_mw", lambda: int(nvml.nvmlDeviceGetPowerUsage(h))),
                ("energy_mj_1", lambda: int(nvml.nvmlDeviceGetTotalEnergyConsumption(h))),
                ("energy_mj_2", lambda: int(nvml.nvmlDeviceGetTotalEnergyConsumption(h))),
                ("pcie_rx_kbs", lambda: int(nvml.nvmlDeviceGetPcieThroughput(
                    h, nvml.NVML_PCIE_UTIL_RX_BYTES))),
                ("pcie_tx_kbs", lambda: int(nvml.nvmlDeviceGetPcieThroughput(
                    h, nvml.NVML_PCIE_UTIL_TX_BYTES))),
                ("pcie_link_gen_current", lambda: int(nvml.nvmlDeviceGetCurrPcieLinkGeneration(h))),
                ("pcie_link_gen_max", lambda: int(nvml.nvmlDeviceGetMaxPcieLinkGeneration(h))),
                ("pcie_link_width_current", lambda: int(nvml.nvmlDeviceGetCurrPcieLinkWidth(h))),
                ("pcie_link_width_max", lambda: int(nvml.nvmlDeviceGetMaxPcieLinkWidth(h))),
                ("cuda_compute_capability", lambda: list(nvml.nvmlDeviceGetCudaComputeCapability(h))),
            ):
                try:
                    d[key] = fn()
                except Exception as exc:
                    d[key] = "ERROR: " + repr(exc)
            nds.append(d)
        out["nvml_devices"] = nds
    except Exception as exc:
        out["nvml_error"] = repr(exc)
    out["rapl"] = RaplReader().describe()
    try:
        root = Path("/sys/class/powercap")
        out["powercap_paths"] = ([str(p) for p in sorted(root.iterdir())]
                                 if root.exists() else [])
    except Exception as exc:
        out["powercap_paths_error"] = repr(exc)
    return out


# ---------------------------------------------------------------------------
# P1: streaming reads across the L2 boundary
# ---------------------------------------------------------------------------
def run_p1(torch_mod, pynvml_mod, handle, sampler, base_meta,
           rapl=None, log=print):
    records = []
    rng = random.Random(SEED + 1)
    sizes = list(STREAM_SIZES_MIB)
    rng.shuffle(sizes)
    for mib in sizes:
        n_elems = mib * 1024 * 1024 // 4
        buf = torch_mod.ones(n_elems, dtype=torch_mod.float32, device="cuda")
        out = torch_mod.empty((), dtype=torch_mod.float32, device="cuda")

        def op():
            torch_mod.sum(buf, dim=0, out=out)

        t_op = pilot_time(torch_mod, op, reps=20)
        repeats = choose_ops(t_op)
        for _ in range(WARMUP_STEPS):
            op()
        torch_mod.cuda.synchronize()
        log(f"[P1] size={mib} MiB pilot={t_op * 1e6:.2f} us repeats={repeats}")
        for w in range(WINDOWS):
            m = timed_window(torch_mod, pynvml_mod, handle, sampler, op,
                             repeats, rapl=rapl)
            rec = dict(base_meta)
            rec.update({
                "experiment": "stream", "sweep": "P1_stream",
                "policy": "stream_sum", "size_mib": mib,
                "size_bytes": n_elems * 4, "repeats": repeats,
                "bytes_moved": n_elems * 4 * repeats,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        del buf, out
        torch_mod.cuda.empty_cache()
    return records


def run_p1b(torch_mod, pynvml_mod, handle, sampler, base_meta,
            rapl=None, log=print):
    """float16 vs float32 streaming of the same 512 MiB buffer bytes."""
    records = []
    for dtype_name, dtype_attr, fill in P1B_DTYPES:
        dtype = getattr(torch_mod, dtype_attr)
        elem = torch_mod.empty((), dtype=dtype).element_size()
        mib = P1B_SIZE_MIB
        n_elems = mib * 1024 * 1024 // elem
        buf = torch_mod.full((n_elems,), fill, dtype=dtype, device="cuda")
        out = torch_mod.empty((), dtype=dtype, device="cuda")

        def op():
            torch_mod.sum(buf, dim=0, out=out)

        t_op = pilot_time(torch_mod, op, reps=20)
        repeats = choose_ops(t_op)
        for _ in range(WARMUP_STEPS):
            op()
        torch_mod.cuda.synchronize()
        log(f"[P1b] dtype={dtype_name} size={mib} MiB pilot={t_op * 1e6:.2f} us "
            f"repeats={repeats}")
        for w in range(WINDOWS):
            m = timed_window(torch_mod, pynvml_mod, handle, sampler, op,
                             repeats, rapl=rapl)
            rec = dict(base_meta)
            rec.update({
                "experiment": "stream_dtype", "sweep": "P1b_dtype",
                "policy": "stream_sum", "dtype": dtype_name,
                "size_mib": mib, "size_bytes": n_elems * elem,
                "repeats": repeats, "bytes_moved": n_elems * elem * repeats,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        del buf, out
        torch_mod.cuda.empty_cache()
    return records


# ---------------------------------------------------------------------------
# P2: host -> device (PCIe) transfers
# ---------------------------------------------------------------------------
def run_p2(torch_mod, pynvml_mod, handle, sampler, base_meta,
           rapl=None, log=print):
    records = []
    for pinned in (True, False):
        for mib in H2D_SIZES_MIB:
            n_elems = mib * 1024 * 1024 // 4
            if pinned:
                src = torch_mod.ones(n_elems, dtype=torch_mod.float32,
                                     pin_memory=True)
            else:
                src = torch_mod.ones(n_elems, dtype=torch_mod.float32)
            dst = torch_mod.empty(n_elems, dtype=torch_mod.float32,
                                  device="cuda")
            non_blocking = bool(pinned)

            def op():
                dst.copy_(src, non_blocking=non_blocking)

            t_op = pilot_time(torch_mod, op, reps=20)
            repeats = choose_ops(t_op)
            for _ in range(WARMUP_STEPS):
                op()
            torch_mod.cuda.synchronize()
            log(f"[P2] pinned={pinned} size={mib} MiB pilot={t_op * 1e6:.1f} us "
                f"repeats={repeats}")
            for w in range(WINDOWS):
                m = timed_window(torch_mod, pynvml_mod, handle, sampler, op,
                                 repeats, rapl=rapl)
                rec = dict(base_meta)
                rec.update({
                    "experiment": "h2d", "sweep": "P2_h2d",
                    "policy": "h2d_pinned" if pinned else "h2d_pageable",
                    "size_mib": mib, "size_bytes": n_elems * 4,
                    "host_pinned": pinned, "repeats": repeats,
                    "bytes_moved": n_elems * 4 * repeats,
                    "window": w, "timestamp_utc": utc_now(),
                })
                rec.update(m)
                records.append(rec)
            del src, dst
            torch_mod.cuda.empty_cache()
    return records


# ---------------------------------------------------------------------------
# P3: layered probe across (R_C, R_B) with the fixed policy set
# ---------------------------------------------------------------------------
def _make_host_layers(torch_mod, d: int, n: int, pinned: bool,
                      seed: int = SEED):
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(seed)
    scale = d ** 0.5
    layers = []
    for _ in range(n):
        w = torch_mod.randn(d, d, generator=gen, dtype=torch_mod.float32)
        w = w / scale
        if pinned:
            w = w.pin_memory()
        layers.append(w)
    return layers


def _layered_points():
    points = []
    for frac in RC_FRACS:
        n_res = int(round(frac * LAYER_N))
        n_off = LAYER_N - n_res
        if n_off == 0:
            points.append({"sweep": "R_C", "planned_r_c": frac,
                           "n_res": n_res, "n_off": n_off,
                           "comp_repeats": 1, "policy": "resident"})
        else:
            for policy in POLICIES:
                points.append({"sweep": "R_C", "planned_r_c": frac,
                               "n_res": n_res, "n_off": n_off,
                               "comp_repeats": 1, "policy": policy})
    frac = RB_FIXED_FRAC
    n_res = int(round(frac * LAYER_N))
    n_off = LAYER_N - n_res
    for rep in RB_REPS:
        for policy in ("sync_pinned", "overlap_pinned"):
            points.append({"sweep": "R_B", "planned_r_c": frac,
                           "n_res": n_res, "n_off": n_off,
                           "comp_repeats": rep, "policy": policy})
    rng = random.Random(SEED + 3)
    rng.shuffle(points)
    return points


def _build_step(torch_mod, policy: str, layers_host, device_all, d: int,
                n_layers: int, n_off: int, comp_repeats: int,
                bufs, x0, buf_free, ready):
    def compute_layers(x):
        for i in range(n_off, n_layers):
            for _ in range(comp_repeats if i == n_off else 1):
                x = x @ device_all[i]
        return x

    if policy in ("sync_pageable", "sync_pinned"):
        use_nb = policy == "sync_pinned"
        buf = bufs[0]

        def step():
            x = x0
            for i in range(n_off):
                buf.copy_(layers_host[i], non_blocking=use_nb)
                for _ in range(comp_repeats):
                    x = x @ buf
            for i in range(n_off, n_layers):
                for _ in range(comp_repeats):
                    x = x @ device_all[i]
            return x

        def xfer():
            for i in range(n_off):
                buf.copy_(layers_host[i], non_blocking=use_nb)

        def comp():
            x = x0
            for i in range(n_layers):
                for _ in range(comp_repeats):
                    x = x @ device_all[i]
            return x

        return step, comp, xfer

    if policy == "overlap_pinned":
        copy_stream = torch_mod.cuda.Stream()
        nbuf = 2

        def step():
            x = x0
            cur = torch_mod.cuda.current_stream()
            if buf_free[0] is not None:
                copy_stream.wait_event(buf_free[0])
            with torch_mod.cuda.stream(copy_stream):
                bufs[0].copy_(layers_host[0], non_blocking=True)
                ready[0].record(copy_stream)
            for i in range(n_off):
                cur.wait_event(ready[i])
                b = bufs[i % nbuf]
                for _ in range(comp_repeats):
                    x = x @ b
                ev = torch_mod.cuda.Event()
                ev.record(cur)
                buf_free[i % nbuf] = ev
                if i + 1 < n_off:
                    nxt = (i + 1) % nbuf
                    if buf_free[nxt] is not None:
                        copy_stream.wait_event(buf_free[nxt])
                    with torch_mod.cuda.stream(copy_stream):
                        bufs[nxt].copy_(layers_host[i + 1], non_blocking=True)
                        ready[i + 1].record(copy_stream)
            for i in range(n_off, n_layers):
                for _ in range(comp_repeats):
                    x = x @ device_all[i]
            return x

        buf = bufs[0]

        def xfer():
            for i in range(n_off):
                buf.copy_(layers_host[i], non_blocking=True)

        def comp():
            x = x0
            for i in range(n_layers):
                for _ in range(comp_repeats):
                    x = x @ device_all[i]
            return x

        return step, comp, xfer

    if policy == "resident":
        def step():
            x = x0
            for i in range(n_layers):
                x = x @ device_all[i]
            return x

        return step, step, None

    raise ValueError(policy)


def run_p3(torch_mod, pynvml_mod, handle, sampler, base_meta,
           rapl=None, log=print):
    records = []
    d, n_layers, batch = LAYER_D, LAYER_N, LAYER_BATCH
    bytes_per_layer = d * d * 4
    host_pageable = _make_host_layers(torch_mod, d, n_layers, pinned=False)
    host_pinned = [w.pin_memory() for w in host_pageable]
    device_all = [w.to("cuda") for w in host_pageable]
    x0 = torch_mod.ones(batch, d, dtype=torch_mod.float32, device="cuda") \
        / math.sqrt(d)

    points = _layered_points()
    for p in points:
        policy = p["policy"]
        n_res, n_off = p["n_res"], p["n_off"]
        r_c = n_res / n_layers
        comp_repeats = p["comp_repeats"]
        layers_host = host_pinned if policy != "sync_pageable" else host_pageable
        layers_host = layers_host[:n_off] if n_off > 0 else []
        bufs = [torch_mod.empty(d, d, dtype=torch_mod.float32, device="cuda")]
        if policy == "overlap_pinned":
            bufs.append(torch_mod.empty(d, d, dtype=torch_mod.float32,
                                        device="cuda"))
        buf_free = [None, None]
        ready = [torch_mod.cuda.Event(enable_timing=False)
                 for _ in range(max(n_off, 1))]
        step, comp_fn, xfer_fn = _build_step(
            torch_mod, policy, layers_host, device_all, d, n_layers, n_off,
            comp_repeats, bufs, x0, buf_free, ready)

        pilot = pilot_time(torch_mod, step, reps=3)
        steps_per_window = choose_ops(pilot, max_ops=500)
        for _ in range(WARMUP_STEPS):
            step()
        torch_mod.cuda.synchronize()

        log(f"[P3] sweep={p['sweep']} policy={policy} r_c={r_c:.3f} "
            f"n_off={n_off} comp_rep={comp_repeats} pilot={pilot * 1e3:.2f} ms "
            f"steps={steps_per_window}")

        for w in range(WINDOWS):
            t_comp_iso = isolated_time(torch_mod, comp_fn)
            t_xfer_iso = (isolated_time(torch_mod, xfer_fn)
                          if xfer_fn is not None else None)
            m = timed_window(torch_mod, pynvml_mod, handle, sampler, step,
                             steps_per_window, rapl=rapl)
            r_b = (t_comp_iso / t_xfer_iso
                   if t_xfer_iso is not None and t_xfer_iso > 0 else None)
            t_step = m["t_window_s"] / steps_per_window
            energy_step = m["energy_counter_j"] / steps_per_window
            rec = dict(base_meta)
            rec.update({
                "experiment": "layered", "sweep": p["sweep"],
                "policy": policy, "planned_r_c": p["planned_r_c"],
                "r_c": r_c, "r_b": r_b,
                "label": classify(r_c, r_b),
                "d": d, "n_layers": n_layers, "batch": batch,
                "comp_repeats": comp_repeats,
                "n_resident_layers": n_res, "n_offloaded_layers": n_off,
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": n_off * bytes_per_layer,
                "steps_per_window": steps_per_window,
                "t_comp_iso_s": t_comp_iso,
                "t_transfer_iso_s": t_xfer_iso,
                "t_step_s": t_step,
                "energy_per_step_j": energy_step,
                "energy_per_transferred_byte_pj": (
                    energy_step / (n_off * bytes_per_layer) * 1e12
                    if n_off > 0 else None),
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)

        del bufs, buf_free, ready, step, comp_fn, xfer_fn
        torch_mod.cuda.empty_cache()

    del device_all, host_pageable, host_pinned
    torch_mod.cuda.empty_cache()
    return records


# ---------------------------------------------------------------------------
# G1: multi-GPU topology and concurrent two-board streaming
# ---------------------------------------------------------------------------
def run_g1(torch_mod, pynvml_mod, handle, sampler0, base_meta, rapl=None, log=print):
    """Returns (records, topology)."""
    records: list[dict] = []
    n = int(pynvml_mod.nvmlDeviceGetCount())
    ids: list[int] = []
    for i in range(n):
        h = pynvml_mod.nvmlDeviceGetHandleByIndex(i)
        name = pynvml_mod.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        d = {"index": i, "name": name}
        for key, fn in (
            ("pcie_link_gen_current", lambda h=h: int(pynvml_mod.nvmlDeviceGetCurrPcieLinkGeneration(h))),
            ("pcie_link_gen_max", lambda h=h: int(pynvml_mod.nvmlDeviceGetMaxPcieLinkGeneration(h))),
            ("pcie_link_width_current", lambda h=h: int(pynvml_mod.nvmlDeviceGetCurrPcieLinkWidth(h))),
            ("pcie_link_width_max", lambda h=h: int(pynvml_mod.nvmlDeviceGetMaxPcieLinkWidth(h))),
            ("power_limit_mw", lambda h=h: int(pynvml_mod.nvmlDeviceGetPowerManagementLimit(h))),
            ("memory_total", lambda h=h: int(pynvml_mod.nvmlDeviceGetMemoryInfo(h).total)),
        ):
            try:
                d[key] = fn()
            except Exception as exc:
                d[key] = "ERROR: " + repr(exc)
        try:
            torch_mod.cuda.set_device(i)
            idle = measure_idle(torch_mod, pynvml_mod, h,
                                PowerSampler(pynvml_mod, h), rapl=rapl)
            d["idle"] = idle
        except Exception as exc:
            d["idle_error"] = repr(exc)
        ids.append(d)
    topology = {"device_count": n, "devices": ids,
                "concurrent_streaming": None}
    log(f"[G1] devices={n}")

    if n >= 2:
        handles = [pynvml_mod.nvmlDeviceGetHandleByIndex(i) for i in (0, 1)]
        for mib in MG_SIZES_MIB:
            n_elems = mib * 1024 * 1024 // 4
            bufs = {}
            for dev in (0, 1):
                torch_mod.cuda.set_device(dev)
                bufs[dev] = (
                    torch_mod.ones(n_elems, dtype=torch_mod.float32,
                                   device=f"cuda:{dev}"),
                    torch_mod.empty((), dtype=torch_mod.float32,
                                    device=f"cuda:{dev}"),
                )

            def make_op(dev):
                buf, out = bufs[dev]

                def op():
                    torch_mod.sum(buf, dim=0, out=out)
                return op

            pilots = []
            for dev in (0, 1):
                torch_mod.cuda.set_device(dev)
                pilots.append(pilot_time(torch_mod, make_op(dev), reps=20))
            repeats = choose_ops(max(pilots))
            for dev in (0, 1):
                torch_mod.cuda.set_device(dev)
                for _ in range(WARMUP_STEPS):
                    make_op(dev)()
            torch_mod.cuda.synchronize()
            log(f"[G1] concurrent mib={mib} pilots={pilots} repeats={repeats}")
            n_windows = WINDOWS
            for w in range(n_windows):
                barrier = threading.Barrier(2)
                results: dict[int, dict] = {}

                def worker(dev):
                    try:
                        torch_mod.cuda.set_device(dev)
                        h = handles[dev]
                        op = make_op(dev)
                        ps = PowerSampler(pynvml_mod, h)
                        torch_mod.cuda.synchronize(dev)
                        barrier.wait(timeout=30)
                        e0 = read_energy_mj(pynvml_mod, h)
                        t0 = time.perf_counter()
                        ps.start()
                        st = torch_mod.cuda.Event(enable_timing=True)
                        en = torch_mod.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(repeats):
                            op()
                        en.record()
                        torch_mod.cuda.synchronize(dev)
                        t1 = time.perf_counter()
                        e1 = read_energy_mj(pynvml_mod, h)
                        gathered = ps.stop()
                        samples = gathered["power"]
                        powers = [p for _, p in samples]
                        results[dev] = {
                            "t_window_s": st.elapsed_time(en) / 1e3,
                            "t_wall_s": t1 - t0,
                            "energy_counter_j": (e1 - e0) / 1e3,
                            "energy_trapz_j": trapz_window_energy(samples, t0, t1),
                            "power_mean_w": statistics.mean(powers) if powers else None,
                            "power_min_w": min(powers) if powers else None,
                            "power_max_w": max(powers) if powers else None,
                            "power_samples_n": len(powers),
                            "power_samples_w": [round(p, 3) for p in powers],
                            "pcie_rx_mean_kbs": (statistics.mean([v for _, v in gathered["rx"]])
                                                 if gathered["rx"] else None),
                            "pcie_tx_mean_kbs": (statistics.mean([v for _, v in gathered["tx"]])
                                                 if gathered["tx"] else None),
                            **read_state(pynvml_mod, h),
                        }
                    except Exception as exc:
                        results[dev] = {"error": repr(exc)}

                threads = [threading.Thread(target=worker, args=(d,)) for d in (0, 1)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                for dev in (0, 1):
                    m = results.get(dev, {})
                    rec = dict(base_meta)
                    rec.update({
                        "experiment": "stream_mgpu", "sweep": "G1_concurrent",
                        "policy": "stream_sum_concurrent", "size_mib": mib,
                        "size_bytes": n_elems * 4, "device_index": dev,
                        "repeats": repeats, "bytes_moved": n_elems * 4 * repeats,
                        "window": w, "timestamp_utc": utc_now(),
                    })
                    rec.update(m)
                    records.append(rec)
            for dev in (0, 1):
                del bufs[dev]
            torch_mod.cuda.empty_cache()
            topology["concurrent_streaming"] = {
                "sizes_mib": MG_SIZES_MIB, "windows": n_windows,
                "devices": [0, 1]}
    torch_mod.cuda.set_device(0)
    return records, topology


# ---------------------------------------------------------------------------
# M1: real open-weight checkpoint offloading
# ---------------------------------------------------------------------------
def _get_layer_module(model):
    if hasattr(model, "model") and hasattr(model.model, "decoder") and \
            hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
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


class OffloadCtx:
    def __init__(self, policy: str, host_states: list[dict], shells: list,
                 shells_sd: list[dict], copy_stream, nb_shells: int):
        self.policy = policy
        self.host_states = host_states
        self.shells = shells
        self.shells_sd = shells_sd
        self.copy_stream = copy_stream
        self.nb_shells = nb_shells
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
        out = ctx.shells[b](hidden_states, *args, **kwargs)
        ev = torch.cuda.Event(enable_timing=False)
        ev.record(cur)
        ctx.free[b] = ev
        return out


def _m1_points():
    points = []
    for f in M1_FRACS:
        for pol in M1_OFFLOAD_POLICIES:
            points.append({"sweep": "M1_A", "planned_f": f,
                           "seq_len": M1_SEQ_RESIDENCY, "policy": pol})
    points.append({"sweep": "M1_A", "planned_f": 1.0,
                   "seq_len": M1_SEQ_RESIDENCY, "policy": "resident"})
    for T in M1_RB_SEQLENS:
        points.append({"sweep": "M1_B", "planned_f": M1_RB_FRAC,
                       "seq_len": T, "policy": "resident"})
        for pol in M1_RB_POLICIES:
            points.append({"sweep": "M1_B", "planned_f": M1_RB_FRAC,
                           "seq_len": T, "policy": pol})
    rng = random.Random(SEED + 5)
    rng.shuffle(points)
    return points


def load_real_model(log=print):
    info: dict = {"requested": MODEL_ID}
    try:
        from huggingface_hub import model_info
        mi = model_info(MODEL_ID)
        info["revision_sha"] = mi.sha
    except Exception as exc:
        info["revision_sha_error"] = repr(exc)
    model = None
    used = None
    errors = {}
    for mid in (MODEL_ID, FALLBACK_MODEL_ID):
        try:
            from transformers import AutoModelForCausalLM
            log(f"[M1] loading {mid} ...")
            model = AutoModelForCausalLM.from_pretrained(mid)
            used = mid
            break
        except Exception as exc:
            errors[mid] = repr(exc)
            log(f"[M1] load failed for {mid}: {exc!r}")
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
    info["torch_dtype"] = "float32"
    model.eval()
    return model, info


def run_m1(torch_mod, pynvml_mod, handle, sampler, base_meta, log=print):
    """Returns (records, model_info, accelerate_info)."""
    records: list[dict] = []
    model, model_info = load_real_model(log=log)
    accel_info: dict = {"attempted": False}
    if model is None:
        return records, model_info, accel_info

    n_layers = model_info["n_layers"]
    layers_module = _get_layer_module(model)
    orig_layers = list(layers_module)

    # Host copies from the CPU-loaded model, then move the model to the GPU.
    host_pageable = [_snapshot_layer_state(l, torch_mod) for l in orig_layers]
    host_pinned = [_pin_state(st) for st in host_pageable]
    bytes_per_layer = sum(int(v.numel() * v.element_size())
                          for v in host_pageable[0].values())
    model_info["bytes_per_layer"] = bytes_per_layer
    model_info["decoder_param_bytes"] = bytes_per_layer * n_layers
    model_info["param_keys_per_layer"] = list(host_pageable[0].keys())

    model.to("cuda:0")
    torch_mod.cuda.synchronize()
    log(f"[M1] model {model_info['model_id']} layers={n_layers} "
        f"bytes/layer={bytes_per_layer / 1e6:.2f} MB "
        f"total={bytes_per_layer * n_layers / 1e6:.1f} MB")

    vocab = model_info["vocab_size"]
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(SEED)
    max_T = max(M1_RB_SEQLENS + [M1_SEQ_RESIDENCY])
    full_ids = torch_mod.randint(0, vocab, (1, max_T), generator=gen)
    ids_cache = {T: full_ids[:, :T].contiguous().to("cuda:0")
                 for T in sorted(set(M1_RB_SEQLENS + [M1_SEQ_RESIDENCY]))}

    def set_all_resident():
        for i in range(n_layers):
            layers_module[i] = orig_layers[i]

    def resident_logits(input_ids):
        with torch_mod.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits

    # Reference last-position logits for each sequence length (all resident).
    set_all_resident()
    ref_last = {}
    with torch_mod.no_grad():
        for T, ids in ids_cache.items():
            out = resident_logits(ids)
            ref_last[T] = out[:, -1, :].detach().clone()
            del out
    torch_mod.cuda.synchronize()
    log("[M1] reference logits ready")

    # Working shells (two tiny GPU modules whose weights are overwritten).
    def make_shell():
        try:
            sh = type(orig_layers[0])(model.config)
        except TypeError:
            sh = type(orig_layers[0])(model.config, layer_idx=0)
        sh = sh.float()
        sh.eval()
        sh.to("cuda:0")
        return sh

    shell0 = make_shell()
    shell1 = make_shell()
    copy_stream = torch_mod.cuda.Stream()
    shell_sd0 = {k: v for k, v in shell0.state_dict().items()
                 if torch_mod.is_tensor(v)}
    shell_sd1 = {k: v for k, v in shell1.state_dict().items()
                 if torch_mod.is_tensor(v)}

    def build_policy_point(p):
        policy = p["policy"]
        f = p["planned_f"]
        T = p["seq_len"]
        ids = ids_cache[T]
        n_res = int(round(f * n_layers))
        n_off = n_layers - n_res
        r_c = n_res / n_layers
        if policy == "resident":
            set_all_resident()

            def step():
                with torch_mod.no_grad():
                    return resident_logits(ids)

            def comp_fn():
                with torch_mod.no_grad():
                    return resident_logits(ids)

            xfer_fn = None
            ctx = None
            return {"ctx": ctx, "step": step, "comp": comp_fn, "xfer": xfer_fn,
                    "n_res": n_layers, "n_off": 0, "r_c": 1.0,
                    "bytes_transferred": 0}

        # install proxies for the first n_off layers
        host_states = host_pinned if policy != "sync_pageable" else host_pageable
        host_subset = host_states[:n_off]
        nb_shells = 2 if policy == "overlap_pinned" else 1
        ctx = OffloadCtx(policy, host_subset, [shell0, shell1],
                         [shell_sd0, shell_sd1], copy_stream, nb_shells)
        proxies = [OffloadProxy(k, ctx) for k in range(n_off)]
        for k in range(n_off):
            layers_module[k] = proxies[k]
        for i in range(n_off, n_layers):
            layers_module[i] = orig_layers[i]

        def step():
            with torch_mod.no_grad():
                return resident_logits(ids)

        def install_resident():
            for i in range(n_layers):
                layers_module[i] = orig_layers[i]

        def comp_fn():
            saved = list(layers_module)
            install_resident()
            with torch_mod.no_grad():
                out = resident_logits(ids)
            for k in range(n_off):
                layers_module[k] = saved[k]
            return out

        use_nb = policy == "sync_pinned" or policy == "overlap_pinned"

        def xfer_fn():
            for k in range(n_off):
                for key, ht in host_subset[k].items():
                    shell_sd0[key].copy_(ht, non_blocking=use_nb)

        return {"ctx": ctx, "step": step, "comp": comp_fn, "xfer": xfer_fn,
                "n_res": n_res, "n_off": n_off, "r_c": r_c,
                "bytes_transferred": n_off * bytes_per_layer}

    # ---- accelerate device_map reference (optional) ----
    try:
        accel_info = run_m1_accelerate(
            torch_mod, pynvml_mod, handle, sampler, base_meta,
            ids_cache[M1_SEQ_RESIDENCY], ref_last, model_info, log=log)
    except Exception as exc:
        accel_info = {"attempted": True, "error": repr(exc)}
        log(f"[M1] accelerate reference failed: {exc!r}")
    torch_mod.cuda.empty_cache()

    # ---- main M1 grid ----
    for p in _m1_points():
        policy = p["policy"]
        T = p["seq_len"]
        build = build_policy_point(p)
        step = build["step"]
        comp_fn = build["comp"]
        xfer_fn = build["xfer"]
        n_res, n_off = build["n_res"], build["n_off"]
        r_c = build["r_c"]
        bytes_transferred = build["bytes_transferred"]

        pilot = pilot_time(torch_mod, step, reps=3)
        steps_per_window = choose_ops(pilot, target_s=M1_TARGET_WINDOW_S,
                                      max_ops=M1_MAX_STEPS)
        for _ in range(M1_WARMUP):
            step()
        torch_mod.cuda.synchronize()
        log(f"[M1] sweep={p['sweep']} policy={policy} f={p['planned_f']} "
            f"T={T} n_off={n_off} pilot={pilot * 1e3:.2f} ms "
            f"steps={steps_per_window}")

        state = {"out": None}

        def step_capture():
            out = step()
            state["out"] = out
            return out

        for w in range(M1_WINDOWS):
            t_comp = isolated_time(torch_mod, comp_fn, reps=3)
            t_xfer = isolated_time(torch_mod, xfer_fn, reps=3) if xfer_fn else None
            m = timed_window(torch_mod, pynvml_mod, handle, sampler,
                             step_capture, steps_per_window)
            r_b = (t_comp / t_xfer) if (t_xfer is not None and t_xfer > 0) else None
            t_step = m["t_window_s"] / steps_per_window
            e_step = m["energy_counter_j"] / steps_per_window
            out = state["out"]
            max_diff = None
            valid = None
            if out is not None:
                with torch_mod.no_grad():
                    max_diff = float((out[:, -1, :] - ref_last[T]).abs().max().item())
                valid = bool(max_diff <= M1_LOGIT_TOL)
                del out
                state["out"] = None
            rec = dict(base_meta)
            rec.update({
                "experiment": "realmodel", "sweep": p["sweep"],
                "policy": policy, "planned_f": p["planned_f"],
                "model_id": model_info["model_id"],
                "model_revision_sha": model_info.get("revision_sha"),
                "seq_len": T, "batch": 1,
                "n_layers": n_layers, "n_resident_layers": n_res,
                "n_offloaded_layers": n_off, "r_c": r_c, "r_b": r_b,
                "label": classify(r_c, r_b),
                "comp_repeats": None,
                "bytes_per_layer": bytes_per_layer,
                "bytes_transferred": bytes_transferred,
                "steps_per_window": steps_per_window,
                "t_comp_iso_s": t_comp,
                "t_transfer_iso_s": t_xfer,
                "t_step_s": t_step,
                "energy_per_step_j": e_step,
                "energy_per_transferred_byte_pj": (
                    e_step / bytes_transferred * 1e12
                    if bytes_transferred > 0 else None),
                "logit_check": "last_position",
                "logit_max_abs_diff": max_diff,
                "logit_valid": valid,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)

        set_all_resident()
        del build, step, comp_fn, xfer_fn
        torch_mod.cuda.empty_cache()

    del model, orig_layers, host_pageable, host_pinned, shell0, shell1
    gc.collect()
    torch_mod.cuda.empty_cache()
    return records, model_info, accel_info


def run_m1_accelerate(torch_mod, pynvml_mod, handle, sampler, base_meta,
                      input_ids, ref_last, model_info, log=print):
    """Existing-stack reference: accelerate device_map='auto', 300MiB GPU."""
    info: dict = {"attempted": True, "max_memory_gpu": ACCELERATE_MAX_GPU,
                  "max_memory_cpu": ACCELERATE_MAX_CPU}
    try:
        from transformers import AutoModelForCausalLM
        load_kw = {"device_map": "auto",
                   "max_memory": {0: ACCELERATE_MAX_GPU,
                                  "cpu": ACCELERATE_MAX_CPU}}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_info["model_id"], torch_dtype=torch_mod.float32, **load_kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_info["model_id"], dtype=torch_mod.float32, **load_kw)
        model.eval()
        dmap = dict(getattr(model, "hf_device_map", {}) or {})
        info["hf_device_map_keys"] = len(dmap)
        layer_dev: dict[int, str] = {}
        for k, v in dmap.items():
            mm = re.search(r"(?:layers|h)\.(\d+)$", k)
            if mm:
                layer_dev[int(mm.group(1))] = str(v)
        n_layers = model_info["n_layers"]
        on_gpu = sum(1 for i in range(n_layers)
                     if str(layer_dev.get(i, "")) in ("0", "cuda:0"))
        info["layers_on_gpu0"] = on_gpu
        info["layers_total"] = n_layers
        info["realized_r_c"] = on_gpu / n_layers if n_layers else None
        info["layer_devices"] = {str(k): v for k, v in sorted(layer_dev.items())}
        T = int(input_ids.shape[1])
        ids = input_ids.to("cuda:0")

        def step():
            with torch_mod.no_grad():
                return model(input_ids=ids, use_cache=False).logits

        pilot = pilot_time(torch_mod, step, reps=2)
        steps_per_window = choose_ops(pilot, target_s=M1_TARGET_WINDOW_S,
                                      max_ops=M1_MAX_STEPS)
        for _ in range(M1_WARMUP):
            step()
        torch_mod.cuda.synchronize()
        log(f"[M1-accel] layers_on_gpu0={on_gpu}/{n_layers} "
            f"pilot={pilot * 1e3:.2f} ms steps={steps_per_window}")
        records = []
        state = {"out": None}

        def step_capture():
            out = step()
            state["out"] = out
            return out

        for w in range(M1_WINDOWS):
            m = timed_window(torch_mod, pynvml_mod, handle, sampler,
                             step_capture, steps_per_window)
            t_step = m["t_window_s"] / steps_per_window
            e_step = m["energy_counter_j"] / steps_per_window
            out = state["out"]
            max_diff = None
            valid = None
            if out is not None:
                with torch_mod.no_grad():
                    max_diff = float((out[:, -1, :] - ref_last[T]).abs().max().item())
                valid = bool(max_diff <= M1_LOGIT_TOL)
                del out
                state["out"] = None
            rec = dict(base_meta)
            rec.update({
                "experiment": "realmodel", "sweep": "M1_A",
                "policy": "accelerate_auto", "planned_f": None,
                "model_id": model_info["model_id"],
                "model_revision_sha": model_info.get("revision_sha"),
                "seq_len": T, "batch": 1,
                "n_layers": n_layers, "n_resident_layers": on_gpu,
                "n_offloaded_layers": n_layers - on_gpu,
                "r_c": on_gpu / n_layers if n_layers else None,
                "r_b": None, "label": classify(on_gpu / n_layers, None),
                "comp_repeats": None,
                "bytes_per_layer": model_info.get("bytes_per_layer"),
                "bytes_transferred": None, "steps_per_window": steps_per_window,
                "t_comp_iso_s": None, "t_transfer_iso_s": None,
                "t_step_s": t_step, "energy_per_step_j": e_step,
                "energy_per_transferred_byte_pj": None,
                "logit_check": "last_position",
                "logit_max_abs_diff": max_diff, "logit_valid": valid,
                "window": w, "timestamp_utc": utc_now(),
            })
            rec.update(m)
            records.append(rec)
        info["records"] = len(records)
        del model
        gc.collect()
        torch_mod.cuda.empty_cache()
        info["ok"] = True
        return {"info": info, "records": records}
    except Exception as exc:
        info["error"] = repr(exc)
        info["ok"] = False
        try:
            import traceback
            info["traceback"] = traceback.format_exc()[-2000:]
        except Exception:
            pass
        return {"info": info, "records": []}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="r3_t4")
    ap.add_argument("--outdir", type=Path,
                    default=Path("/kaggle/working/gpu_energy_r3"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip", default="",
                    help="comma list of blocks to skip: P1,P1b,P2,P3,G1,M1")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny grid for a code-path smoke test; never used as data")
    args = ap.parse_args()
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}
    if args.smoke:
        global WINDOWS, WARMUP_STEPS, STREAM_SIZES_MIB, H2D_SIZES_MIB
        global RC_FRACS, RB_REPS, M1_FRACS, M1_RB_SEQLENS, M1_RB_POLICIES
        global M1_WINDOWS, M1_WARMUP, MG_SIZES_MIB
        WINDOWS, WARMUP_STEPS = 2, 1
        STREAM_SIZES_MIB = [4, 64]
        H2D_SIZES_MIB = [64]
        RC_FRACS = [0.0, 0.5, 1.0]
        RB_REPS = [1, 4]
        M1_FRACS = [0.0, 0.5]
        M1_RB_SEQLENS = [64, 256]
        M1_RB_POLICIES = ["sync_pinned", "overlap_pinned"]
        M1_WINDOWS, M1_WARMUP = 2, 1
        MG_SIZES_MIB = [4]

    import torch
    import pynvml

    if not torch.cuda.is_available():
        print("CUDA is not available; this probe requires a CUDA GPU.",
              file=sys.stderr)
        return 2
    torch.cuda.set_device(args.device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.device)
    sampler = PowerSampler(pynvml, handle)
    rapl = RaplReader()

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    name = pynvml.nvmlDeviceGetName(handle)
    name = name.decode() if isinstance(name, bytes) else name
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    props = torch.cuda.get_device_properties(args.device)
    script_path = Path(__file__).resolve()

    capability = capability_check()

    run_info: dict = {
        "session": args.session,
        "started_utc": utc_now(),
        "script": str(script_path.name),
        "script_sha256": sha256_file(script_path),
        "protocol": "paper/submission/gpu_energy_r3_protocol.md",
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
        "capability": capability,
        "grid": {
            "stream_sizes_mib": STREAM_SIZES_MIB,
            "p1b_size_mib": P1B_SIZE_MIB, "p1b_dtypes": [d[0] for d in P1B_DTYPES],
            "h2d_sizes_mib": H2D_SIZES_MIB,
            "layer_d": LAYER_D, "layer_n": LAYER_N, "layer_batch": LAYER_BATCH,
            "rc_fracs": RC_FRACS, "rb_reps": RB_REPS,
            "rb_fixed_frac": RB_FIXED_FRAC, "policies": POLICIES,
            "mg_sizes_mib": MG_SIZES_MIB,
            "model_id": MODEL_ID, "fallback_model_id": FALLBACK_MODEL_ID,
            "m1_seq_residency": M1_SEQ_RESIDENCY,
            "m1_fracs": M1_FRACS, "m1_offload_policies": M1_OFFLOAD_POLICIES,
            "m1_rb_frac": M1_RB_FRAC, "m1_rb_seqlens": M1_RB_SEQLENS,
            "m1_rb_policies": M1_RB_POLICIES,
            "m1_windows": M1_WINDOWS, "m1_warmup": M1_WARMUP,
            "m1_target_window_s": M1_TARGET_WINDOW_S,
            "m1_max_steps": M1_MAX_STEPS,
            "accelerate_max_gpu": ACCELERATE_MAX_GPU,
            "windows": WINDOWS, "warmup_steps": WARMUP_STEPS,
            "target_window_s": TARGET_WINDOW_S,
            "power_sample_s": POWER_SAMPLE_S,
        },
    }
    idle = []
    try:
        idle.append({"where": "before",
                     **measure_idle(torch, pynvml, handle, sampler, rapl=rapl)})
    except Exception as exc:
        run_info["idle_error_before"] = repr(exc)

    base_meta = {
        "session": args.session,
        "device": name,
        "driver": run_info["nvml_driver_version"],
    }
    records: list[dict] = []
    if "P1" not in skip:
        records += run_p1(torch, pynvml, handle, sampler, base_meta, rapl=rapl)
    if "P1B" not in skip:
        records += run_p1b(torch, pynvml, handle, sampler, base_meta, rapl=rapl)
    if "P2" not in skip:
        records += run_p2(torch, pynvml, handle, sampler, base_meta, rapl=rapl)
    try:
        idle.append({"where": "mid",
                     **measure_idle(torch, pynvml, handle, sampler, rapl=rapl)})
    except Exception as exc:
        run_info["idle_error_mid"] = repr(exc)
    if "P3" not in skip:
        records += run_p3(torch, pynvml, handle, sampler, base_meta, rapl=rapl)
    topology = None
    if "G1" not in skip:
        g1_records, topology = run_g1(torch, pynvml, handle, sampler,
                                      base_meta, rapl=rapl)
        records += g1_records
        torch.cuda.set_device(args.device)
    run_info["topology"] = topology
    model_info = None
    accel = None
    if "M1" not in skip:
        m1_records, model_info, accel_wrap = run_m1(
            torch, pynvml, handle, sampler, base_meta)
        records += m1_records
        if isinstance(accel_wrap, dict) and "info" in accel_wrap:
            accel = accel_wrap["info"]
            records += accel_wrap.get("records", [])
        else:
            accel = accel_wrap
    run_info["model"] = model_info
    run_info["m1_accelerate"] = accel

    try:
        idle.append({"where": "after",
                     **measure_idle(torch, pynvml, handle, sampler, rapl=rapl)})
    except Exception as exc:
        run_info["idle_error_after"] = repr(exc)
    run_info["idle_baseline"] = idle
    run_info["finished_utc"] = utc_now()
    run_info["n_records"] = len(records)
    run_info["records_by_experiment"] = {}
    for r in records:
        key = r["experiment"]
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
