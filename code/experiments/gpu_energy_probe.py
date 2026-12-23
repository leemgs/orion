#!/usr/bin/env python3
"""GPU energy telemetry and fixed-policy comparison probe (Orion, preregistered).

Protocol: ``paper/submission/gpu_energy_protocol.md`` (committed before any
measurement was taken).

Runs on a CUDA GPU whose driver exposes NVML power/energy counters (NVIDIA
Tesla T4 on the Kaggle free GPU runtime). Three blocks, fixed by the protocol:

  P1  device-memory streaming of float32 buffers (1 MiB .. 512 MiB) with
      ``torch.sum``: achieved bandwidth and energy per bit across the 4 MiB L2
      boundary;
  P2  host->device (PCIe) copies of 4 MiB .. 512 MiB from pinned and pageable
      host buffers: achieved bandwidth and energy per bit;
  P3  the layered matmul probe (d=2048, 24 layers, batch 8, fp32) across the
      (R_C, R_B) coordinate with four fixed policies (sync_pageable,
      sync_pinned, overlap_pinned, resident), with warm-up, 10 timed windows
      per point, and per-window NVML energy from the cumulative mJ counter
      (cross-checked by trapezoidal integration of power.draw samples).

Everything written here is measured on the device; nothing is modelled. The
analysis script ``analyze_gpu_energy.py`` reads the raw JSONL records and
computes all summaries and the LaTeX macros.

Usage (on the GPU runtime):
    python gpu_energy_probe.py --session s1 --outdir /kaggle/working/gpu_energy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SEED = 20261224
THETA_C = 0.50
THETA_B = 1.00

# Grid fixed by paper/submission/gpu_energy_protocol.md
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


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def classify(r_c: float, r_b: float | None) -> str:
    """Released classifier logic (orion/ratios.py): θ_C=0.5, θ_B=1."""
    if r_c < THETA_C:
        return "capacity-limited"
    if r_b is not None and r_b < THETA_B:
        return "io-limited"
    return "coordination-dominated"


def choose_ops(t_op_s: float, target_s: float = TARGET_WINDOW_S,
               max_ops: int = 200000) -> int:
    """Number of repeats/steps per window so a window lasts about target_s."""
    return int(min(max_ops, max(1, math.ceil(target_s / max(t_op_s, 1e-6)))))


def trapz_window_energy(samples: list[tuple[float, float]],
                        t0: float, t1: float) -> float | None:
    """Trapezoidal integral of power samples clipped to [t0, t1] (seconds, W)."""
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
    """Background NVML power.draw sampler (~50 ms period)."""

    def __init__(self, pynvml_mod, handle, interval_s: float = POWER_SAMPLE_S):
        self.nvml = pynvml_mod
        self.handle = handle
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                w = self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                self._samples.append((time.perf_counter(), w))
            except Exception:
                pass
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[tuple[float, float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return list(self._samples)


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
    return state


def measure_idle(torch_mod, pynvml_mod, handle, sampler: PowerSampler,
                 seconds: float = IDLE_SAMPLE_S) -> dict:
    torch_mod.cuda.synchronize()
    torch_mod.cuda._sleep(1)  # settle the device before the baseline
    torch_mod.cuda.synchronize()
    e0 = read_energy_mj(pynvml_mod, handle)
    t0 = time.perf_counter()
    sampler.start()
    time.sleep(seconds)
    t1 = time.perf_counter()
    samples = sampler.stop()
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
    }


def timed_window(torch_mod, pynvml_mod, handle, sampler: PowerSampler,
                 op, steps: int) -> dict:
    """Run `steps` calls of `op` inside one timed, energy-metered window."""
    torch_mod.cuda.synchronize()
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
    samples = sampler.stop()
    t_window_s = start.elapsed_time(end) / 1e3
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
    }
    out.update(read_state(pynvml_mod, handle))
    return out


def pilot_time(torch_mod, op, reps: int = 20) -> float:
    """Seconds per call of `op`, from CUDA-event timing of `reps` calls."""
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
    """Mean CUDA-event time of one call of `op` over `reps` isolated calls."""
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
# P1: streaming reads across the L2 boundary
# ---------------------------------------------------------------------------
def run_p1(torch_mod, pynvml_mod, handle, sampler, base_meta, log=print):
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
            m = timed_window(torch_mod, pynvml_mod, handle, sampler, op, repeats)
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


# ---------------------------------------------------------------------------
# P2: host -> device (PCIe) transfers
# ---------------------------------------------------------------------------
def run_p2(torch_mod, pynvml_mod, handle, sampler, base_meta, log=print):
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
                                 repeats)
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
    """Fixed (sweep, planned_r_c, comp_repeats, policy) list, shuffled."""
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
    """Return (step_fn, isolated_comp_fn, isolated_xfer_fn, use_nb)."""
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
            # Prefetch offloaded layer 0 into buffer 0 (wait for its last use).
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


def run_p3(torch_mod, pynvml_mod, handle, sampler, base_meta, log=print):
    records = []
    d, n_layers, batch = LAYER_D, LAYER_N, LAYER_BATCH
    bytes_per_layer = d * d * 4
    # Same weights for every policy; pageable and pinned host copies.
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
                             steps_per_window)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="s1")
    ap.add_argument("--outdir", type=Path,
                    default=Path("/kaggle/working/gpu_energy"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip", default="",
                    help="comma list of blocks to skip: P1,P2,P3")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny grid for a code-path smoke test; never used as data")
    args = ap.parse_args()
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}
    if args.smoke:
        global WINDOWS, WARMUP_STEPS, STREAM_SIZES_MIB, H2D_SIZES_MIB
        global RC_FRACS, RB_REPS
        WINDOWS, WARMUP_STEPS = 2, 1
        STREAM_SIZES_MIB = [4, 64]
        H2D_SIZES_MIB = [64]
        RC_FRACS = [0.0, 0.5, 1.0]
        RB_REPS = [1, 4]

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

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    name = pynvml.nvmlDeviceGetName(handle)
    name = name.decode() if isinstance(name, bytes) else name
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    props = torch.cuda.get_device_properties(args.device)
    script_path = Path(__file__).resolve()

    run_info = {
        "session": args.session,
        "started_utc": utc_now(),
        "script": str(script_path.name),
        "script_sha256": sha256_file(script_path),
        "protocol": "paper/submission/gpu_energy_protocol.md",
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
        "energy_counter_supported": True,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu_count": pynvml.nvmlDeviceGetCount(),
        "grid": {
            "stream_sizes_mib": STREAM_SIZES_MIB,
            "h2d_sizes_mib": H2D_SIZES_MIB,
            "layer_d": LAYER_D, "layer_n": LAYER_N, "layer_batch": LAYER_BATCH,
            "rc_fracs": RC_FRACS, "rb_reps": RB_REPS,
            "rb_fixed_frac": RB_FIXED_FRAC, "policies": POLICIES,
            "windows": WINDOWS, "warmup_steps": WARMUP_STEPS,
            "target_window_s": TARGET_WINDOW_S,
            "power_sample_s": POWER_SAMPLE_S,
        },
    }
    idle = []
    try:
        idle.append({"where": "before", **measure_idle(torch, pynvml, handle,
                                                        sampler)})
    except Exception as exc:  # a dead scene must not hide the config
        run_info["idle_error_before"] = repr(exc)

    base_meta = {
        "session": args.session,
        "device": name,
        "driver": run_info["nvml_driver_version"],
    }
    records: list[dict] = []
    if "P1" not in skip:
        records += run_p1(torch, pynvml, handle, sampler, base_meta)
    if "P2" not in skip:
        records += run_p2(torch, pynvml, handle, sampler, base_meta)
    if "P3" not in skip:
        records += run_p3(torch, pynvml, handle, sampler, base_meta)
    try:
        idle.append({"where": "after", **measure_idle(torch, pynvml, handle,
                                                       sampler)})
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
