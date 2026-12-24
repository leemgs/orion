#!/usr/bin/env python3
"""Analyze the preregistered Round-3 GPU measurements (Tesla T4 x2).

Reads the committed raw per-window records only:

  * ``code/results/gpu_energy_r3/records_r3_t4.jsonl`` and
    ``run_info_r3_t4.json`` (Round-3 session: P1, P1b, P2, P3, G1, M1)
  * ``code/results/gpu_energy/records_session{1,2}.jsonl`` and
    ``summary.json`` (Round-2 two-session synthetic probe, for the
    cross-workload comparison)

and writes

  * ``code/results/gpu_energy_r3/summary.json``
  * ``paper/generated_gpu_energy_r3.tex``                (main-text macros)
  * ``paper/generated_gpu_energy_r3_device_table.tex``   (SI Table 6)
  * ``paper/generated_gpu_energy_r3_model_table.tex``    (SI Table 7)
  * ``paper/generated_gpu_energy_r3_transfer_table.tex`` (SI Table 8)

Nothing here measures anything; every number comes from the committed raw
records. Bootstrap seed and resample count are fixed constants.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R2_RESULTS = ROOT / "code/results/gpu_energy"
R3_RESULTS = ROOT / "code/results/gpu_energy_r3"
DEFAULT_TEX = ROOT / "paper/generated_gpu_energy_r3.tex"
DEFAULT_DEVICE_TABLE = ROOT / "paper/generated_gpu_energy_r3_device_table.tex"
DEFAULT_MODEL_TABLE = ROOT / "paper/generated_gpu_energy_r3_model_table.tex"
DEFAULT_TRANSFER_TABLE = ROOT / "paper/generated_gpu_energy_r3_transfer_table.tex"
TIERS = ROOT / "code/results/hardware_context/hardware_tiers.json"

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 10000
R3_SESSIONS = ("r3_t4",)


def bootstrap_mean_ci(values, seed: int = BOOTSTRAP_SEED,
                      resamples: int = BOOTSTRAP_RESAMPLES,
                      alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(resamples, arr.size), replace=True)
    means = draws.mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _stats(values) -> dict:
    vals = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "ci_lo": None, "ci_hi": None}
    lo, hi = bootstrap_mean_ci(vals)
    return {
        "n": len(vals),
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "ci_lo": lo, "ci_hi": hi,
        "min": min(vals), "max": max(vals),
    }


def idle_power_w(info: dict) -> float | None:
    vals = [b.get("power_mean_w") for b in info.get("idle_baseline", [])]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def _add_energy_metrics(rec: dict, idle_w: float | None) -> dict:
    out = dict(rec)
    t = rec.get("t_window_s")
    bytes_moved = rec.get("bytes_moved")
    e = rec.get("energy_counter_j")
    if t and t > 0 and bytes_moved:
        out["bandwidth_bytes_per_s"] = bytes_moved / t
    if e is not None and bytes_moved:
        out["energy_gross_pj_per_bit"] = e / (bytes_moved * 8.0) * 1e12
        if idle_w is not None and t:
            out["energy_incremental_pj_per_bit"] = max(
                0.0, e - idle_w * t) / (bytes_moved * 8.0) * 1e12
    if rec.get("experiment") in ("layered", "realmodel") and e is not None:
        steps = rec.get("steps_per_window") or 1
        e_step = e / steps
        out["energy_per_step_j_calc"] = e_step
        t_step = rec["t_window_s"] / steps if rec.get("t_window_s") else None
        if idle_w is not None and t_step:
            out["energy_step_incremental_j"] = max(0.0, e_step - idle_w * t_step)
        bt = rec.get("bytes_transferred")
        if bt:
            if rec.get("experiment") == "layered":
                out["energy_per_byte_gross_pj"] = e_step / bt * 1e12
                if idle_w is not None and t_step:
                    out["energy_per_byte_incremental_pj"] = max(
                        0.0, e_step - idle_w * t_step) / bt * 1e12
            else:
                out["energy_per_transferred_byte_pj_calc"] = e_step / bt * 1e12
    return out


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _mean_or_none(stat: dict | None):
    if not stat or stat.get("mean") is None:
        return None
    return stat["mean"]


def _group_stats(rows: list[dict], keys: tuple, metric_fields: tuple) -> list[dict]:
    groups: dict = {}
    for r in rows:
        k = tuple(r.get(f) for f in keys)
        groups.setdefault(k, []).append(r)
    out = []
    for k in sorted(groups, key=lambda x: tuple("" if v is None else str(v) for v in x)):
        sub = groups[k]
        entry = {f: v for f, v in zip(keys, k)}
        entry["n_windows"] = len(sub)
        for field in metric_fields:
            entry[field] = _stats([r.get(field) for r in sub])
        out.append(entry)
    return out


def analyze_r3(recs: list[dict], info: dict, tag: str = "r3_t4") -> dict:
    idle_w = idle_power_w(info)
    enriched = [_add_energy_metrics(r, idle_w) for r in recs]
    summary: dict = {
        "provenance": {
            "session": tag,
            "source": f"code/results/gpu_energy_r3/records_{tag}.jsonl",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "device": info.get("device_name"),
            "driver": info.get("nvml_driver_version"),
            "script_sha256": info.get("script_sha256"),
            "started_utc": info.get("started_utc"),
            "finished_utc": info.get("finished_utc"),
            "idle_power_w": idle_w,
            "idle_baseline": info.get("idle_baseline"),
            "power_limit_w": info.get("power_limit_w"),
            "l2_cache_size_bytes": info.get("l2_cache_size_bytes"),
            "memory_total_bytes": info.get("memory_total_bytes"),
            "torch": info.get("torch"),
            "torch_cuda": info.get("torch_cuda"),
            "python": info.get("python"),
            "n_records": info.get("n_records"),
            "gpu_count": info.get("gpu_count"),
            "rapl": info.get("rapl"),
            "model": info.get("model"),
            "m1_accelerate": info.get("m1_accelerate"),
            "topology": info.get("topology"),
            "capability": {
                k: info.get("capability", {}).get(k)
                for k in ("cuda_device_count", "devices", "nvml_devices",
                          "libs", "hf_opt350m_sha", "meminfo", "cpu_model")
            } if isinstance(info.get("capability"), dict) else None,
        },
        "p1_stream": [],
        "p1b_dtype": [],
        "p2_h2d": [],
        "p3_layered": [],
        "g1_concurrent": [],
        "m1_realmodel": [],
        "aux": {},
    }

    # ---- P1 streaming ------------------------------------------------
    p1_rows = [r for r in enriched if r.get("experiment") == "stream"]
    for mib in sorted({r["size_mib"] for r in p1_rows}):
        rows = [r for r in p1_rows if r["size_mib"] == mib]
        summary["p1_stream"].append({
            "size_mib": mib, "bytes": rows[0]["size_bytes"],
            "n_windows": len(rows),
            "bandwidth_gbs": _stats([r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
            "energy_gross_pj_per_bit": _stats([r["energy_gross_pj_per_bit"] for r in rows]),
            "energy_incremental_pj_per_bit": _stats(
                [r.get("energy_incremental_pj_per_bit") for r in rows]),
            "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
        })

    # ---- P1b dtype sensitivity ---------------------------------------
    p1b_rows = [r for r in enriched if r.get("experiment") == "stream_dtype"]
    for dtype in sorted({r["dtype"] for r in p1b_rows}):
        rows = [r for r in p1b_rows if r["dtype"] == dtype]
        summary["p1b_dtype"].append({
            "dtype": dtype, "size_mib": rows[0]["size_mib"],
            "n_windows": len(rows),
            "bandwidth_gbs": _stats([r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
            "energy_gross_pj_per_bit": _stats([r["energy_gross_pj_per_bit"] for r in rows]),
            "energy_incremental_pj_per_bit": _stats(
                [r.get("energy_incremental_pj_per_bit") for r in rows]),
            "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
        })

    # ---- P2 H2D ------------------------------------------------------
    p2_rows = [r for r in enriched if r.get("experiment") == "h2d"]
    for pinned in (True, False):
        for mib in sorted({r["size_mib"] for r in p2_rows
                           if r["host_pinned"] == pinned}):
            rows = [r for r in p2_rows if r["host_pinned"] == pinned
                    and r["size_mib"] == mib]
            summary["p2_h2d"].append({
                "host_pinned": pinned,
                "policy": "h2d_pinned" if pinned else "h2d_pageable",
                "size_mib": mib, "bytes": rows[0]["size_bytes"],
                "n_windows": len(rows),
                "bandwidth_gbs": _stats([r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
                "energy_gross_pj_per_bit": _stats([r["energy_gross_pj_per_bit"] for r in rows]),
                "energy_incremental_pj_per_bit": _stats(
                    [r.get("energy_incremental_pj_per_bit") for r in rows]),
                "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
                "pcie_rx_mean_kbs": _stats([r.get("pcie_rx_mean_kbs") for r in rows]),
            })

    # ---- P3 layered --------------------------------------------------
    p3_rows = [r for r in enriched if r.get("experiment") == "layered"]
    keys = sorted({(r["sweep"], r["policy"], r.get("n_offloaded_layers"),
                    r.get("comp_repeats")) for r in p3_rows},
                  key=lambda k: (k[0], k[1], k[2] or 0, k[3] or 0))
    for sweep, policy, n_off, comp_rep in keys:
        rows = [r for r in p3_rows if r["sweep"] == sweep
                and r["policy"] == policy
                and r.get("n_offloaded_layers") == n_off
                and r.get("comp_repeats") == comp_rep]
        summary["p3_layered"].append({
            "sweep": sweep, "policy": policy, "r_c": rows[0]["r_c"],
            "planned_r_c": rows[0].get("planned_r_c"),
            "n_resident_layers": rows[0].get("n_resident_layers"),
            "n_offloaded_layers": n_off,
            "comp_repeats": comp_rep,
            "bytes_transferred": rows[0].get("bytes_transferred"),
            "n_windows": len(rows),
            "steps_per_window_mean": statistics.mean(
                r["steps_per_window"] for r in rows),
            "t_step_ms": _stats([r["t_step_s"] * 1e3 for r in rows]),
            "t_comp_iso_ms": _stats([r["t_comp_iso_s"] * 1e3 for r in rows
                                     if r.get("t_comp_iso_s") is not None]),
            "t_transfer_iso_ms": _stats([r["t_transfer_iso_s"] * 1e3 for r in rows
                                         if r.get("t_transfer_iso_s") is not None]),
            "r_b": _stats([r.get("r_b") for r in rows]),
            "energy_per_step_j": _stats([r["energy_per_step_j_calc"] for r in rows]),
            "energy_step_incremental_j": _stats(
                [r.get("energy_step_incremental_j") for r in rows]),
            "energy_per_byte_gross_pj": _stats(
                [r.get("energy_per_byte_gross_pj") for r in rows]),
            "energy_per_byte_incremental_pj": _stats(
                [r.get("energy_per_byte_incremental_pj") for r in rows]),
            "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
        })

    # ---- G1 concurrent multi-GPU streaming ---------------------------
    mg_rows = [r for r in enriched if r.get("experiment") == "stream_mgpu"]
    for mib in sorted({r["size_mib"] for r in mg_rows}):
        for dev in sorted({r["device_index"] for r in mg_rows
                           if r["size_mib"] == mib}):
            rows = [r for r in mg_rows if r["size_mib"] == mib
                    and r["device_index"] == dev and "t_window_s" in r]
            if not rows:
                continue
            summary["g1_concurrent"].append({
                "size_mib": mib, "device_index": dev,
                "n_windows": len(rows),
                "bandwidth_gbs": _stats([r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
                "energy_gross_pj_per_bit": _stats(
                    [r["energy_gross_pj_per_bit"] for r in rows]),
                "energy_incremental_pj_per_bit": _stats(
                    [r.get("energy_incremental_pj_per_bit") for r in rows]),
                "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
            })

    # ---- auxiliary counters / decomposition --------------------------
    trapz_ratios = []
    for r in enriched:
        e = r.get("energy_counter_j")
        t = r.get("energy_trapz_j")
        if e is not None and t is not None and e > 0:
            trapz_ratios.append(t / e)
    pcie_rows = [r for r in p2_rows if r.get("pcie_rx_mean_kbs") is not None
                 and r.get("bandwidth_bytes_per_s")]
    pcie_corr = None
    if len(pcie_rows) > 2:
        x = np.array([r["pcie_rx_mean_kbs"] for r in pcie_rows], dtype=float)
        y = np.array([r["bandwidth_bytes_per_s"] for r in pcie_rows], dtype=float)
        if x.std() > 0 and y.std() > 0:
            pcie_corr = float(np.corrcoef(x, y)[0, 1])
    pcie_512 = [r for r in p2_rows if r["host_pinned"] and r["size_mib"] == 512
                and r.get("pcie_rx_mean_kbs") is not None]
    pcie_counter_gbs = None
    pcie_measured_gbs = None
    if pcie_512:
        pcie_counter_gbs = statistics.mean(
            r["pcie_rx_mean_kbs"] for r in pcie_512) * 1000.0 / 1e9
        pcie_measured_gbs = statistics.mean(
            r["bandwidth_bytes_per_s"] for r in pcie_512) / 1e9
    idle_entries = []
    for b in info.get("idle_baseline", []):
        idle_entries.append({
            "where": b.get("where"),
            "power_mean_w": b.get("power_mean_w"),
            "power_min_w": b.get("power_min_w"),
            "power_max_w": b.get("power_max_w"),
            "energy_counter_rate_w": b.get("energy_counter_rate_w"),
        })
    topo = info.get("topology") or {}
    topology_idle = []
    for d in topo.get("devices", []):
        val = (d.get("idle") or {}).get("power_mean_w")
        if val is not None:
            topology_idle.append({"device_index": d.get("index"),
                                  "power_mean_w": val})
    idle_means = [b["power_mean_w"] for b in idle_entries
                  if b.get("power_mean_w") is not None]
    idle_all = idle_means + [t["power_mean_w"] for t in topology_idle]

    def _clock_summary(exp: str) -> dict:
        rows = [r for r in enriched if r.get("experiment") == exp]
        clocks = sorted(r["sm_clock_mhz"] for r in rows
                        if r.get("sm_clock_mhz") is not None)
        thr = [r.get("throttle_reasons") for r in rows
               if r.get("throttle_reasons") is not None]
        temps = [r.get("temp_c") for r in rows if r.get("temp_c") is not None]
        if not clocks:
            return {"n": 0}
        return {
            "n": len(clocks),
            "sm_clock_min_mhz": clocks[0],
            "sm_clock_max_mhz": clocks[-1],
            "sm_clock_median_mhz": statistics.median(clocks),
            "sm_clock_p10_mhz": clocks[len(clocks) // 10],
            "sm_clock_p90_mhz": clocks[9 * len(clocks) // 10],
            "throttle_nonzero_frac": (sum(1 for t in thr if t) / len(thr)
                                       if thr else None),
            "temp_min_c": min(temps) if temps else None,
            "temp_max_c": max(temps) if temps else None,
        }

    summary["aux"] = {
        "trapz_over_counter": {
            "n": len(trapz_ratios),
            "median": statistics.median(trapz_ratios) if trapz_ratios else None,
            "mean": statistics.mean(trapz_ratios) if trapz_ratios else None,
            "p05": float(np.quantile(trapz_ratios, 0.05)) if trapz_ratios else None,
            "p95": float(np.quantile(trapz_ratios, 0.95)) if trapz_ratios else None,
            "min": min(trapz_ratios) if trapz_ratios else None,
            "max": max(trapz_ratios) if trapz_ratios else None,
        },
        "pcie_counter": {
            "n_windows": len(pcie_rows),
            "pearson_r_throughput_vs_bandwidth": pcie_corr,
            "pinned_512_mib_counter_gbs": pcie_counter_gbs,
            "pinned_512_mib_measured_gbs": pcie_measured_gbs,
            "ratio_counter_over_measured": (
                pcie_counter_gbs / pcie_measured_gbs
                if pcie_counter_gbs and pcie_measured_gbs else None),
        },
        "idle": {
            "entries": idle_entries,
            "topology_idle": topology_idle,
            "mean_min_w": min(idle_all) if idle_all else None,
            "mean_max_w": max(idle_all) if idle_all else None,
            "spread_w": (max(idle_all) - min(idle_all)) if idle_all else None,
        },
        "clocks": {"layered": _clock_summary("layered"),
                   "realmodel": _clock_summary("realmodel")},
        "rapl": info.get("rapl"),
        "topology": info.get("topology"),
    }

    # ---- M1 real checkpoint rows --------------------------------------
    m1_rows = [r for r in enriched if r.get("experiment") == "realmodel"]
    m1_keys = ("sweep", "policy", "seq_len", "n_offloaded_layers",
               "n_resident_layers", "planned_f")
    m1_summary = _group_stats(
        m1_rows, m1_keys,
        ("t_step_s", "t_comp_iso_s", "t_transfer_iso_s", "r_b",
         "energy_per_step_j_calc", "energy_per_transferred_byte_pj_calc",
         "power_mean_w", "logit_max_abs_diff"))
    for row in m1_summary:
        sub = [r for r in m1_rows
               if all(r.get(f) == row.get(f) for f in m1_keys)]
        row["bytes_transferred"] = sub[0].get("bytes_transferred")
        row["r_c"] = sub[0].get("r_c")
        row["steps_per_window"] = statistics.mean(
            r["steps_per_window"] for r in sub)
        t_s = row.pop("t_step_s")["mean"]
        row["t_step_ms"] = _stats([r["t_step_s"] * 1e3 for r in sub])
        row["t_comp_iso_ms"] = _stats([r["t_comp_iso_s"] * 1e3 for r in sub
                                       if r.get("t_comp_iso_s") is not None])
        row["t_transfer_iso_ms"] = _stats(
            [r["t_transfer_iso_s"] * 1e3 for r in sub
             if r.get("t_transfer_iso_s") is not None])
        row["energy_per_step_j"] = _stats(
            [r["energy_per_step_j_calc"] for r in sub])
        row["energy_per_bit_gross_pj"] = _stats(
            [r.get("energy_per_transferred_byte_pj_calc", 0.0) / 8.0
             for r in sub if r.get("bytes_transferred")])
        row["logit_valid_all"] = all(bool(r.get("logit_valid")) for r in sub)
        row["logit_max_abs_diff_overall"] = max(
            (r.get("logit_max_abs_diff") or 0.0) for r in sub)
        row["model_id"] = sub[0].get("model_id")
        row["_t_step_mean_ms"] = t_s * 1e3 if t_s is not None else None
    summary["m1_realmodel"] = m1_summary

    # resident energy lookup by seq_len, pooled over all resident rows at that
    # T (the T=512 configuration is measured once in each of sweeps M1-A and
    # M1-B; their mean is the resident reference for that T).
    resident_sum: dict[int, float] = {}
    resident_n: dict[int, int] = {}
    for row in m1_summary:
        if row["policy"] == "resident":
            T = int(row["seq_len"])
            e = _mean_or_none(row["energy_per_step_j"])
            n = row["n_windows"]
            if e is not None:
                resident_sum[T] = resident_sum.get(T, 0.0) + e * n
                resident_n[T] = resident_n.get(T, 0) + n
    resident_by_key = {T: resident_sum[T] / resident_n[T]
                       for T in resident_sum if resident_n[T]}
    for row in m1_summary:
        T = int(row["seq_len"])
        bytes_t = row.get("bytes_transferred") or 0
        e_mean = _mean_or_none(row["energy_per_step_j"])
        res_e = resident_by_key.get(T)
        if bytes_t > 0 and e_mean is not None and res_e is not None:
            delta = e_mean - res_e
            f_hbm = bytes_t * 8.0 * 3.9e-12
            f_dram_lo = bytes_t * 8.0 * 10e-12
            f_dram_hi = bytes_t * 8.0 * 20e-12
            row["energy_increment_vs_resident_j"] = delta
            row["floor_hbm2_j"] = f_hbm
            row["floor_dram_lo_j"] = f_dram_lo
            row["floor_dram_hi_j"] = f_dram_hi
            row["floor_ratio_min"] = delta / f_dram_hi if delta > 0 else None
            row["floor_ratio_max"] = delta / f_hbm if delta > 0 else None
            row["floor_holds"] = bool(delta >= f_dram_hi)
        else:
            row["energy_increment_vs_resident_j"] = None
            row["floor_ratio_min"] = None
            row["floor_ratio_max"] = None
            row["floor_holds"] = None

    summary["checks"] = evaluate_r3(summary, info, p3_rows, m1_rows, m1_summary)
    return summary


def evaluate_r3(summary: dict, info: dict, p3_rows: list[dict],
                m1_rows: list[dict], m1_summary: list[dict]) -> dict:
    checks: dict = {}

    # --- synthetic P3 checks (same definitions as Round 2) ---
    p3 = summary["p3_layered"]
    rc_rows = [r for r in p3 if r["sweep"] == "R_C"]
    resident = next((r for r in rc_rows if r["policy"] == "resident"), None)
    h3 = {}
    if resident:
        res_ms = _mean_or_none(resident["t_step_ms"])
        for policy in ("sync_pageable", "sync_pinned", "overlap_pinned"):
            cap = [r for r in rc_rows if r["policy"] == policy and r["r_c"] < 0.5]
            if cap and res_ms:
                cap_mean = statistics.mean(_mean_or_none(r["t_step_ms"]) for r in cap)
                h3[policy] = {"resident_ms": res_ms,
                              "capacity_limited_mean_ms": cap_mean,
                              "ratio": cap_mean / res_ms,
                              "direction_holds": cap_mean > res_ms}
    checks["H3_residency"] = h3

    add_errs = []
    add_errs_pinned = []
    for r in rc_rows:
        if r["policy"] in ("sync_pageable", "sync_pinned"):
            tc = _mean_or_none(r["t_comp_iso_ms"])
            tx = _mean_or_none(r["t_transfer_iso_ms"])
            ts = _mean_or_none(r["t_step_ms"])
            if tc and tx and ts:
                err = abs(ts - (tc + tx)) / (tc + tx)
                add_errs.append(err)
                if r["policy"] == "sync_pinned":
                    add_errs_pinned.append(err)
    checks["sync_additive"] = {
        "max_rel_err": max(add_errs) if add_errs else None,
        "mean_rel_err": statistics.mean(add_errs) if add_errs else None,
        "max_rel_err_pinned": max(add_errs_pinned) if add_errs_pinned else None,
        "n_points": len(add_errs),
    }

    h4 = []
    by_point: dict = {}
    for r in p3:
        by_point.setdefault((r["sweep"], r["r_c"], r["comp_repeats"]), {})[
            r["policy"]] = r
    for key, pols in sorted(by_point.items(),
                            key=lambda kv: (kv[0][0], kv[0][1] or 0,
                                            kv[0][2] or 0)):
        if "sync_pinned" in pols and "overlap_pinned" in pols:
            s_ms = _mean_or_none(pols["sync_pinned"]["t_step_ms"])
            o_ms = _mean_or_none(pols["overlap_pinned"]["t_step_ms"])
            rb = (_mean_or_none(pols["overlap_pinned"]["r_b"])
                  or _mean_or_none(pols["sync_pinned"]["r_b"]))
            if s_ms and o_ms:
                ideal = (1 + min(rb, 1 / rb)) if rb and rb > 0 else None
                h4.append({
                    "sweep": key[0], "r_c": key[1], "comp_repeats": key[2],
                    "r_b": rb, "sync_pinned_ms": s_ms,
                    "overlap_pinned_ms": o_ms,
                    "speedup": s_ms / o_ms,
                    "ideal_overlap_speedup": ideal,
                })
    checks["H4_overlap"] = h4
    rc_h4 = [h for h in h4 if h["sweep"] == "R_C"]
    rb_h4 = [h for h in h4 if h["sweep"] == "R_B"]
    checks["overlap_residency_sweep"] = {
        "n_points": len(rc_h4),
        "max_rel_gap_to_ideal": (
            max(abs(h["speedup"] - h["ideal_overlap_speedup"])
                / h["ideal_overlap_speedup"] for h in rc_h4) if rc_h4 else None),
        "speedup_min": min(h["speedup"] for h in rc_h4) if rc_h4 else None,
        "speedup_max": max(h["speedup"] for h in rc_h4) if rc_h4 else None,
    }
    mid = [h for h in rb_h4 if 0.5 <= h["r_b"] <= 2.0]
    checks["overlap_rb_sweep"] = {
        "n_points": len(rb_h4),
        "mid_speedup_min": min(h["speedup"] for h in mid) if mid else None,
        "mid_speedup_max": max(h["speedup"] for h in mid) if mid else None,
        "mid_ideal_min": min(h["ideal_overlap_speedup"] for h in mid) if mid else None,
        "mid_ideal_max": max(h["ideal_overlap_speedup"] for h in mid) if mid else None,
        "peak_speedup": max(h["speedup"] for h in rb_h4) if rb_h4 else None,
        "peak_r_b": (max(rb_h4, key=lambda h: h["speedup"])["r_b"]
                     if rb_h4 else None),
    }

    if TIERS.exists() and resident:
        tiers = json.loads(TIERS.read_text(encoding="utf-8"))
        er = tiers["energy_references"]
        hbm2 = er["hbm2_pj_per_bit"]["value"]
        dram_lo = er["offchip_dram_pj_per_bit"]["low"]
        dram_hi = er["offchip_dram_pj_per_bit"]["high"]
        rc0 = next((r for r in rc_rows if r["policy"] == "sync_pinned"
                    and r["r_c"] == 0.0), None)
        if rc0:
            bt = rc0["bytes_transferred"]
            delta = (_mean_or_none(rc0["energy_per_step_j"])
                     - _mean_or_none(resident["energy_per_step_j"]))
            checks["floor_comparison"] = {
                "bytes_transferred": bt,
                "step_energy_rc0_sync_pinned_j": _mean_or_none(rc0["energy_per_step_j"]),
                "resident_step_energy_j": _mean_or_none(resident["energy_per_step_j"]),
                "movement_increment_j": delta,
                "floor_hbm2_j": bt * 8.0 * hbm2 * 1e-12,
                "floor_dram_lo_j": bt * 8.0 * dram_lo * 1e-12,
                "floor_dram_hi_j": bt * 8.0 * dram_hi * 1e-12,
                "ratio_min": delta / (bt * 8.0 * dram_hi * 1e-12),
                "ratio_max": delta / (bt * 8.0 * hbm2 * 1e-12),
            }

    # --- M1 real-checkpoint checks ---
    def _m1(sweep=None, policy=None, seq_len=None, n_off=None):
        out = m1_summary
        if sweep is not None:
            out = [r for r in out if r["sweep"] == sweep]
        if policy is not None:
            out = [r for r in out if r["policy"] == policy]
        if seq_len is not None:
            out = [r for r in out if int(r["seq_len"]) == seq_len]
        if n_off is not None:
            out = [r for r in out if r["n_offloaded_layers"] == n_off]
        return out

    res_row = _m1("M1_A", "resident", 512)
    res_row = res_row[0] if res_row else None
    real_res_ms = _mean_or_none(res_row["t_step_ms"]) if res_row else None
    h1 = {}
    for policy in ("sync_pageable", "sync_pinned", "overlap_pinned"):
        cap = [r for r in _m1("M1_A", policy, 512)
               if r["planned_f"] in (0.0, 0.25)]
        if cap and real_res_ms:
            cap_mean = statistics.mean(_mean_or_none(r["t_step_ms"]) for r in cap)
            h1[policy] = {"resident_ms": real_res_ms,
                          "capacity_limited_mean_ms": cap_mean,
                          "ratio": cap_mean / real_res_ms,
                          "direction_holds": cap_mean > real_res_ms}
    checks["M1_H1_residency"] = h1

    add = []
    for r in m1_summary:
        if r["policy"] not in ("sync_pageable", "sync_pinned"):
            continue
        tc = _mean_or_none(r["t_comp_iso_ms"])
        tx = _mean_or_none(r["t_transfer_iso_ms"])
        ts = _mean_or_none(r["t_step_ms"])
        if tc and tx and ts:
            add.append({
                "sweep": r["sweep"], "policy": r["policy"],
                "seq_len": r["seq_len"], "r_b": _mean_or_none(r["r_b"]),
                "t_step_ms": ts, "t_comp_iso_ms": tc,
                "t_transfer_iso_ms": tx,
                "rel_err": abs(ts - (tc + tx)) / (tc + tx),
            })
    checks["M1_H2_additive"] = {
        "points": add,
        "mean_rel_err": statistics.mean([a["rel_err"] for a in add]) if add else None,
        "max_rel_err": max([a["rel_err"] for a in add]) if add else None,
        "max_rel_err_sync_pinned": (
            max([a["rel_err"] for a in add if a["policy"] == "sync_pinned"])
            if any(a["policy"] == "sync_pinned" for a in add) else None),
        "n_points": len(add),
    }

    ovl = []
    for sweep in ("M1_A", "M1_B"):
        sync_rows = _m1(sweep, "sync_pinned")
        for srow in sync_rows:
            match = [orow for orow in _m1(sweep, "overlap_pinned")
                     if int(orow["seq_len"]) == int(srow["seq_len"])
                     and orow["planned_f"] == srow["planned_f"]]
            if not match:
                continue
            orow = match[0]
            s_ms = _mean_or_none(srow["t_step_ms"])
            o_ms = _mean_or_none(orow["t_step_ms"])
            rb = _mean_or_none(orow["r_b"]) or _mean_or_none(srow["r_b"])
            if not (s_ms and o_ms):
                continue
            ideal = (1 + min(rb, 1 / rb)) if rb and rb > 0 else None
            speedup = s_ms / o_ms
            attain = ((speedup - 1) / (ideal - 1)
                      if ideal and ideal > 1.0001 else None)
            ovl.append({
                "sweep": sweep, "seq_len": int(srow["seq_len"]),
                "planned_f": srow["planned_f"], "r_c": srow["r_c"],
                "r_b": rb, "sync_pinned_ms": s_ms,
                "overlap_pinned_ms": o_ms, "speedup": speedup,
                "ideal_overlap_speedup": ideal,
                "attainment": attain,
            })
    checks["M1_H3_overlap"] = ovl
    below = [o for o in ovl if o["r_b"] is not None and o["r_b"] < 1.0
             and o["attainment"] is not None]
    midm = [o for o in ovl if o["r_b"] is not None and 0.5 <= o["r_b"] <= 2.0]
    above = [o for o in ovl if o["r_b"] is not None and o["r_b"] >= 1.0]
    checks["M1_H3_summary"] = {
        "n_points": len(ovl),
        "speedup_min": min(o["speedup"] for o in ovl) if ovl else None,
        "speedup_max": max(o["speedup"] for o in ovl) if ovl else None,
        "rb_attained_min": min(o["r_b"] for o in ovl) if ovl else None,
        "rb_attained_max": max(o["r_b"] for o in ovl) if ovl else None,
        "below_one_attain_min": min(o["attainment"] for o in below) if below else None,
        "below_one_attain_max": max(o["attainment"] for o in below) if below else None,
        "below_one_gap_max_pct": (
            max(abs(o["speedup"] - o["ideal_overlap_speedup"])
                / o["ideal_overlap_speedup"] for o in below) * 100
            if below else None),
        "mid_speedup_min": min(o["speedup"] for o in midm) if midm else None,
        "mid_speedup_max": max(o["speedup"] for o in midm) if midm else None,
        "mid_ideal_min": min(o["ideal_overlap_speedup"] for o in midm) if midm else None,
        "mid_ideal_max": max(o["ideal_overlap_speedup"] for o in midm) if midm else None,
        "above_one_attain_min": min(o["attainment"] for o in above
                                    if o["attainment"] is not None) if above else None,
        "above_one_attain_max": max(o["attainment"] for o in above
                                    if o["attainment"] is not None) if above else None,
    }

    floor_rows = [r for r in m1_summary
                  if r.get("energy_increment_vs_resident_j") is not None
                  and r.get("bytes_transferred")]
    floor_positive = [r for r in floor_rows
                      if r["energy_increment_vs_resident_j"] > 0]
    floor_negative = [r for r in floor_rows
                      if r["energy_increment_vs_resident_j"] < 0]
    floor_holds_rows = [r for r in floor_rows if r.get("floor_holds")]
    checks["M1_H4_floor"] = {
        "n_points": len(floor_rows),
        "n_positive_increment": len(floor_positive),
        "n_negative_increment": len(floor_negative),
        "n_holds_dram_hi_floor": len(floor_holds_rows),
        "n_below_floor": len(floor_rows) - len(floor_holds_rows),
        "ratio_min": min(r["floor_ratio_min"] for r in floor_holds_rows)
        if floor_holds_rows else None,
        "ratio_max": max(r["floor_ratio_max"] for r in floor_holds_rows)
        if floor_holds_rows else None,
        "ratio_min_positive": min(r["floor_ratio_min"] for r in floor_positive)
        if floor_positive else None,
        "ratio_max_positive": max(r["floor_ratio_max"] for r in floor_positive)
        if floor_positive else None,
        "rows": [{
            "sweep": r["sweep"], "policy": r["policy"], "seq_len": r["seq_len"],
            "bytes_transferred": r["bytes_transferred"],
            "energy_per_step_j": _mean_or_none(r["energy_per_step_j"]),
            "increment_j": r["energy_increment_vs_resident_j"],
            "floor_hbm2_j": r["floor_hbm2_j"],
            "floor_dram_hi_j": r["floor_dram_hi_j"],
            "ratio_min": r["floor_ratio_min"],
            "ratio_max": r["floor_ratio_max"],
            "holds": r["floor_holds"],
        } for r in floor_rows],
    }

    # --- cross-device / cross-workload coordinate transfer ------------
    r2_summary_path = R2_RESULTS / "summary.json"
    r2_coord = None
    if r2_summary_path.exists():
        r2 = json.loads(r2_summary_path.read_text(encoding="utf-8"))
        r2c = r2.get("checks", {})
        r2_add = []
        for rr in r2.get("p3_layered", []):
            if rr.get("sweep") != "R_C" or rr.get("policy") not in (
                    "sync_pageable", "sync_pinned"):
                continue
            tc = _mean_or_none(rr.get("t_comp_iso_ms"))
            tx = _mean_or_none(rr.get("t_transfer_iso_ms"))
            ts = _mean_or_none(rr.get("t_step_ms"))
            if tc and tx and ts:
                r2_add.append(abs(ts - (tc + tx)) / (tc + tx))
        r2_coord = {
            "additive_mean": (statistics.mean(r2_add) if r2_add else None),
            "additive_max": r2c.get("sync_additive", {}).get("max_rel_err"),
            "additive_n": r2c.get("sync_additive", {}).get("n_points"),
            "overlap_max_gap": r2c.get("overlap_residency_sweep", {}).get(
                "max_rel_gap_to_ideal"),
            "overlap_mid_speedup_min": r2c.get("overlap_rb_sweep", {}).get(
                "mid_speedup_min"),
            "overlap_mid_speedup_max": r2c.get("overlap_rb_sweep", {}).get(
                "mid_speedup_max"),
            "overlap_mid_ideal_min": r2c.get("overlap_rb_sweep", {}).get(
                "mid_ideal_min"),
            "overlap_mid_ideal_max": r2c.get("overlap_rb_sweep", {}).get(
                "mid_ideal_max"),
            "floor_ratio_min": r2c.get("floor_comparison", {}).get("ratio_min"),
            "floor_ratio_max": r2c.get("floor_comparison", {}).get("ratio_max"),
        }

    # R2 vs R3 synthetic agreement (point-mean step latency at shared grid)
    agree = None
    r2_rec_path = R2_RESULTS / "records_session1.jsonl"
    if r2_rec_path.exists():
        r2_recs = load_jsonl(r2_rec_path)
        r2_info = json.loads((R2_RESULTS / "run_info_session1.json").read_text())
        r2_idle = idle_power_w(r2_info)
        r2_lay = [_add_energy_metrics(r, r2_idle) for r in r2_recs
                  if r.get("experiment") == "layered"]
        diffs = []
        for row in summary["p3_layered"]:
            match = [r for r in r2_lay
                     if r["sweep"] == row["sweep"] and r["policy"] == row["policy"]
                     and r.get("n_offloaded_layers") == row["n_offloaded_layers"]
                     and r.get("comp_repeats") == row["comp_repeats"]]
            if not match:
                continue
            a = statistics.mean(r["t_step_s"] * 1e3 for r in match)
            b = _mean_or_none(row["t_step_ms"])
            if a and b:
                diffs.append(abs(b - a) / (0.5 * (a + b)))
        agree = {"n_points": len(diffs),
                 "median_rel_diff": statistics.median(diffs) if diffs else None,
                 "max_rel_diff": max(diffs) if diffs else None}
    checks["r2_vs_r3_synthetic"] = agree

    checks["coordinate_transfer"] = {
        "r2_t4_synthetic": r2_coord,
        "r3_t4_synthetic": {
            "additive_max": checks["sync_additive"]["max_rel_err"],
            "additive_mean": checks["sync_additive"]["mean_rel_err"],
            "additive_n": checks["sync_additive"]["n_points"],
            "overlap_max_gap": checks["overlap_residency_sweep"]["max_rel_gap_to_ideal"],
            "overlap_mid_speedup_min": checks["overlap_rb_sweep"]["mid_speedup_min"],
            "overlap_mid_speedup_max": checks["overlap_rb_sweep"]["mid_speedup_max"],
            "overlap_mid_ideal_min": checks["overlap_rb_sweep"]["mid_ideal_min"],
            "overlap_mid_ideal_max": checks["overlap_rb_sweep"]["mid_ideal_max"],
            "floor_ratio_min": checks.get("floor_comparison", {}).get("ratio_min"),
            "floor_ratio_max": checks.get("floor_comparison", {}).get("ratio_max"),
        },
        "r3_t4_real": {
            "additive_mean": checks["M1_H2_additive"]["mean_rel_err"],
            "additive_max": checks["M1_H2_additive"]["max_rel_err"],
            "additive_n": checks["M1_H2_additive"]["n_points"],
            "overlap_below_one_attain_min": checks["M1_H3_summary"]["below_one_attain_min"],
            "overlap_below_one_attain_max": checks["M1_H3_summary"]["below_one_attain_max"],
            "overlap_below_one_gap_max_pct": checks["M1_H3_summary"]["below_one_gap_max_pct"],
            "overlap_mid_speedup_min": checks["M1_H3_summary"]["mid_speedup_min"],
            "overlap_mid_speedup_max": checks["M1_H3_summary"]["mid_speedup_max"],
            "overlap_mid_ideal_min": checks["M1_H3_summary"]["mid_ideal_min"],
            "overlap_mid_ideal_max": checks["M1_H3_summary"]["mid_ideal_max"],
            "floor_ratio_min": checks["M1_H4_floor"]["ratio_min"],
            "floor_ratio_max": checks["M1_H4_floor"]["ratio_max"],
            "floor_holds": f"{checks['M1_H4_floor']['n_holds_dram_hi_floor']}"
                           f"/{checks['M1_H4_floor']['n_points']}",
        },
        "hbm2_p100": {
            "available": False,
            "reason": ("Kaggle reports NvidiaTeslaP100 as retired and runs "
                       "sessions on the default GPU (NvidiaTeslaT4); the "
                       "capability kernel recorded 2 x Tesla T4 (16 GB GDDR6). "
                       "No HBM2 device was measured."),
        },
    }
    return checks


def _fmt(x, digits=2):
    if x is None:
        return "---"
    return f"{x:.{digits}f}"


def _sci(x, digits=1):
    if x is None:
        return "---"
    if x == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    mant = x / (10 ** exp)
    return f"{mant:.{digits}f}\\times10^{{{exp}}}"


def _find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def latex_outputs(summary: dict) -> tuple[str, str, str, str]:
    p1 = summary["p1_stream"]
    p1b = summary["p1b_dtype"]
    p2 = summary["p2_h2d"]
    p3 = summary["p3_layered"]
    mg = summary["g1_concurrent"]
    aux = summary["aux"]
    m1 = summary["m1_realmodel"]
    checks = summary["checks"]
    prov = summary["provenance"]
    macros: dict[str, str] = {}

    macros["GpuRThreeWindows"] = str(max((r["n_windows"] for r in p3), default=0))
    macros["GpuRThreeModelName"] = "OPT-350M"
    macros["GpuRThreeModelSeq"] = "512"

    # dtype sensitivity
    dt32 = next((r for r in p1b if r["dtype"] == "float32"), None)
    dt16 = next((r for r in p1b if r["dtype"] == "float16"), None)
    if dt32:
        macros["GpuRThreeDtypeFpThreeTwoBw"] = _fmt(_mean_or_none(dt32["bandwidth_gbs"]), 0)
        macros["GpuRThreeDtypeFpThreeTwoPj"] = _fmt(
            _mean_or_none(dt32["energy_gross_pj_per_bit"]), 1)
    if dt16:
        macros["GpuRThreeDtypeFpOneSixBw"] = _fmt(_mean_or_none(dt16["bandwidth_gbs"]), 0)
        macros["GpuRThreeDtypeFpOneSixPj"] = _fmt(
            _mean_or_none(dt16["energy_gross_pj_per_bit"]), 1)

    # concurrent streaming and same-session single-device reference
    single512 = _find(p1, size_mib=512)
    if single512:
        macros["GpuRThreeSingleFiveOneTwoPj"] = _fmt(
            _mean_or_none(single512["energy_gross_pj_per_bit"]), 1)
        macros["GpuRThreeSingleFiveOneTwoBw"] = _fmt(
            _mean_or_none(single512["bandwidth_gbs"]), 0)
    single4 = _find(p1, size_mib=4)
    if single4:
        macros["GpuRThreeSingleFourPj"] = _fmt(
            _mean_or_none(single4["energy_gross_pj_per_bit"]), 1)
    conc4 = _find(mg, size_mib=4, device_index=0)
    conc512 = _find(mg, size_mib=512, device_index=0)
    if conc4:
        macros["GpuRThreeConcFourPj"] = _fmt(
            _mean_or_none(conc4["energy_gross_pj_per_bit"]), 1)
    if conc512:
        macros["GpuRThreeConcFiveOneTwoPj"] = _fmt(
            _mean_or_none(conc512["energy_gross_pj_per_bit"]), 1)
        macros["GpuRThreeConcFiveOneTwoBw"] = _fmt(
            _mean_or_none(conc512["bandwidth_gbs"]), 0)

    # auxiliary counters
    tr = aux.get("trapz_over_counter", {})
    if tr.get("median") is not None:
        macros["GpuRThreeTrapzMedianPct"] = _fmt(100 * tr["median"], 1)
        macros["GpuRThreeTrapzPZeroFivePct"] = _fmt(100 * tr["p05"], 1) if tr.get("p05") is not None else "---"
        macros["GpuRThreeTrapzPNineFivePct"] = _fmt(100 * tr["p95"], 1) if tr.get("p95") is not None else "---"
        macros["GpuRThreeTrapzN"] = str(tr.get("n"))
    pc = aux.get("pcie_counter", {})
    if pc.get("pinned_512_mib_counter_gbs") is not None:
        macros["GpuRThreePcieCounterGb"] = _fmt(pc["pinned_512_mib_counter_gbs"], 1)
        macros["GpuRThreePcieMeasuredGb"] = _fmt(pc["pinned_512_mib_measured_gbs"], 1)
        macros["GpuRThreePcieRatioPct"] = _fmt(
            100 * pc["ratio_counter_over_measured"], 0)
    if pc.get("pearson_r_throughput_vs_bandwidth") is not None:
        macros["GpuRThreePcieCorr"] = _fmt(pc["pearson_r_throughput_vs_bandwidth"], 2)
    idle = aux.get("idle", {})
    if idle.get("mean_min_w") is not None:
        macros["GpuRThreeIdleMinW"] = _fmt(idle["mean_min_w"], 1)
        macros["GpuRThreeIdleMaxW"] = _fmt(idle["mean_max_w"], 1)
    clocks = aux.get("clocks", {})
    m1clk = clocks.get("realmodel", {})
    if m1clk.get("n"):
        macros["GpuRThreeClockMin"] = str(m1clk["sm_clock_min_mhz"])
        macros["GpuRThreeClockMax"] = str(m1clk["sm_clock_max_mhz"])
        macros["GpuRThreeClockMedian"] = _fmt(m1clk["sm_clock_median_mhz"], 0)
        macros["GpuRThreeClockPOneZero"] = str(m1clk["sm_clock_p10_mhz"])
        macros["GpuRThreeClockPNineZero"] = str(m1clk["sm_clock_p90_mhz"])
        if m1clk.get("throttle_nonzero_frac") is not None:
            macros["GpuRThreeThrottlePct"] = _fmt(
                100 * m1clk["throttle_nonzero_frac"], 0)
        macros["GpuRThreeTempMin"] = str(m1clk.get("temp_min_c"))
        macros["GpuRThreeTempMax"] = str(m1clk.get("temp_max_c"))

    # synthetic P3 R3 numbers
    h3 = checks.get("H3_residency", {})
    for policy, tag in (("sync_pageable", "Pg"), ("sync_pinned", "Sync"),
                        ("overlap_pinned", "Ovl")):
        if policy in h3:
            macros[f"GpuRThreeSynth{tag}CapMs"] = _fmt(
                h3[policy]["capacity_limited_mean_ms"], 1)
            macros[f"GpuRThreeSynth{tag}Ratio"] = _fmt(h3[policy]["ratio"], 1)
    resident = _find(p3, sweep="R_C", policy="resident")
    if resident:
        macros["GpuRThreeSynthResidentMs"] = _fmt(_mean_or_none(resident["t_step_ms"]), 2)
        macros["GpuRThreeSynthResidentJ"] = _fmt(_mean_or_none(resident["energy_per_step_j"]), 3)
    rc0 = _find(p3, sweep="R_C", policy="sync_pinned", r_c=0.0)
    if rc0:
        macros["GpuRThreeSynthRcZeroMs"] = _fmt(_mean_or_none(rc0["t_step_ms"]), 1)
        macros["GpuRThreeSynthRcZeroJ"] = _fmt(_mean_or_none(rc0["energy_per_step_j"]), 2)
    add = checks.get("sync_additive", {})
    if add.get("max_rel_err") is not None:
        macros["GpuRThreeSynthAddMaxPct"] = _fmt(100 * add["max_rel_err"], 1)
        macros["GpuRThreeSynthAddMeanPct"] = _fmt(100 * add["mean_rel_err"], 1)
    fc = checks.get("floor_comparison", {})
    if fc:
        macros["GpuRThreeSynthDeltaJ"] = _fmt(fc["movement_increment_j"], 2)
        macros["GpuRThreeSynthFloorMin"] = _fmt(fc["ratio_min"], 0)
        macros["GpuRThreeSynthFloorMax"] = _fmt(fc["ratio_max"], 0)
    osw = checks.get("overlap_residency_sweep", {})
    if osw.get("max_rel_gap_to_ideal") is not None:
        macros["GpuRThreeSynthOvlGapPct"] = _fmt(
            100 * osw["max_rel_gap_to_ideal"], 1)
    orb = checks.get("overlap_rb_sweep", {})
    if orb.get("mid_speedup_min") is not None:
        macros["GpuRThreeSynthOvlMidSuMin"] = _fmt(orb["mid_speedup_min"], 2)
        macros["GpuRThreeSynthOvlMidSuMax"] = _fmt(orb["mid_speedup_max"], 2)
        macros["GpuRThreeSynthOvlMidIdealMin"] = _fmt(orb["mid_ideal_min"], 2)
        macros["GpuRThreeSynthOvlMidIdealMax"] = _fmt(orb["mid_ideal_max"], 2)

    # real-model macros
    res_row = _find(m1, sweep="M1_A", policy="resident", seq_len=512)
    if res_row:
        macros["GpuRThreeRealResidentMs"] = _fmt(_mean_or_none(res_row["t_step_ms"]), 1)
        macros["GpuRThreeRealResidentJ"] = _fmt(_mean_or_none(res_row["energy_per_step_j"]), 2)
    rc0_sync = _find(m1, sweep="M1_A", policy="sync_pinned", seq_len=512, planned_f=0.0)
    if rc0_sync:
        macros["GpuRThreeRealRcZeroSyncMs"] = _fmt(_mean_or_none(rc0_sync["t_step_ms"]), 0)
        macros["GpuRThreeRealRcZeroSyncJ"] = _fmt(_mean_or_none(rc0_sync["energy_per_step_j"]), 2)
        macros["GpuRThreeRealMovedMB"] = f"{rc0_sync['bytes_transferred'] / 1e6:.0f}"
        macros["GpuRThreeRealRcZeroIncPjBit"] = _fmt(
            (rc0_sync["energy_increment_vs_resident_j"] or 0.0)
            / (rc0_sync["bytes_transferred"] * 8.0) * 1e12, 0)
    rc0_ovl = _find(m1, sweep="M1_A", policy="overlap_pinned", seq_len=512, planned_f=0.0)
    if rc0_ovl:
        macros["GpuRThreeRealRcZeroOvlMs"] = _fmt(_mean_or_none(rc0_ovl["t_step_ms"]), 0)
        macros["GpuRThreeRealRcZeroOvlJ"] = _fmt(_mean_or_none(rc0_ovl["energy_per_step_j"]), 2)
    rc0_pg = _find(m1, sweep="M1_A", policy="sync_pageable", seq_len=512, planned_f=0.0)
    if rc0_pg:
        macros["GpuRThreeRealRcZeroPgMs"] = _fmt(_mean_or_none(rc0_pg["t_step_ms"]), 0)
        macros["GpuRThreeRealRcZeroPgJ"] = _fmt(_mean_or_none(rc0_pg["energy_per_step_j"]), 2)
    h1 = checks.get("M1_H1_residency", {})
    for policy, tag in (("sync_pageable", "Pg"), ("sync_pinned", "Sync"),
                        ("overlap_pinned", "Ovl")):
        if policy in h1:
            macros[f"GpuRThreeReal{tag}CapRatio"] = _fmt(h1[policy]["ratio"], 2)
            macros[f"GpuRThreeReal{tag}CapMs"] = _fmt(
                h1[policy]["capacity_limited_mean_ms"], 0)
    h2 = checks.get("M1_H2_additive", {})
    if h2.get("mean_rel_err") is not None:
        macros["GpuRThreeRealAddMeanPct"] = _fmt(100 * h2["mean_rel_err"], 1)
        macros["GpuRThreeRealAddMaxPct"] = _fmt(100 * h2["max_rel_err"], 1)
        macros["GpuRThreeRealAddMaxPinnedPct"] = _fmt(
            100 * h2["max_rel_err_sync_pinned"], 1) if h2.get("max_rel_err_sync_pinned") is not None else "---"
        macros["GpuRThreeRealAddN"] = str(h2["n_points"])
    h3m = checks.get("M1_H3_summary", {})
    if h3m.get("speedup_max") is not None:
        macros["GpuRThreeRealOvlMaxSu"] = _fmt(h3m["speedup_max"], 2)
        macros["GpuRThreeRealOvlMinSu"] = _fmt(h3m["speedup_min"], 2)
        macros["GpuRThreeRealRbMin"] = _fmt(h3m["rb_attained_min"], 2)
        macros["GpuRThreeRealRbMax"] = _fmt(h3m["rb_attained_max"], 2)
        macros["GpuRThreeRealBelowAttainMinPct"] = (
            _fmt(100 * h3m["below_one_attain_min"], 0)
            if h3m.get("below_one_attain_min") is not None else "---")
        macros["GpuRThreeRealBelowAttainMaxPct"] = (
            _fmt(100 * h3m["below_one_attain_max"], 0)
            if h3m.get("below_one_attain_max") is not None else "---")
        macros["GpuRThreeRealBelowGapMaxPct"] = (
            _fmt(h3m["below_one_gap_max_pct"], 1)
            if h3m.get("below_one_gap_max_pct") is not None else "---")
        for key, macro in (("mid_speedup_min", "GpuRThreeRealMidSuMin"),
                           ("mid_speedup_max", "GpuRThreeRealMidSuMax"),
                           ("mid_ideal_min", "GpuRThreeRealMidIdealMin"),
                           ("mid_ideal_max", "GpuRThreeRealMidIdealMax")):
            if h3m.get(key) is not None:
                macros[macro] = _fmt(h3m[key], 2)
    h4 = checks.get("M1_H4_floor", {})
    if h4.get("ratio_min") is not None:
        macros["GpuRThreeRealFloorMin"] = _fmt(h4["ratio_min"], 1)
        macros["GpuRThreeRealFloorMax"] = _fmt(h4["ratio_max"], 0)
        macros["GpuRThreeRealFloorHolds"] = f"{h4['n_holds_dram_hi_floor']}/{h4['n_points']}"
        macros["GpuRThreeRealFloorBelow"] = str(h4.get("n_below_floor", 0))
        macros["GpuRThreeRealFloorPoints"] = str(h4["n_points"])
        macros["GpuRThreeRealFloorPositive"] = str(h4["n_positive_increment"])
        macros["GpuRThreeRealFloorNegative"] = str(h4.get("n_negative_increment", 0))
    acc_row = _find(m1, policy="accelerate_auto")
    if acc_row:
        macros["GpuRThreeRealAccelRc"] = _fmt(acc_row["r_c"], 2)
        macros["GpuRThreeRealAccelLayers"] = str(acc_row["n_resident_layers"])
        macros["GpuRThreeRealAccelMs"] = _fmt(_mean_or_none(acc_row["t_step_ms"]), 0)
        macros["GpuRThreeRealAccelJ"] = _fmt(_mean_or_none(acc_row["energy_per_step_j"]), 1)
    max_diff = max((r.get("logit_max_abs_diff_overall") or 0.0) for r in m1) if m1 else None
    if max_diff is not None:
        macros["GpuRThreeRealLogitMaxDiff"] = _sci(max_diff, 1)
    n_valid = sum(1 for r in m1 if r.get("logit_valid_all"))
    macros["GpuRThreeRealValidPoints"] = f"{n_valid}/{len(m1)}"

    agree = checks.get("r2_vs_r3_synthetic") or {}
    if agree.get("median_rel_diff") is not None:
        macros["GpuRThreeVsRTwoMedPct"] = _fmt(100 * agree["median_rel_diff"], 1)
        macros["GpuRThreeVsRTwoMaxPct"] = _fmt(100 * agree["max_rel_diff"], 1)

    # ---- LaTeX macro file ----
    content = ("% Generated by code/experiments/analyze_gpu_energy_r3.py; do not edit.\n"
               + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n"
                         for k, v in macros.items()))

    # ---- SI Table 6: device and auxiliary counters ----
    rows = []
    for r in p1:
        if r["size_mib"] in (4, 512):
            rows.append(
                f"Stream & {r['size_mib']} & {r['n_windows']} & "
                f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    for r in p1b:
        rows.append(
            f"Stream, {r['dtype']} & {r['size_mib']} & {r['n_windows']} & "
            f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    for r in p2:
        if r["size_mib"] == 512:
            label = "H2D pinned" if r["host_pinned"] else "H2D pageable"
            rows.append(
                f"{label} & {r['size_mib']} & {r['n_windows']} & "
                f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    for r in mg:
        if r["device_index"] == 0 and r["size_mib"] in (4, 512):
            rows.append(
                f"Concurrent, dev 0 & {r['size_mib']} & {r['n_windows']} & "
                f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
                f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    device_table = (
        "% Generated by code/experiments/analyze_gpu_energy_r3.py; do not edit.\n"
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Operation & MiB & $n$ & GB~s$^{-1}$ & Gross pJ/bit & "
        "Idle-subtr.\\ pJ/bit \\\\\n\\midrule\n"
        + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n")

    # ---- SI Table 7: real-model policy grid ----
    sync_lookup = {}
    for r in m1:
        if r["policy"] == "sync_pinned":
            sync_lookup[(r["sweep"], int(r["seq_len"]), r["planned_f"])] = \
                _mean_or_none(r["t_step_ms"])
    prow = []
    for r in m1:
        t = _mean_or_none(r["t_step_ms"])
        sd = r["t_step_ms"]["sd"]
        rb = _mean_or_none(r["r_b"])
        su = None
        ideal = None
        if r["policy"] == "overlap_pinned":
            sm = sync_lookup.get((r["sweep"], int(r["seq_len"]), r["planned_f"]))
            if sm and t:
                su = sm / t
            if rb:
                ideal = 1 + min(rb, 1 / rb)
        floor = "---"
        if r.get("floor_ratio_min") is not None:
            floor = (f"{_fmt(r['floor_ratio_min'], 0)}--"
                     f"{_fmt(r['floor_ratio_max'], 0)}")
        diff = r.get("logit_max_abs_diff_overall")
        diff_txt = _sci(diff, 1) if diff is not None else "---"
        sweep_tex = "M1-A" if r["sweep"] == "M1_A" else "M1-B"
        pol = {"sync_pageable": "sync, pageable",
               "sync_pinned": "sync, pinned",
               "overlap_pinned": "overlap, pinned",
               "resident": "resident",
               "accelerate_auto": "accelerate auto"}.get(r["policy"], r["policy"])
        prow.append(
            f"{sweep_tex} & {pol} & {int(r['seq_len'])} & "
            f"{_fmt(r['r_c'], 2)} & {_fmt(rb, 2) if rb is not None else '---'} & "
            f"{_fmt(t, 1)}$\\pm${_fmt(sd, 1)} & "
            f"{_fmt(su, 2) if su else '---'} & "
            f"{_fmt(ideal, 2) if ideal else '---'} & "
            f"{_fmt(_mean_or_none(r['energy_per_step_j']), 2)} & "
            f"{floor} & ${diff_txt}$ \\\\")
    model_table = (
        "% Generated by code/experiments/analyze_gpu_energy_r3.py; do not edit.\n"
        "\\begin{tabular}{llrrrrrrrrr}\n\\toprule\n"
        "Sweep & Policy & $L$ & $R_C$ & $R_B$ & $T$ (ms) & speed-up & ideal & "
        "$E$ (J) & floor $\\times$ & max $|\\Delta|$ \\\\\n\\midrule\n"
        + "\n".join(prow) +
        "\n\\bottomrule\n\\end{tabular}\n")

    # ---- SI Table 8: coordinate transfer ----
    ct = checks["coordinate_transfer"]
    r2c = ct.get("r2_t4_synthetic") or {}
    r3c = ct["r3_t4_synthetic"]
    m1c = ct["r3_t4_real"]

    def _pct(x):
        return _fmt(100 * x, 1) if x is not None else "---"

    def _range(lo, hi, digits=1):
        if lo is None or hi is None:
            return "---"
        if lo < 10:
            return f"{_fmt(lo, 1)}--{_fmt(hi, 0)}"
        return f"{_fmt(lo, digits)}--{_fmt(hi, digits)}"

    def _pair(mean_v, max_v):
        if mean_v is None and max_v is None:
            return "---"
        return f"{_pct(mean_v)}/{_pct(max_v)}"

    trow = []
    if r2c:
        trow.append(
            "T4 synthetic, R2 (2 sessions) & "
            f"{r2c.get('additive_n')} & {_pair(r2c.get('additive_mean'), r2c.get('additive_max'))} & "
            f"{_pct(1 - r2c['overlap_max_gap']) if r2c.get('overlap_max_gap') is not None else '---'} & "
            f"{_range(r2c.get('floor_ratio_min'), r2c.get('floor_ratio_max'), 0)} \\\\")
    trow.append(
        "T4 synthetic, R3 (1 session) & "
        f"{r3c.get('additive_n')} & {_pair(r3c.get('additive_mean'), r3c.get('additive_max'))} & "
        f"{_pct(1 - r3c['overlap_max_gap']) if r3c.get('overlap_max_gap') is not None else '---'} & "
        f"{_range(r3c.get('floor_ratio_min'), r3c.get('floor_ratio_max'), 0)} \\\\")
    below_att = (f"{_pct(m1c['overlap_below_one_attain_min'])}--"
                 f"{_pct(m1c['overlap_below_one_attain_max'])}"
                 if m1c.get("overlap_below_one_attain_min") is not None else "---")
    trow.append(
        "T4 OPT-350M, R3 (1 session) & "
        f"{m1c.get('additive_n')} & {_pair(m1c.get('additive_mean'), m1c.get('additive_max'))} & "
        f"{below_att} & "
        f"{_range(m1c.get('floor_ratio_min'), m1c.get('floor_ratio_max'), 0)} \\\\")
    trow.append("HBM2 (Tesla P100) & --- & --- & --- & --- \\\\")
    transfer_table = (
        "% Generated by code/experiments/analyze_gpu_energy_r3.py; do not edit.\n"
        "\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Workload / device & pts & Add.\\ mean/max (\\%) & "
        "Ovl.\\ att.\\ (\\%) & Floor ratio $(\\times)$ \\\\\n\\midrule\n"
        + "\n".join(trow) +
        "\n\\bottomrule\n\\end{tabular}\n")
    return content, device_table, model_table, transfer_table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=R3_RESULTS)
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    ap.add_argument("--device-table", type=Path, default=DEFAULT_DEVICE_TABLE)
    ap.add_argument("--model-table", type=Path, default=DEFAULT_MODEL_TABLE)
    ap.add_argument("--transfer-table", type=Path, default=DEFAULT_TRANSFER_TABLE)
    args = ap.parse_args()

    records: list[dict] = []
    info = None
    for tag in R3_SESSIONS:
        rec_path = args.results / f"records_{tag}.jsonl"
        info_path = args.results / f"run_info_{tag}.json"
        if not rec_path.exists():
            continue
        records += load_jsonl(rec_path)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        break
    if info is None:
        raise SystemExit("no Round-3 records found")
    summary = analyze_r3(records, info)
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    tex, device_table, model_table, transfer_table = latex_outputs(summary)
    args.tex.write_text(tex, encoding="utf-8")
    args.device_table.write_text(device_table, encoding="utf-8")
    args.model_table.write_text(model_table, encoding="utf-8")
    args.transfer_table.write_text(transfer_table, encoding="utf-8")
    print(f"wrote {args.results / 'summary.json'}")
    print(f"wrote {args.tex}")
    print(f"wrote {args.device_table}")
    print(f"wrote {args.model_table}")
    print(f"wrote {args.transfer_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
