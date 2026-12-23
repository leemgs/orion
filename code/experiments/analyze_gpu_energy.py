#!/usr/bin/env python3
"""Analyze the preregistered GPU energy / policy probe (NVML, Tesla T4).

Reads the raw per-window records committed under ``code/results/gpu_energy/``
(``records_session1.jsonl``, ``records_session2.jsonl`` and the two
``run_info_session*.json`` files), computes all summaries with 95 % percentile
bootstrap intervals, evaluates the preregistered hypotheses H1-H5
descriptively, and writes

  * ``code/results/gpu_energy/summary.json``
  * ``paper/generated_gpu_energy.tex``             (macros quoted in the text)
  * ``paper/generated_gpu_energy_table.tex``        (Supplementary Table 4 body)
  * ``paper/generated_gpu_energy_policy_table.tex`` (Supplementary Table 5 body)

Nothing here measures anything; every number comes from the committed raw
records. The bootstrap seed and resample count are fixed constants.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "code/results/gpu_energy"
DEFAULT_TEX = ROOT / "paper/generated_gpu_energy.tex"
DEFAULT_TABLE = ROOT / "paper/generated_gpu_energy_table.tex"
DEFAULT_POLICY_TABLE = ROOT / "paper/generated_gpu_energy_policy_table.tex"
TIERS = ROOT / "code/results/hardware_context/hardware_tiers.json"

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 10000
# (file key, session tag written by the probe)
SESSIONS = (("session1", "s1"), ("session2", "s2"))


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


def load_session(results_dir: Path, file_key: str):
    rec_path = results_dir / f"records_{file_key}.jsonl"
    info_path = results_dir / f"run_info_{file_key}.json"
    records = []
    for line in rec_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return records, info


def idle_power_w(info: dict) -> float | None:
    vals = [b.get("power_mean_w") for b in info.get("idle_baseline", [])]
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def _add_energy_metrics(rec: dict, idle_w: float | None) -> dict:
    """Derive per-window bandwidth / energy-per-bit / idle-subtracted values."""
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
    if rec.get("experiment") == "layered" and e is not None:
        steps = rec.get("steps_per_window") or 1
        e_step = e / steps
        out["energy_per_step_j_calc"] = e_step
        t_step = rec["t_window_s"] / steps if rec.get("t_window_s") else None
        if idle_w is not None and t_step:
            out["energy_step_incremental_j"] = max(0.0, e_step - idle_w * t_step)
        bt = rec.get("bytes_transferred")
        if bt:
            out["energy_per_byte_gross_pj"] = e_step / bt * 1e12
            if idle_w is not None and t_step:
                out["energy_per_byte_incremental_pj"] = max(
                    0.0, e_step - idle_w * t_step) / bt * 1e12
    return out


def analyze(records: list[dict], infos: dict[str, dict]) -> dict:
    """Compute the full summary from raw records."""
    idle = {s: idle_power_w(infos[s]) for s in infos}
    tag_to_key = {tag: key for key, tag in SESSIONS}
    enriched = []
    for r in records:
        key = tag_to_key.get(r.get("session"), r.get("session"))
        enriched.append(_add_energy_metrics(r, idle.get(key)))

    summary: dict = {
        "provenance": {
            "source": "code/results/gpu_energy/records_session*.jsonl",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "sessions": {},
        },
        "p1_stream": [],
        "p2_h2d": [],
        "p3_layered": [],
    }
    for key, _tag in SESSIONS:
        info = infos[key]
        summary["provenance"]["sessions"][key] = {
            "device": info.get("device_name"),
            "driver": info.get("nvml_driver_version"),
            "script_sha256": info.get("script_sha256"),
            "started_utc": info.get("started_utc"),
            "finished_utc": info.get("finished_utc"),
            "idle_power_w": idle.get(key),
            "idle_baseline": info.get("idle_baseline"),
            "power_limit_w": info.get("power_limit_w"),
            "l2_cache_size_bytes": info.get("l2_cache_size_bytes"),
            "memory_total_bytes": info.get("memory_total_bytes"),
            "torch": info.get("torch"),
            "torch_cuda": info.get("torch_cuda"),
            "python": info.get("python"),
            "n_records": info.get("n_records"),
        }

    # ---- P1: streaming reads ------------------------------------------
    for mib in sorted({r["size_mib"] for r in enriched
                       if r["experiment"] == "stream"}):
        rows = [r for r in enriched
                if r["experiment"] == "stream" and r["size_mib"] == mib]
        per_session = {}
        for key, tag in SESSIONS:
            sub = [r for r in rows if r.get("session") == tag]
            if sub:
                per_session[key] = _stats(
                    [r["bandwidth_bytes_per_s"] / 1e9 for r in sub])
        summary["p1_stream"].append({
            "size_mib": mib,
            "bytes": rows[0]["size_bytes"],
            "n_windows": len(rows),
            "sessions": sorted({r.get("session") for r in rows}),
            "bandwidth_gbs": _stats(
                [r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
            "energy_gross_pj_per_bit": _stats(
                [r["energy_gross_pj_per_bit"] for r in rows]),
            "energy_incremental_pj_per_bit": _stats(
                [r.get("energy_incremental_pj_per_bit") for r in rows]),
            "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
            "per_session_bandwidth_gbs": per_session,
        })

    # ---- P2: host->device copies --------------------------------------
    for pinned in (True, False):
        for mib in sorted({r["size_mib"] for r in enriched
                           if r["experiment"] == "h2d"
                           and r["host_pinned"] == pinned}):
            rows = [r for r in enriched if r["experiment"] == "h2d"
                    and r["host_pinned"] == pinned and r["size_mib"] == mib]
            summary["p2_h2d"].append({
                "host_pinned": pinned,
                "policy": "h2d_pinned" if pinned else "h2d_pageable",
                "size_mib": mib,
                "bytes": rows[0]["size_bytes"],
                "n_windows": len(rows),
                "sessions": sorted({r.get("session") for r in rows}),
                "bandwidth_gbs": _stats(
                    [r["bandwidth_bytes_per_s"] / 1e9 for r in rows]),
                "energy_gross_pj_per_bit": _stats(
                    [r["energy_gross_pj_per_bit"] for r in rows]),
                "energy_incremental_pj_per_bit": _stats(
                    [r.get("energy_incremental_pj_per_bit") for r in rows]),
                "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
            })

    # ---- P3: layered probe across (R_C, R_B) --------------------------
    keys = sorted({(r["sweep"], r["policy"], r.get("n_offloaded_layers"),
                    r.get("comp_repeats"))
                   for r in enriched if r["experiment"] == "layered"},
                  key=lambda k: (k[0], k[1], k[2] or 0, k[3] or 0))
    for sweep, policy, n_off, comp_rep in keys:
        rows = [r for r in enriched if r["experiment"] == "layered"
                and r["sweep"] == sweep and r["policy"] == policy
                and r.get("n_offloaded_layers") == n_off
                and r.get("comp_repeats") == comp_rep]
        r_c = rows[0]["r_c"]
        per_session = {}
        for key, tag in SESSIONS:
            sub = [r for r in rows if r.get("session") == tag]
            if sub:
                per_session[key] = {
                    "n_windows": len(sub),
                    "t_step_ms": _stats([r["t_step_s"] * 1e3 for r in sub]),
                    "energy_per_step_j": _stats(
                        [r["energy_per_step_j_calc"] for r in sub]),
                }
        r_bs = [r.get("r_b") for r in rows if r.get("r_b") is not None]
        labels = {}
        for r in rows:
            labels[r.get("label", "?")] = labels.get(r.get("label", "?"), 0) + 1
        summary["p3_layered"].append({
            "sweep": sweep, "policy": policy, "r_c": r_c,
            "planned_r_c": rows[0].get("planned_r_c"),
            "n_resident_layers": rows[0].get("n_resident_layers"),
            "n_offloaded_layers": n_off,
            "comp_repeats": comp_rep,
            "bytes_transferred": rows[0].get("bytes_transferred"),
            "n_windows": len(rows),
            "sessions": sorted({r.get("session") for r in rows}),
            "steps_per_window_mean": statistics.mean(
                r["steps_per_window"] for r in rows),
            "t_step_ms": _stats([r["t_step_s"] * 1e3 for r in rows]),
            "t_comp_iso_ms": _stats(
                [r["t_comp_iso_s"] * 1e3 for r in rows
                 if r.get("t_comp_iso_s") is not None]),
            "t_transfer_iso_ms": _stats(
                [r["t_transfer_iso_s"] * 1e3 for r in rows
                 if r.get("t_transfer_iso_s") is not None]),
            "r_b": _stats(r_bs),
            "label_counts": labels,
            "energy_per_step_j": _stats(
                [r["energy_per_step_j_calc"] for r in rows]),
            "energy_step_incremental_j": _stats(
                [r.get("energy_step_incremental_j") for r in rows]),
            "energy_per_byte_gross_pj": _stats(
                [r.get("energy_per_byte_gross_pj") for r in rows]),
            "energy_per_byte_incremental_pj": _stats(
                [r.get("energy_per_byte_incremental_pj") for r in rows]),
            "power_mean_w": _stats([r["power_mean_w"] for r in rows]),
            "per_session": per_session,
        })
    summary["checks"] = evaluate_hypotheses(summary)
    return summary


def _mean_or_none(stat: dict | None):
    if not stat or stat.get("mean") is None:
        return None
    return stat["mean"]


def evaluate_hypotheses(summary: dict) -> dict:
    """Descriptive evaluation of the preregistered hypotheses H1-H5."""
    checks: dict = {}

    p1 = {row["size_mib"]: row for row in summary["p1_stream"]}
    if 4 in p1 and 512 in p1:
        bw4 = _mean_or_none(p1[4]["bandwidth_gbs"])
        bw512 = _mean_or_none(p1[512]["bandwidth_gbs"])
        e4 = _mean_or_none(p1[4]["energy_incremental_pj_per_bit"])
        e512 = _mean_or_none(p1[512]["energy_incremental_pj_per_bit"])
        checks["H1_l2_vs_device_streaming"] = {
            "l2_size_mib": 4, "device_size_mib": 512,
            "bandwidth_l2_gbs": bw4, "bandwidth_device_gbs": bw512,
            "bandwidth_l2_gt_device": bool(bw4 and bw512 and bw4 > bw512),
            "energy_inc_l2_pj_bit": e4,
            "energy_inc_device_pj_bit": e512,
            "energy_inc_l2_lt_device": bool(
                e4 is not None and e512 is not None and e4 < e512),
        }

    p2 = {(row["host_pinned"], row["size_mib"]): row
          for row in summary["p2_h2d"]}
    if (True, 512) in p2:
        row = p2[(True, 512)]
        checks["H2_h2d_energy_per_bit"] = {
            "pinned_512mib_gross_pj_bit": _mean_or_none(
                row["energy_gross_pj_per_bit"]),
            "pinned_512mib_incremental_pj_bit": _mean_or_none(
                row["energy_incremental_pj_per_bit"]),
            "pinned_512mib_bandwidth_gbs": _mean_or_none(
                row["bandwidth_gbs"]),
            "pageable_512mib_gross_pj_bit": (
                _mean_or_none(p2[(False, 512)]["energy_gross_pj_per_bit"])
                if (False, 512) in p2 else None),
            "positive": bool(
                (_mean_or_none(row["energy_gross_pj_per_bit"]) or 0) > 0),
        }

    # P3: residency direction (H3), overlap (H4), energy trend (H5)
    p3 = summary["p3_layered"]
    rc_rows = [r for r in p3 if r["sweep"] == "R_C"]
    resident = next((r for r in rc_rows if r["policy"] == "resident"), None)
    h3: dict = {}
    if resident:
        res_ms = _mean_or_none(resident["t_step_ms"])
        for policy in ("sync_pageable", "sync_pinned", "overlap_pinned"):
            cap = [r for r in rc_rows if r["policy"] == policy
                   and r["r_c"] < 0.5]
            if cap and res_ms:
                cap_mean = statistics.mean(
                    _mean_or_none(r["t_step_ms"]) for r in cap)
                h3[policy] = {
                    "resident_ms": res_ms,
                    "capacity_limited_mean_ms": cap_mean,
                    "ratio": cap_mean / res_ms,
                    "direction_holds": cap_mean > res_ms,
                }
    checks["H3_residency"] = h3

    # Sync additive prediction: measured sync T_step vs isolated T_comp+T_transfer
    add_errs = []
    for r in rc_rows:
        if r["policy"] in ("sync_pageable", "sync_pinned"):
            tc = _mean_or_none(r["t_comp_iso_ms"])
            tx = _mean_or_none(r["t_transfer_iso_ms"])
            ts = _mean_or_none(r["t_step_ms"])
            if tc and tx and ts:
                add_errs.append(abs(ts - (tc + tx)) / (tc + tx))
    checks["sync_additive"] = {
        "max_rel_err": max(add_errs) if add_errs else None,
        "n_points": len(add_errs),
    }

    # H4 overlap: compare sync_pinned vs overlap_pinned at the same point
    h4 = []
    by_point: dict = {}
    for r in p3:
        by_point.setdefault(
            (r["sweep"], r["r_c"], r["comp_repeats"]), {})[r["policy"]] = r
    for key, pols in sorted(by_point.items(),
                            key=lambda kv: (kv[0][0], kv[0][1] or 0,
                                            kv[0][2] or 0)):
        if "sync_pinned" in pols and "overlap_pinned" in pols:
            s_ms = _mean_or_none(pols["sync_pinned"]["t_step_ms"])
            o_ms = _mean_or_none(pols["overlap_pinned"]["t_step_ms"])
            rb = _mean_or_none(pols["overlap_pinned"]["r_b"]) or \
                _mean_or_none(pols["sync_pinned"]["r_b"])
            if s_ms and o_ms:
                ideal = (1 + min(rb, 1 / rb)) if rb and rb > 0 else None
                entry = {
                    "sweep": key[0], "r_c": key[1], "comp_repeats": key[2],
                    "r_b": rb,
                    "sync_pinned_ms": s_ms, "overlap_pinned_ms": o_ms,
                    "speedup": s_ms / o_ms,
                    "ideal_overlap_speedup": ideal,
                }
                for skey, _stag in SESSIONS:
                    ps = pols["sync_pinned"]["per_session"].get(skey)
                    po = pols["overlap_pinned"]["per_session"].get(skey)
                    entry[f"{skey}_speedup"] = (
                        ps["t_step_ms"]["mean"] / po["t_step_ms"]["mean"]
                        if ps and po and po["t_step_ms"]["mean"] else None)
                h4.append(entry)
    checks["H4_overlap"] = h4

    rc_h4 = [h for h in h4 if h["sweep"] == "R_C"]
    rb_h4 = [h for h in h4 if h["sweep"] == "R_B"]
    checks["overlap_residency_sweep"] = {
        "n_points": len(rc_h4),
        "max_rel_gap_to_ideal": (
            max(abs(h["speedup"] - h["ideal_overlap_speedup"])
                / h["ideal_overlap_speedup"] for h in rc_h4)
            if rc_h4 else None),
        "speedup_min": min(h["speedup"] for h in rc_h4) if rc_h4 else None,
        "speedup_max": max(h["speedup"] for h in rc_h4) if rc_h4 else None,
    }
    mid = [h for h in rb_h4 if 0.5 <= h["r_b"] <= 2.0]
    checks["overlap_rb_sweep"] = {
        "n_points": len(rb_h4),
        "mid_speedup_min": min(h["speedup"] for h in mid) if mid else None,
        "mid_speedup_max": max(h["speedup"] for h in mid) if mid else None,
        "mid_ideal_min": min(h["ideal_overlap_speedup"] for h in mid)
        if mid else None,
        "mid_ideal_max": max(h["ideal_overlap_speedup"] for h in mid)
        if mid else None,
        "peak_speedup": max(h["speedup"] for h in rb_h4) if rb_h4 else None,
        "peak_r_b": (max(rb_h4, key=lambda h: h["speedup"])["r_b"]
                     if rb_h4 else None),
    }

    # Session-to-session agreement of point-mean step latency
    diffs = []
    for row in p3:
        s1 = row["per_session"].get("session1")
        s2 = row["per_session"].get("session2")
        if s1 and s2:
            a, b = s1["t_step_ms"]["mean"], s2["t_step_ms"]["mean"]
            diffs.append(abs(a - b) / (0.5 * (a + b)))
    checks["session_agreement"] = {
        "n_points": len(diffs),
        "max_rel_diff_t_step": max(diffs) if diffs else None,
        "median_rel_diff_t_step": statistics.median(diffs) if diffs else None,
    }

    # H5 energy: step energy and energy per byte vs R_C (sync_pinned sweep)
    h5 = []
    for r in rc_rows:
        e_step = _mean_or_none(r["energy_per_step_j"])
        e_byte = _mean_or_none(r["energy_per_byte_gross_pj"])
        h5.append({
            "policy": r["policy"], "r_c": r["r_c"],
            "energy_per_step_j": e_step,
            "energy_per_byte_gross_pj": e_byte,
            "energy_per_byte_incremental_pj": _mean_or_none(
                r["energy_per_byte_incremental_pj"]),
        })
    checks["H5_energy"] = h5

    # Floor comparison using the committed literature constants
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
            def _floor(e):
                return bt * 8.0 * e * 1e-12
            checks["floor_comparison"] = {
                "bytes_transferred": bt,
                "step_energy_rc0_sync_pinned_j": _mean_or_none(
                    rc0["energy_per_step_j"]),
                "resident_step_energy_j": _mean_or_none(
                    resident["energy_per_step_j"]),
                "movement_increment_j": delta,
                "floor_hbm2_j": _floor(hbm2),
                "floor_dram_lo_j": _floor(dram_lo),
                "floor_dram_hi_j": _floor(dram_hi),
                "ratio_min": delta / _floor(dram_hi),
                "ratio_max": delta / _floor(hbm2),
            }
    return checks


def _fmt(x, digits=2):
    if x is None:
        return "---"
    return f"{x:.{digits}f}"


def _find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def latex_outputs(summary: dict) -> tuple[str, str, str]:
    """Macros for the main text, the energy table and the policy table."""
    p1 = summary["p1_stream"]
    p2 = summary["p2_h2d"]
    p3 = summary["p3_layered"]
    sessions = summary["provenance"]["sessions"]
    s_names = list(sessions)
    idle_all = []
    for s in s_names:
        for b in sessions[s].get("idle_baseline", []):
            if b.get("power_mean_w") is not None:
                idle_all.append(b["power_mean_w"])
    macros: dict[str, str] = {}

    if idle_all:
        macros["GpuIdleMinW"] = f"{min(idle_all):.1f}"
        macros["GpuIdleMaxW"] = f"{max(idle_all):.1f}"
    macros["GpuNumSessions"] = str(len(s_names))
    macros["GpuWindowsPerPoint"] = str(max(
        (r["n_windows"] // max(len(r["sessions"]), 1) for r in p3),
        default=0))
    macros["GpuPooledWindows"] = str(max((r["n_windows"] for r in p3),
                                         default=0))

    # P1
    row4 = _find(p1, size_mib=4)
    row512 = _find(p1, size_mib=512)
    if row4:
        macros["GpuStreamLTwoBw"] = _fmt(_mean_or_none(row4["bandwidth_gbs"]), 0)
        macros["GpuStreamLTwoPj"] = _fmt(
            _mean_or_none(row4["energy_gross_pj_per_bit"]), 1)
        macros["GpuStreamLTwoIncPj"] = _fmt(
            _mean_or_none(row4["energy_incremental_pj_per_bit"]), 1)
    if row512:
        macros["GpuStreamDrBw"] = _fmt(_mean_or_none(row512["bandwidth_gbs"]), 0)
        macros["GpuStreamDrPj"] = _fmt(
            _mean_or_none(row512["energy_gross_pj_per_bit"]), 1)
        macros["GpuStreamDrIncPj"] = _fmt(
            _mean_or_none(row512["energy_incremental_pj_per_bit"]), 1)
    # P2
    p2p = _find(p2, host_pinned=True, size_mib=512)
    p2pg = _find(p2, host_pinned=False, size_mib=512)
    if p2p:
        macros["GpuHTwoDPinnedBw"] = _fmt(_mean_or_none(p2p["bandwidth_gbs"]), 1)
        macros["GpuHTwoDPinnedPj"] = _fmt(
            _mean_or_none(p2p["energy_gross_pj_per_bit"]), 0)
        macros["GpuHTwoDPinnedIncPj"] = _fmt(
            _mean_or_none(p2p["energy_incremental_pj_per_bit"]), 0)
    if p2pg:
        macros["GpuHTwoDPageableBw"] = _fmt(
            _mean_or_none(p2pg["bandwidth_gbs"]), 1)
        macros["GpuHTwoDPageablePj"] = _fmt(
            _mean_or_none(p2pg["energy_gross_pj_per_bit"]), 0)
        macros["GpuHTwoDPageableIncPj"] = _fmt(
            _mean_or_none(p2pg["energy_incremental_pj_per_bit"]), 0)

    # P3: per-policy residency ratio and energy numbers
    h3 = summary["checks"].get("H3_residency", {})
    for policy, tag in (("sync_pageable", "Pg"), ("sync_pinned", "Sync"),
                        ("overlap_pinned", "Ovl")):
        if policy in h3:
            macros[f"Gpu{tag}CapMs"] = _fmt(
                h3[policy]["capacity_limited_mean_ms"], 1)
            macros[f"Gpu{tag}Ratio"] = _fmt(h3[policy]["ratio"], 1)
    resident = _find(p3, sweep="R_C", policy="resident")
    if resident:
        macros["GpuFullResidentMs"] = _fmt(_mean_or_none(resident["t_step_ms"]), 2)
        macros["GpuResidentJ"] = _fmt(
            _mean_or_none(resident["energy_per_step_j"]), 3)
    cap0_sync = _find(p3, sweep="R_C", policy="sync_pinned", r_c=0.0)
    if cap0_sync:
        macros["GpuRcZeroSyncMs"] = _fmt(
            _mean_or_none(cap0_sync["t_step_ms"]), 1)
        macros["GpuRcZeroSyncJ"] = _fmt(
            _mean_or_none(cap0_sync["energy_per_step_j"]), 2)
        macros["GpuRcZeroPjBit"] = _fmt(
            _mean_or_none(cap0_sync["energy_per_byte_gross_pj"]) / 8.0, 0)
        macros["GpuRcZeroIncPjBit"] = _fmt(
            _mean_or_none(cap0_sync["energy_per_byte_incremental_pj"]) / 8.0, 0)
        macros["GpuRcZeroMB"] = f"{cap0_sync['bytes_transferred'] / 1e6:.0f}"
        macros["GpuRcZeroPw"] = _fmt(
            _mean_or_none(cap0_sync["power_mean_w"]), 1)
    cap0_ovl = _find(p3, sweep="R_C", policy="overlap_pinned", r_c=0.0)
    if cap0_ovl:
        macros["GpuRcZeroOvlMs"] = _fmt(_mean_or_none(cap0_ovl["t_step_ms"]), 1)
        macros["GpuRcZeroOvlJ"] = _fmt(
            _mean_or_none(cap0_ovl["energy_per_step_j"]), 2)
    cap0_pg = _find(p3, sweep="R_C", policy="sync_pageable", r_c=0.0)
    if cap0_pg:
        macros["GpuRcZeroPgMs"] = _fmt(_mean_or_none(cap0_pg["t_step_ms"]), 1)
        macros["GpuRcZeroPgJ"] = _fmt(
            _mean_or_none(cap0_pg["energy_per_step_j"]), 2)
    if cap0_pg and cap0_sync:
        macros["GpuPageableVsOvl"] = _fmt(
            _mean_or_none(cap0_pg["t_step_ms"]) /
            _mean_or_none(cap0_ovl["t_step_ms"]) if cap0_ovl else
            _mean_or_none(cap0_pg["t_step_ms"]) /
            _mean_or_none(cap0_sync["t_step_ms"]), 1)

    # session-to-session agreement at R_C = 0 (sync_pinned)
    if cap0_sync:
        for key, _tag in SESSIONS:
            ps = cap0_sync["per_session"].get(key)
            if ps:
                macros[f"GpuRcZero{'SOne' if key=='session1' else 'STwo'}Ms"] = _fmt(
                    ps["t_step_ms"]["mean"], 1)

    # overlap results
    sw = summary["checks"].get("overlap_residency_sweep", {})
    if sw.get("speedup_min") is not None:
        macros["GpuOvlRcMin"] = _fmt(sw["speedup_min"], 2)
        macros["GpuOvlRcMax"] = _fmt(sw["speedup_max"], 2)
        macros["GpuOvlIdealErrMaxPct"] = _fmt(
            100 * sw["max_rel_gap_to_ideal"], 1)
    rbs = summary["checks"].get("overlap_rb_sweep", {})
    if rbs.get("mid_speedup_min") is not None:
        macros["GpuOvlRbMidMin"] = _fmt(rbs["mid_speedup_min"], 2)
        macros["GpuOvlRbMidMax"] = _fmt(rbs["mid_speedup_max"], 2)
        macros["GpuOvlRbIdealMin"] = _fmt(rbs["mid_ideal_min"], 2)
        macros["GpuOvlRbIdealMax"] = _fmt(rbs["mid_ideal_max"], 2)
        macros["GpuOvlRbPeak"] = _fmt(rbs["peak_speedup"], 2)
        macros["GpuOvlRbPeakR"] = _fmt(rbs["peak_r_b"], 1)

    add = summary["checks"].get("sync_additive", {})
    if add.get("max_rel_err") is not None:
        macros["GpuSyncAddErrMaxPct"] = _fmt(100 * add["max_rel_err"], 1)
    agree = summary["checks"].get("session_agreement", {})
    if agree.get("max_rel_diff_t_step") is not None:
        macros["GpuSessionDiffMaxPct"] = _fmt(
            100 * agree["max_rel_diff_t_step"], 0)
        macros["GpuSessionDiffMedPct"] = _fmt(
            100 * agree["median_rel_diff_t_step"], 1)

    fc = summary["checks"].get("floor_comparison", {})
    if fc:
        macros["GpuRcZeroDeltaJ"] = _fmt(fc["movement_increment_j"], 2)
        macros["GpuFloorHbmJ"] = _fmt(fc["floor_hbm2_j"], 3)
        macros["GpuFloorDramLoJ"] = _fmt(fc["floor_dram_lo_j"], 3)
        macros["GpuFloorDramHiJ"] = _fmt(fc["floor_dram_hi_j"], 3)
        macros["GpuFloorRatioMin"] = _fmt(fc["ratio_min"], 0)
        macros["GpuFloorRatioMax"] = _fmt(fc["ratio_max"], 0)

    content = "% Generated by code/experiments/analyze_gpu_energy.py; do not edit.\n"
    content += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n"
                       for k, v in macros.items())

    # ---- Supplementary Table 4: energy per bit (P1, P2) ---------------
    rows = []
    for r in p1:
        rows.append(
            f"Stream (sum) & {r['size_mib']} & {r['n_windows']} & "
            f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    for r in p2:
        label = "H2D pinned" if r["host_pinned"] else "H2D pageable"
        rows.append(
            f"{label} & {r['size_mib']} & {r['n_windows']} & "
            f"{_fmt(_mean_or_none(r['bandwidth_gbs']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_gross_pj_per_bit']), 1)} & "
            f"{_fmt(_mean_or_none(r['energy_incremental_pj_per_bit']), 1)} \\\\")
    table = (
        "% Generated by code/experiments/analyze_gpu_energy.py; do not edit.\n"
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Operation & MiB & $n$ & GB~s$^{-1}$ & Gross pJ/bit & "
        "Idle-subtr.\\ pJ/bit \\\\\n\\midrule\n"
        + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n")

    # ---- Supplementary Table 5: layered policy comparison -------------
    def _top_label(policy):
        return {"sync_pageable": "sync, pageable",
                "sync_pinned": "sync, pinned",
                "overlap_pinned": "overlap, pinned",
                "resident": "resident"}[policy]

    res_ms = _mean_or_none(resident["t_step_ms"]) if resident else None
    sync_lookup = {(r["sweep"], r["r_c"], r["comp_repeats"]):
                   _mean_or_none(r["t_step_ms"]) for r in p3
                   if r["policy"] == "sync_pinned"}
    prow = []
    for r in p3:
        t = _mean_or_none(r["t_step_ms"])
        sd = r["t_step_ms"]["sd"]
        ratio = (t / res_ms) if (res_ms and t) else None
        su = None
        ideal = None
        if r["policy"] == "overlap_pinned":
            sm = sync_lookup.get((r["sweep"], r["r_c"], r["comp_repeats"]))
            rb = _mean_or_none(r["r_b"])
            if sm and t:
                su = sm / t
            if rb:
                ideal = 1 + min(rb, 1 / rb)
        rb_txt = _fmt(_mean_or_none(r["r_b"]), 3) if r["r_b"]["n"] else "---"
        sweep_tex = "$R_C$" if r["sweep"] == "R_C" else "$R_B$"
        prow.append(
            f"{sweep_tex} & {_top_label(r['policy'])} & "
            f"{r['r_c']:.3f} & {r['comp_repeats']} & {rb_txt} & "
            f"{_fmt(t, 2)}$\\pm${_fmt(sd, 2)} & "
            f"{_fmt(ratio, 1) if ratio else '---'} & "
            f"{_fmt(su, 2) if su else '---'} & "
            f"{_fmt(ideal, 2) if ideal else '---'} & "
            f"{_fmt(_mean_or_none(r['energy_per_step_j']), 3)} & "
            f"{_fmt(_mean_or_none(r['energy_per_byte_gross_pj']) / 8.0, 0) if r['energy_per_byte_gross_pj']['n'] else '---'} \\\\")
    policy_table = (
        "% Generated by code/experiments/analyze_gpu_energy.py; do not edit.\n"
        "\\begin{tabular}{llrrrrrrrrr}\n\\toprule\n"
        "Sweep & Policy & $R_C$ & reps & $R_B$ & $T$ (ms) & $\\times$res. & "
        "speed-up & ideal & $E$ (J) & $E$ (pJ/bit) \\\\\n\\midrule\n"
        + "\n".join(prow) +
        "\n\\bottomrule\n\\end{tabular}\n")
    return content, table, policy_table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--policy-table", type=Path, default=DEFAULT_POLICY_TABLE)
    args = ap.parse_args()

    records: list[dict] = []
    infos: dict[str, dict] = {}
    for key, _tag in SESSIONS:
        recs, info = load_session(args.results, key)
        records += recs
        infos[key] = info
    summary = analyze(records, infos)
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    tex, table, policy_table = latex_outputs(summary)
    args.tex.write_text(tex, encoding="utf-8")
    args.table.write_text(table, encoding="utf-8")
    args.policy_table.write_text(policy_table, encoding="utf-8")
    print(f"wrote {args.results / 'summary.json'}")
    print(f"wrote {args.tex}")
    print(f"wrote {args.table}")
    print(f"wrote {args.policy_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
