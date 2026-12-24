#!/usr/bin/env python3
"""Analyze the preregistered Round-4 GPU measurements (Tesla T4 x2).

Reads the committed raw per-window records only
(``code/results/gpu_energy_r4/records_r4_t4.jsonl`` and
``run_info_r4_t4.json``) and writes

  * ``code/results/gpu_energy_r4/summary.json``
  * ``paper/generated_gpu_energy_r4.tex``                  (main-text macros)
  * ``paper/generated_gpu_energy_r4_interconnect_table.tex``  (SI: X1)
  * ``paper/generated_gpu_energy_r4_package_table.tex``       (SI: X2)
  * ``paper/generated_gpu_energy_r4_precision_table.tex``     (SI: X3)
  * ``paper/generated_gpu_energy_r4_large_model_table.tex``   (SI: X4)
  * ``paper/generated_gpu_energy_r4_dvfs_table.tex``          (SI: X5)
  * ``paper/generated_gpu_energy_r4_links_table.tex``         (SI: X6 links)
  * ``paper/generated_gpu_energy_r4_map_table.tex``           (SI: X6 map)

Nothing here measures anything; every measured number comes from the committed
raw records. The X6 design map is an analytical projection from the datasheet
constants in ``code/results/hardware_context/hardware_tiers.json`` and the
measured T4 link coefficients; it is labelled as such.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R4_RESULTS = ROOT / "code/results/gpu_energy_r4"
TIERS = ROOT / "code/results/hardware_context/hardware_tiers.json"
DEFAULT_TEX = ROOT / "paper/generated_gpu_energy_r4.tex"
DEFAULT_INTERCONNECT_TABLE = ROOT / "paper/generated_gpu_energy_r4_interconnect_table.tex"
DEFAULT_PACKAGE_TABLE = ROOT / "paper/generated_gpu_energy_r4_package_table.tex"
DEFAULT_PRECISION_TABLE = ROOT / "paper/generated_gpu_energy_r4_precision_table.tex"
DEFAULT_LARGE_MODEL_TABLE = ROOT / "paper/generated_gpu_energy_r4_large_model_table.tex"
DEFAULT_DVFS_TABLE = ROOT / "paper/generated_gpu_energy_r4_dvfs_table.tex"
DEFAULT_LINKS_TABLE = ROOT / "paper/generated_gpu_energy_r4_links_table.tex"
DEFAULT_MAP_TABLE = ROOT / "paper/generated_gpu_energy_r4_map_table.tex"

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 10000
R4_SESSIONS = ("r4_t4",)

# Datasheet-only constants used for the X6 projection (never reported as
# measurements). Each carries its source.
DATASHEET_LINKS = [
    # id, label, bandwidth_gbs (unidirectional), class, source
    {"id": "hbm3_h100", "label": "HBM3 (H100 SXM, 80 GB)", "bandwidth_gbs": 3350.0,
     "class": "on-package HBM3", "source": "NVIDIA H100 datasheet"},
    {"id": "hbm3e_h200", "label": "HBM3e (H200 SXM, 141 GB)", "bandwidth_gbs": 4800.0,
     "class": "on-package HBM3e", "source": "NVIDIA H200 datasheet"},
    {"id": "hbm3_mi300x", "label": "HBM3 (MI300X, 192 GB)", "bandwidth_gbs": 5300.0,
     "class": "on-package HBM3", "source": "AMD MI300X datasheet"},
    {"id": "nvlink_h100", "label": "NVLink 4 (H100, per GPU)", "bandwidth_gbs": 900.0,
     "class": "package-to-package NVLink", "source": "NVIDIA H100 datasheet"},
    {"id": "pcie5_x16", "label": "PCIe Gen5 x16 (unidirectional)", "bandwidth_gbs": 63.0,
     "class": "host/slot PCIe", "source": "PCIe 5.0 x16 specification (32 GT/s x 16 lanes)"},
    {"id": "pcie4_x16", "label": "PCIe Gen4 x16 (unidirectional)", "bandwidth_gbs": 32.0,
     "class": "host/slot PCIe", "source": "PCIe 4.0 x16 specification (16 GT/s x 16 lanes)"},
    {"id": "lpddr5_orin", "label": "LPDDR5 (Jetson AGX Orin 64 GB)", "bandwidth_gbs": 204.8,
     "class": "edge LPDDR5", "source": "NVIDIA Jetson AGX Orin datasheet"},
]
# Dense FP16 tensor throughput (TFLOPS) for the X6 projection.
DATASHEET_TFLOPS = {
    "tesla_t4": 65.0,
    "h100_sxm": 989.0,
    "h200_sxm": 989.0,
}
# Capacities (GB) for X6.
DATASHEET_CAPACITIES = [
    {"id": "tesla_t4", "label": "T4 16 GB", "capacity_gb": 16.0,
     "device": "NVIDIA Tesla T4 (measured device)", "tflops": 65.0},
    {"id": "h100_sxm", "label": "H100 80 GB", "capacity_gb": 80.0,
     "device": "NVIDIA H100 SXM", "tflops": 989.0},
    {"id": "h200_sxm", "label": "H200 141 GB", "capacity_gb": 141.0,
     "device": "NVIDIA H200 SXM", "tflops": 989.0},
]
X6_MODELS_B = [0.35, 1.3, 7.0, 70.0]
X6_PREFILL_TOKENS = 512

# Energy references from hardware_tiers.json (pJ per bit, 32-bit op pJ)
E_SRAM_PJ_BIT = (0.16, 1.6)
E_HBM2_PJ_BIT = 3.9
E_DRAM_PJ_BIT = (10.0, 20.0)
E_OP_PJ = (0.1, 0.9)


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
        return {"n": 0, "mean": None, "sd": None, "ci_lo": None, "ci_hi": None,
                "min": None, "max": None}
    lo, hi = bootstrap_mean_ci(vals)
    return {
        "n": len(vals),
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "ci_lo": lo, "ci_hi": hi,
        "min": min(vals), "max": max(vals),
    }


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


def idle_power_by_board(info: dict) -> dict[int, float]:
    acc: dict[int, list[float]] = {}
    for entry in info.get("idle_baseline", []):
        idx = entry.get("device_index", 0)
        v = entry.get("power_mean_w")
        if v is not None:
            acc.setdefault(idx, []).append(v)
    return {k: statistics.mean(v) for k, v in acc.items()}


def _group(rows: list[dict], keys: tuple) -> dict:
    groups: dict = {}
    for r in rows:
        k = tuple(r.get(f) for f in keys)
        groups.setdefault(k, []).append(r)
    return groups


def _win_mean(vals) -> float | None:
    v = [x for x in vals if x is not None]
    return statistics.mean(v) if v else None


def enrich(rec: dict) -> dict:
    out = dict(rec)
    t = rec.get("t_window_s")
    bm = rec.get("bytes_moved")
    if t and t > 0 and bm:
        out["bandwidth_gbs"] = bm / t / 1e9
    e = rec.get("energy_counter_j")
    if e is not None and bm:
        out["energy_gross_pj_per_bit"] = e / (bm * 8.0) * 1e12
        be = rec.get("board_energy_counter_j") or []
        out["board_energy_pj_per_bit"] = [
            (x / (bm * 8.0) * 1e12) for x in be]
    if rec.get("clock_samples_mhz"):
        out["sm_clock_win_mean_mhz"] = _win_mean(rec["clock_samples_mhz"])
        out["sm_clock_win_min_mhz"] = min(rec["clock_samples_mhz"])
        out["sm_clock_win_max_mhz"] = max(rec["clock_samples_mhz"])
    if rec.get("temp_samples_c"):
        out["temp_win_mean_c"] = _win_mean(rec["temp_samples_c"])
    if rec.get("throttle_samples"):
        out["throttle_nonzero_win"] = (
            1.0 if any(x != 0 for x in rec["throttle_samples"]) else 0.0)
    if rec.get("t_step_s"):
        out["t_step_ms"] = rec["t_step_s"] * 1e3
    if rec.get("energy_per_step_j") is not None and rec.get("t_step_s"):
        out["power_step_w"] = rec["energy_per_step_j"] / rec["t_step_s"]
    return out


# ---------------------------------------------------------------------------
# block analyses
# ---------------------------------------------------------------------------
def analyze_interconnect(recs: list[dict], idle: dict[int, float]) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "interconnect"
            and not r.get("skipped")]
    out = []
    for (kind, size_mib), sub in sorted(
            _group(rows, ("kind", "size_mib")).items(),
            key=lambda kv: (str(kv[0][0]), kv[0][1])):
        n_boards = max(len(r.get("board_energy_counter_j") or [1]) for r in sub)
        idle_vals = [idle.get(b) for b in range(n_boards) if idle.get(b) is not None]
        idle_w = sum(idle_vals) if idle_vals else None
        for r in sub:
            if r.get("energy_gross_pj_per_bit") is not None and idle_w is not None:
                inc = r["energy_counter_j"] - idle_w * r["t_wall_s"]
                r["energy_inc_pj_per_bit"] = max(0.0, inc) / (r["bytes_moved"] * 8.0) * 1e12
        entry = {"kind": kind, "size_mib": size_mib, "n_windows": len(sub),
                 "boards": sub[0].get("boards"),
                 "traffic": sub[0].get("traffic")}
        for field in ("bandwidth_gbs", "t_per_copy_s", "energy_gross_pj_per_bit",
                      "energy_inc_pj_per_bit", "pcie_rx_mean_kbs",
                      "pcie_tx_mean_kbs", "t_wall_s"):
            entry[field] = _stats([r.get(field) for r in sub])
        # per-board energy per bit
        board_pj = []
        for b in range(n_boards):
            vals = []
            for r in sub:
                be = r.get("board_energy_counter_j") or []
                if b < len(be):
                    vals.append(be[b] / (r["bytes_moved"] * 8.0) * 1e12)
            board_pj.append(_stats(vals))
        entry["board_energy_pj_per_bit"] = board_pj
        out.append(entry)
    return {"rows": out}


def analyze_host_vs_package(recs: list[dict], idle: dict[int, float]) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "host_vs_package"]
    out = []
    for (policy,), sub in _group(rows, ("policy",)).items():
        entry = {"policy": policy, "n_windows": len(sub),
                 "boards": sub[0].get("boards"),
                 "capacity_packages": sub[0].get("capacity_packages"),
                 "single_board_residency": sub[0].get("single_board_residency"),
                 "bytes_transferred": sub[0].get("bytes_transferred"),
                 "r_c": sub[0].get("r_c")}
        for field in ("t_step_ms", "energy_per_step_j", "r_b",
                      "energy_per_transferred_byte_pj", "logit_max_abs_diff",
                      "sm_clock_win_mean_mhz", "temp_win_mean_c"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["t_step_isolated_ms"] = _stats(
            [r.get("t_step_isolated_s") * 1e3 if r.get("t_step_isolated_s") else None
             for r in sub])
        entry["t_transfer_ms"] = _stats(
            [r.get("t_transfer_iso_s") * 1e3 if r.get("t_transfer_iso_s") else None
             for r in sub])
        entry["energy_per_token_j"] = _stats(
            [r.get("energy_per_step_j", 0.0) / 512.0 for r in sub])
        entry["logit_valid_frac"] = (
            sum(1 for r in sub if r.get("logit_valid")) / len(sub))
        # incremental energy versus same-policy board idle
        idle_vals = [idle.get(b) for b in sub[0].get("boards", [0])
                     if idle.get(b) is not None]
        idle_w = sum(idle_vals) if idle_vals else None
        if idle_w is not None:
            entry["energy_step_inc_j"] = _stats(
                [max(0.0, r["energy_per_step_j"] - idle_w * r["t_step_s"])
                 for r in sub])
        out.append(entry)

    def get(pol):
        return next((e for e in out if e["policy"] == pol), None)

    checks = {}
    res, dual = get("resident"), get("dual_gpu_shard")
    hsync, hovl, hpg = (get("host_sync_pinned"), get("host_overlap_pinned"),
                        get("host_sync_pageable"))
    def _t_lat(e):
        v = _mean_or_none(e.get("t_step_isolated_ms"))
        return v if v is not None else _mean_or_none(e["t_step_ms"])

    if res and dual:
        checks["H2_dual_vs_resident"] = {
            "t_ratio_latency": _t_lat(dual) / _t_lat(res),
            "t_ratio_throughput": (_mean_or_none(dual["t_step_ms"])
                                   / _mean_or_none(res["t_step_ms"])),
            "energy_ratio": (_mean_or_none(dual["energy_per_step_j"])
                             / _mean_or_none(res["energy_per_step_j"])),
        }
    if dual and hsync:
        checks["H1_dual_vs_host_sync"] = {
            "t_ratio_latency": _t_lat(dual) / _t_lat(hsync),
            "t_ratio_throughput": (_mean_or_none(dual["t_step_ms"])
                                   / _mean_or_none(hsync["t_step_ms"])),
            "energy_ratio": (_mean_or_none(dual["energy_per_step_j"])
                             / _mean_or_none(hsync["energy_per_step_j"])),
            "host_bytes": hsync["bytes_transferred"],
            "dual_bytes": dual["bytes_transferred"],
            "traffic_ratio": (hsync["bytes_transferred"] / dual["bytes_transferred"]
                              if dual["bytes_transferred"] else None),
        }
    if dual and hovl:
        checks["dual_vs_host_overlap"] = {
            "t_ratio_latency": _t_lat(dual) / _t_lat(hovl),
            "t_ratio_throughput": (_mean_or_none(dual["t_step_ms"])
                                   / _mean_or_none(hovl["t_step_ms"])),
            "energy_ratio": (_mean_or_none(dual["energy_per_step_j"])
                             / _mean_or_none(hovl["energy_per_step_j"])),
        }
    if dual and hpg:
        checks["dual_vs_host_pageable"] = {
            "t_ratio_latency": _t_lat(dual) / _t_lat(hpg),
            "t_ratio_throughput": (_mean_or_none(dual["t_step_ms"])
                                   / _mean_or_none(hpg["t_step_ms"])),
        }
    return {"rows": out, "checks": checks}


def analyze_precision(recs: list[dict], info: dict) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "precision"]
    status = [r for r in recs if r.get("experiment") == "precision_status"]
    out = []
    budget = 512 * 1024 * 1024
    for (mode,), sub in _group(rows, ("mode",)).items():
        entry = {"mode": mode, "n_windows": len(sub),
                 "decoder_weight_bytes": sub[0].get("decoder_weight_bytes"),
                 "decoder_param_count": sub[0].get("decoder_param_count"),
                 "peak_memory_bytes": sub[0].get("peak_memory_bytes"),
                 "note": sub[0].get("note")}
        for field in ("t_step_ms", "energy_per_step_j", "energy_per_token_j",
                      "logit_max_abs_diff", "logit_mean_abs_diff",
                      "kl_divergence", "top1_agree"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["logit_max_abs_diff_initial"] = sub[0].get("logit_max_abs_diff_initial")
        entry["logit_mean_abs_diff_initial"] = sub[0].get("logit_mean_abs_diff")
        entry["top1_ref"] = sub[0].get("top1_ref")
        entry["top1_variant"] = sub[0].get("top1_variant")
        wb = sub[0].get("decoder_weight_bytes")
        entry["effective_rc_512mib_budget"] = (
            min(1.0, budget / wb) if wb else None)
        out.append(entry)
    # offload precision check
    orows = [enrich(r) for r in recs if r.get("experiment") == "precision_offload"]
    off = []
    for (precision, policy), sub in sorted(
            _group(orows, ("precision", "policy")).items()):
        entry = {"precision": precision, "policy": policy,
                 "n_windows": len(sub),
                 "bytes_transferred": sub[0].get("bytes_transferred"),
                 "r_c": sub[0].get("r_c")}
        for field in ("t_step_ms", "energy_per_step_j", "energy_per_token_j",
                      "r_b", "logit_max_abs_diff", "t_comp_iso_s",
                      "t_transfer_iso_s"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["logit_valid_frac"] = (
            sum(1 for r in sub if r.get("logit_valid")) / len(sub))
        off.append(entry)
    # fixed-budget effective R_C for the offload pair (bytes_per_layer halves)
    checks = {}
    fp32_off = [e for e in off if e["precision"] == "fp32"]
    fp16_off = [e for e in off if e["precision"] == "fp16"]
    if fp32_off and fp16_off:
        def rb_mean(rows):
            vals = [_mean_or_none(r["r_b"]) for r in rows
                    if _mean_or_none(r["r_b"]) is not None]
            return statistics.mean(vals) if vals else None
        checks["rb_fp32_mean"] = rb_mean(fp32_off)
        checks["rb_fp16_mean"] = rb_mean(fp16_off)
        checks["bytes_ratio_fp16_over_fp32"] = (
            fp16_off[0]["bytes_transferred"] / fp32_off[0]["bytes_transferred"])
        checks["t_ratio_fp16_over_fp32"] = (
            statistics.mean([_mean_or_none(r["t_step_ms"]) for r in fp16_off])
            / statistics.mean([_mean_or_none(r["t_step_ms"]) for r in fp32_off]))
        checks["energy_ratio_fp16_over_fp32"] = (
            statistics.mean([_mean_or_none(r["energy_per_step_j"]) for r in fp16_off])
            / statistics.mean([_mean_or_none(r["energy_per_step_j"]) for r in fp32_off]))
    return {"rows": out, "offload_rows": off, "status": status, "checks": checks}


def analyze_large_model(recs: list[dict]) -> dict:
    pre = [enrich(r) for r in recs if r.get("experiment") == "large_prefill"]
    dec = [enrich(r) for r in recs if r.get("experiment") == "large_decode"]
    pre_out = []
    for (prec, policy, f), sub in sorted(
            _group(pre, ("precision", "policy", "planned_f")).items(),
            key=lambda kv: (str(kv[0][0]), str(kv[0][1]), float(kv[0][2] or 0))):
        entry = {"precision": prec, "policy": policy, "planned_f": f,
                 "n_windows": len(sub), "r_c": sub[0].get("r_c"),
                 "bytes_transferred": sub[0].get("bytes_transferred")}
        for field in ("t_step_ms", "energy_per_step_j", "energy_per_token_j",
                      "r_b", "logit_max_abs_diff", "sm_clock_win_mean_mhz",
                      "temp_win_mean_c"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["logit_valid_frac"] = (
            sum(1 for r in sub if r.get("logit_valid")) / len(sub))
        pre_out.append(entry)
    dec_out = []
    for (policy, f), sub in sorted(
            _group(dec, ("policy", "planned_f")).items(),
            key=lambda kv: (str(kv[0][0]), float(kv[0][1] or 0))):
        entry = {"policy": policy, "planned_f": f, "n_windows": len(sub),
                 "precision": sub[0].get("precision", "fp32"),
                 "r_c": sub[0].get("r_c"),
                 "bytes_transferred": sub[0].get("bytes_transferred"),
                 "decode_steps": sub[0].get("decode_steps")}
        for field in ("t_step_ms", "energy_per_step_j", "energy_per_token_j",
                      "r_b", "logit_max_abs_diff", "sm_clock_win_mean_mhz",
                      "temp_win_mean_c"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["logit_valid_frac"] = (
            sum(1 for r in sub if r.get("logit_valid")) / len(sub))
        dec_out.append(entry)

    def find(rows, **kw):
        for r in rows:
            if all(r.get(k) == v for k, v in kw.items()):
                return r
        return None

    checks = {}
    res_pre = find(pre_out, precision="fp32", policy="resident")
    res_pre16 = find(pre_out, precision="fp16", policy="resident")
    res_dec = find(dec_out, policy="resident")
    if res_pre and res_dec:
        checks["H1_phase_contrast"] = {
            "prefill_t_token_ms": _mean_or_none(res_pre["t_step_ms"]) / 512.0,
            "decode_t_token_ms": _mean_or_none(res_dec["t_step_ms"]),
            "time_ratio": _mean_or_none(res_dec["t_step_ms"])
            / (_mean_or_none(res_pre["t_step_ms"]) / 512.0),
            "prefill_e_token_j": _mean_or_none(res_pre["energy_per_token_j"]),
            "decode_e_token_j": _mean_or_none(res_dec["energy_per_token_j"]),
            "energy_ratio": (_mean_or_none(res_dec["energy_per_token_j"])
                             / _mean_or_none(res_pre["energy_per_token_j"])),
        }
    for phase, table, res in (("prefill", pre_out, res_pre),
                              ("decode", dec_out, res_dec)):
        if not res:
            continue
        sync_rows = [r for r in table
                     if r["policy"] == "sync_pinned"
                     and r.get("planned_f") is not None
                     and r["planned_f"] < 0.5 and r.get("precision", "fp32") == "fp32"]
        if sync_rows:
            cap_ms = statistics.mean([_mean_or_none(r["t_step_ms"]) for r in sync_rows])
            checks[f"H2_residency_{phase}"] = {
                "capacity_limited_mean_ms": cap_ms,
                "resident_ms": _mean_or_none(res["t_step_ms"]),
                "ratio": cap_ms / _mean_or_none(res["t_step_ms"]),
                "f_values": [r["planned_f"] for r in sync_rows],
            }
    if res_pre16:
        checks["fp16_prefill_resident_ms"] = _mean_or_none(res_pre16["t_step_ms"])
        if res_pre:
            checks["fp16_prefill_resident_ratio"] = (
                _mean_or_none(res_pre16["t_step_ms"])
                / _mean_or_none(res_pre["t_step_ms"]))
    if res_dec:
        off_dec_rows = [r for r in dec_out if r["policy"] != "resident"]
        if off_dec_rows:
            ratios = [_mean_or_none(r["t_step_ms"]) / _mean_or_none(res_dec["t_step_ms"])
                      for r in off_dec_rows]
            checks["decode_offloaded_vs_resident"] = {
                "min": min(ratios), "max": max(ratios),
                "note": "decode grid has no point below theta_C=0.5; all offloaded decode points are reported",
            }
    off_dec = [r for r in dec_out if r["policy"] != "resident"]
    rb_vals = [_mean_or_none(r["r_b"]) for r in off_dec
               if _mean_or_none(r["r_b"]) is not None]
    if rb_vals:
        checks["H3_decode_rb"] = {
            "min": min(rb_vals), "max": max(rb_vals),
            "frac_below_one": sum(1 for v in rb_vals if v < 1.0) / len(rb_vals),
            "n_points": len(rb_vals),
        }
    off_pre = [r for r in pre_out if r["policy"] != "resident"]
    rb_pre = [_mean_or_none(r["r_b"]) for r in off_pre
              if _mean_or_none(r["r_b"]) is not None]
    if rb_pre:
        checks["prefill_rb"] = {"min": min(rb_pre), "max": max(rb_pre),
                                "frac_below_one": sum(1 for v in rb_pre if v < 1.0) / len(rb_pre)}
    # overlap speed-up at f=0.5 (prefill fp32 and decode)
    for phase, table in (("prefill", pre_out), ("decode", dec_out)):
        ovl = find(table, policy="overlap_pinned", planned_f=0.5)
        syn = find(table, policy="sync_pinned", planned_f=0.5)
        if ovl and syn:
            checks[f"overlap_f050_{phase}"] = {
                "speedup": _mean_or_none(syn["t_step_ms"]) / _mean_or_none(ovl["t_step_ms"])}
    return {"prefill": pre_out, "decode": dec_out, "checks": checks}


def analyze_dvfs(recs: list[dict], info: dict) -> dict:
    sweep = [enrich(r) for r in recs if r.get("experiment") == "dvfs_sweep"]
    soak = [enrich(r) for r in recs if r.get("experiment") == "thermal_soak"]
    cap = [enrich(r) for r in recs if r.get("experiment") == "power_cap_sweep"]
    out = []
    for (T,), sub in sorted(_group(sweep, ("seq_len",)).items()):
        entry = {"seq_len": T, "n_windows": len(sub)}
        for field in ("power_mean_w", "sm_clock_win_mean_mhz",
                      "sm_clock_win_min_mhz", "sm_clock_win_max_mhz",
                      "temp_win_mean_c", "throttle_nonzero_win", "t_step_ms",
                      "energy_per_step_j", "energy_per_token_j"):
            entry[field] = _stats([r.get(field) for r in sub])
        out.append(entry)
    soak_out = []
    for (block,), sub in sorted(_group(soak, ("block",)).items()):
        entry = {"block": block, "n_windows": len(sub)}
        for field in ("power_mean_w", "sm_clock_win_mean_mhz",
                      "sm_clock_win_min_mhz", "sm_clock_win_max_mhz",
                      "temp_win_mean_c", "throttle_nonzero_win", "t_step_ms",
                      "energy_per_token_j"):
            entry[field] = _stats([r.get(field) for r in sub])
        soak_out.append(entry)
    cap_out = []
    for (w,), sub in sorted(_group(cap, ("power_limit_w_setting",)).items()):
        entry = {"power_limit_w": w, "n_windows": len(sub)}
        for field in ("power_mean_w", "sm_clock_win_mean_mhz", "energy_per_token_j"):
            entry[field] = _stats([r.get(field) for r in sub])
        cap_out.append(entry)

    clocks = [r.get("sm_clock_win_mean_mhz") for r in sweep + soak
              if r.get("sm_clock_win_mean_mhz") is not None]
    temps = [r.get("temp_win_mean_c") for r in sweep + soak
             if r.get("temp_win_mean_c") is not None]
    epc = [r.get("energy_per_token_j") for r in sweep + soak
           if r.get("energy_per_token_j") is not None]
    pw = [r.get("power_mean_w") for r in sweep + soak
          if r.get("power_mean_w") is not None]
    checks = {
        "clock_mean_range_mhz": [min(clocks), max(clocks)] if clocks else None,
        "temp_range_c": [min(temps), max(temps)] if temps else None,
        "energy_per_token_range_j": [min(epc), max(epc)] if epc else None,
        "energy_per_token_ratio": (max(epc) / min(epc)) if epc else None,
        "power_range_w": [min(pw), max(pw)] if pw else None,
        "power_limit_modifiable": info.get("x5", {}).get("power_limit_modifiable"),
    }
    if soak_out:
        first = _mean_or_none(soak_out[0]["energy_per_token_j"])
        last = _mean_or_none(soak_out[-1]["energy_per_token_j"])
        checks["soak_first_energy_per_token_j"] = first
        checks["soak_last_energy_per_token_j"] = last
        checks["soak_first_clock_mhz"] = _mean_or_none(soak_out[0]["sm_clock_win_mean_mhz"])
        checks["soak_last_clock_mhz"] = _mean_or_none(soak_out[-1]["sm_clock_win_mean_mhz"])
        checks["soak_first_temp_c"] = _mean_or_none(soak_out[0]["temp_win_mean_c"])
        checks["soak_last_temp_c"] = _mean_or_none(soak_out[-1]["temp_win_mean_c"])
    return {"sweep": out, "soak": soak_out, "power_cap": cap_out, "checks": checks}


def analyze_design_map(links_measured: dict, tiers: dict) -> dict:
    rows = []
    for n_b in X6_MODELS_B:
        n_params = n_b * 1e9
        w_gb = 2.0 * n_params / 1e9  # fp16 weights only, decimal GB
        for cap in DATASHEET_CAPACITIES:
            d_gb = max(0.0, w_gb - cap["capacity_gb"])
            f = cap["tflops"] * 1e12  # FLOP/s dense fp16
            for phase, tokens in (("prefill-512", X6_PREFILL_TOKENS), ("decode-1", 1)):
                t_comp = 2.0 * n_params * tokens / f  # seconds
                b_star = (d_gb * 1e9 / t_comp / 1e9) if (d_gb > 0 and t_comp > 0) else None
                # energy per bit for parity with arithmetic (J/bit -> pJ/bit)
                ops = 2.0 * n_params * tokens
                if d_gb > 0:
                    ebit_lo = ops * E_OP_PJ[0] * 1e-12 / (d_gb * 8.0 * 1e9) * 1e12
                    ebit_hi = ops * E_OP_PJ[1] * 1e-12 / (d_gb * 8.0 * 1e9) * 1e12
                else:
                    ebit_lo = ebit_hi = None
                rows.append({
                    "model_b": n_b, "capacity": cap["label"],
                    "capacity_gb": cap["capacity_gb"], "device": cap["device"],
                    "weights_gb": w_gb, "nonresident_gb": d_gb,
                    "rc": min(1.0, cap["capacity_gb"] / w_gb),
                    "phase": phase, "tokens": tokens,
                    "t_comp_ms": t_comp * 1e3,
                    "b_star_gbs": b_star,
                    "ebit_star_lo_pj_bit": ebit_lo,
                    "ebit_star_hi_pj_bit": ebit_hi,
                })
    return {"rows": rows,
            "assumptions": {
                "weights": "fp16 2 bytes per parameter, weights only",
                "tflops": "dense fp16 tensor throughput from vendor datasheets "
                          "(T4 65 TFLOPS, H100/H200 989 TFLOPS)",
                "ops": "2*N*tokens FLOPs per pass",
                "op_energy_pj": list(E_OP_PJ),
                "note": "analytical projection from datasheet constants; not a measurement",
            }}


def build_links(r4: dict, tiers: dict, idle: dict) -> dict:
    rows = []
    by_kind = {}
    for r in r4["interconnect"]["rows"]:
        by_kind.setdefault(r["kind"], {})[r["size_mib"]] = r
    for kind in ("d2d_same", "d2d_peer", "h2d_pinned", "d2h_pinned"):
        for size in (512, 64):
            r = by_kind.get(kind, {}).get(size)
            if not r:
                continue
            rows.append({
                "kind": kind, "size_mib": size,
                "bandwidth_gbs": _mean_or_none(r["bandwidth_gbs"]),
                "bandwidth_sd": r["bandwidth_gbs"]["sd"],
                "t_per_copy_us": _mean_or_none(r["t_per_copy_s"]) * 1e6,
                "energy_gross_pj_per_bit": _mean_or_none(r["energy_gross_pj_per_bit"]),
                "energy_inc_pj_per_bit": _mean_or_none(r["energy_inc_pj_per_bit"]),
                "board_energy_pj_per_bit": [
                    _mean_or_none(b) for b in r["board_energy_pj_per_bit"]],
                "source": "measured (Round-4 X1, T4 x2)",
            })
    ds = [dict(r, source=r["source"] + " (datasheet, projection)")
          for r in DATASHEET_LINKS]
    return {"measured": rows, "datasheet": ds}


def analyze(recs: list[dict], info: dict) -> dict:
    rs = [r for r in recs]
    idle = idle_power_by_board(info)
    tiers = json.loads(TIERS.read_text(encoding="utf-8")) if TIERS.exists() else {}
    r4 = {
        "provenance": {
            "session": R4_SESSIONS[0],
            "source": f"code/results/gpu_energy_r4/records_{R4_SESSIONS[0]}.jsonl",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "device": info.get("device_name"),
            "driver": info.get("nvml_driver_version"),
            "script_sha256": info.get("script_sha256"),
            "protocol": info.get("protocol"),
            "started_utc": info.get("started_utc"),
            "finished_utc": info.get("finished_utc"),
            "idle_power_w_by_board": {str(k): v for k, v in idle.items()},
            "power_limit_w": info.get("power_limit_w"),
            "l2_cache_size_bytes": info.get("l2_cache_size_bytes"),
            "memory_total_bytes": info.get("memory_total_bytes"),
            "gpu_count": info.get("gpu_count"),
            "peer_access_0_to_1": (info.get("capability", {}) or {}).get("peer_access_0_to_1"),
            "x1": info.get("x1"),
        },
        "interconnect": analyze_interconnect(rs, idle),
        "host_vs_package": analyze_host_vs_package(rs, idle),
        "precision": analyze_precision(rs, info),
        "large_model": analyze_large_model(rs),
        "dvfs": analyze_dvfs(rs, info),
        "power_limit": {
            "modifiable": (info.get("x5", {}) or {}).get("power_limit_modifiable"),
            "before_w": (info.get("x5", {}) or {}).get("power_limit_w_before"),
            "after_attempts_w": (info.get("x5", {}) or {}).get("power_limit_w_after_attempts"),
            "final_w": (info.get("x5", {}) or {}).get("power_limit_w_final"),
            "attempts": (info.get("x5", {}) or {}).get("power_limit_attempts"),
            "clock_lock_attempts": (info.get("x5", {}) or {}).get("clock_lock_attempts"),
            "capability_nvml_attempt": (info.get("capability", {}) or {}).get(
                "nvml_set_power_limit_40w"),
            "capability_nvml_restore": (info.get("capability", {}) or {}).get(
                "power_limit_restore_attempt"),
        },
        "x2_info": info.get("x2"),
        "x3_info": info.get("x3") if "x3" in info else None,
        "x4_info": {k: v for k, v in (info.get("x4") or {}).items()
                    if k not in ("model_id",)},
        "x5_info": {k: v for k, v in (info.get("x5") or {}).items()
                    if k not in ("power_limit_attempts", "clock_lock_attempts")},
    }
    r4["links"] = build_links(r4, tiers, idle)
    r4["design_map"] = analyze_design_map(r4["links"], tiers)
    # measured bandwidth helpers
    meas = {}
    for r in r4["links"]["measured"]:
        if r["size_mib"] == 512:
            meas[r["kind"]] = r
    r4["design_map"]["measured_links_gbs"] = {
        k: v["bandwidth_gbs"] for k, v in meas.items()}
    r4["design_map"]["measured_link_energy_pj_per_bit"] = {
        k: v["energy_gross_pj_per_bit"] for k, v in meas.items()}
    return r4


# ---------------------------------------------------------------------------
# LaTeX outputs
# ---------------------------------------------------------------------------
def _fmt(x, digits=2):
    if x is None:
        return "---"
    return f"{x:.{digits}f}"


def _find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def _m(stat):
    return _mean_or_none(stat)


def latex_macros(summary: dict) -> str:
    lines = ["% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit."]
    macros: dict[str, str] = {}

    def put(name, value):
        if value is not None:
            macros[name] = str(value)

    inter = {(r["kind"], r["size_mib"]): r for r in summary["interconnect"]["rows"]}
    h5 = inter.get(("h2d_pinned", 512))
    d2d = inter.get(("d2d_same", 512))
    peer = inter.get(("d2d_peer", 512))
    peer64 = inter.get(("d2d_peer", 64))
    if h5:
        put("GpuRFourHTwoDPinnedBw", _fmt(_m(h5["bandwidth_gbs"]), 1))
        put("GpuRFourHTwoDPinnedPj", _fmt(_m(h5["energy_gross_pj_per_bit"]), 0))
        put("GpuRFourHTwoDIncPj", _fmt(_m(h5["energy_inc_pj_per_bit"]), 1))
    if d2d:
        put("GpuRFourDTwoDSameBw", _fmt(_m(d2d["bandwidth_gbs"]), 1))
        put("GpuRFourDTwoDSamePj", _fmt(_m(d2d["energy_gross_pj_per_bit"]), 1))
    if peer:
        put("GpuRFourPeerBw", _fmt(_m(peer["bandwidth_gbs"]), 1))
        put("GpuRFourPeerPj", _fmt(_m(peer["energy_gross_pj_per_bit"]), 0))
        put("GpuRFourPeerCopyUs", _fmt(_m(peer["t_per_copy_s"]) * 1e6, 0))
        be = [_m(b) for b in peer["board_energy_pj_per_bit"]]
        if len(be) >= 2 and be[0] is not None and be[1] is not None:
            put("GpuRFourPeerBoardZeroPj", _fmt(be[0], 0))
            put("GpuRFourPeerBoardOnePj", _fmt(be[1], 0))
    if peer64:
        put("GpuRFourPeerSixFourBw", _fmt(_m(peer64["bandwidth_gbs"]), 1))
        put("GpuRFourPeerSixFourPj", _fmt(_m(peer64["energy_gross_pj_per_bit"]), 0))
    put("GpuRFourPeerSupported", "yes" if summary["provenance"].get("peer_access_0_to_1") else "no")

    hvp = {r["policy"]: r for r in summary["host_vs_package"]["rows"]}
    put("GpuRFourWindows",
        str(max((r["n_windows"] for r in summary["host_vs_package"]["rows"]), default=0)))
    for pol, tag in (("resident", "Resident"), ("host_sync_pageable", "HostPg"),
                     ("host_sync_pinned", "HostSync"), ("host_overlap_pinned", "HostOvl"),
                     ("dual_gpu_shard", "Dual")):
        r = hvp.get(pol)
        if r:
            put(f"GpuRFourXTwo{tag}Ms", _fmt(_m(r["t_step_ms"]), 1))
            put(f"GpuRFourXTwo{tag}LatMs", _fmt(_m(r.get("t_step_isolated_ms")) or _m(r["t_step_ms"]), 1))
            put(f"GpuRFourXTwo{tag}J", _fmt(_m(r["energy_per_step_j"]), 2))
            put(f"GpuRFourXTwo{tag}IncJ", _fmt(_m(r.get("energy_step_inc_j")), 2))
            put(f"GpuRFourXTwo{tag}TokJ", _fmt(_m(r["energy_per_token_j"]), 3))
    chk2 = summary["host_vs_package"]["checks"]
    if "H1_dual_vs_host_sync" in chk2:
        put("GpuRFourDualVsHostTime", _fmt(chk2["H1_dual_vs_host_sync"]["t_ratio_latency"], 2))
        put("GpuRFourDualVsHostThru", _fmt(chk2["H1_dual_vs_host_sync"]["t_ratio_throughput"], 2))
        put("GpuRFourDualVsHostEnergy", _fmt(chk2["H1_dual_vs_host_sync"]["energy_ratio"], 2))
        put("GpuRFourTrafficRatio", _fmt(chk2["H1_dual_vs_host_sync"]["traffic_ratio"], 0))
    if "H2_dual_vs_resident" in chk2:
        put("GpuRFourDualVsResidentTime", _fmt(chk2["H2_dual_vs_resident"]["t_ratio_latency"], 2))
        put("GpuRFourDualVsResidentThru", _fmt(chk2["H2_dual_vs_resident"]["t_ratio_throughput"], 2))
        put("GpuRFourDualVsResidentEnergy", _fmt(chk2["H2_dual_vs_resident"]["energy_ratio"], 2))

    prec = {r["mode"]: r for r in summary["precision"]["rows"]}
    for mode, tag in (("fp32", "FpThreeTwo"), ("fp16", "FpOneSix"),
                      ("bf16", "BfOneSix"), ("int8_wo", "IntEight")):
        r = prec.get(mode)
        if r:
            put(f"GpuRFourPrec{tag}Ms", _fmt(_m(r["t_step_ms"]), 1))
            put(f"GpuRFourPrec{tag}TokJ", _fmt(_m(r["energy_per_token_j"]), 4))
            put(f"GpuRFourPrec{tag}MB", _fmt((r["decoder_weight_bytes"] or 0) / 1e6, 0))
            put(f"GpuRFourPrec{tag}MaxDiff", f"{r['logit_max_abs_diff_initial']:.3g}")
            put(f"GpuRFourPrec{tag}MeanDiff", f"{r['logit_mean_abs_diff_initial']:.3g}")
            put(f"GpuRFourPrec{tag}KL", f"{r['kl_divergence']['mean']:.2e}")
            put(f"GpuRFourPrec{tag}RcEff", _fmt(r["effective_rc_512mib_budget"], 2))
            put(f"GpuRFourPrec{tag}TopOne", "yes" if (r["top1_agree"]["mean"] or 0) >= 0.5 else "no")
    pchk = summary["precision"]["checks"]
    if pchk.get("rb_fp32_mean") is not None:
        put("GpuRFourPrecRbFpThreeTwo", _fmt(pchk["rb_fp32_mean"], 2))
        put("GpuRFourPrecRbFpOneSix", _fmt(pchk["rb_fp16_mean"], 2))
        put("GpuRFourPrecBytesRatio", _fmt(pchk["bytes_ratio_fp16_over_fp32"], 2))
        put("GpuRFourPrecOffTimeRatio", _fmt(pchk["t_ratio_fp16_over_fp32"], 2))
        put("GpuRFourPrecOffEnergyRatio", _fmt(pchk["energy_ratio_fp16_over_fp32"], 2))

    lm = summary["large_model"]
    res_pre = _find(lm["prefill"], precision="fp32", policy="resident")
    res_pre16 = _find(lm["prefill"], precision="fp16", policy="resident")
    res_dec = _find(lm["decode"], policy="resident")
    if res_pre:
        put("GpuRFourLargePrefillResidentMs", _fmt(_m(res_pre["t_step_ms"]), 1))
        put("GpuRFourLargePrefillResidentTokMs", _fmt(_m(res_pre["t_step_ms"]) / 512, 2))
        put("GpuRFourLargePrefillResidentTokJ", _fmt(_m(res_pre["energy_per_token_j"]), 3))
    if res_pre16:
        put("GpuRFourLargePrefillFpOneSixMs", _fmt(_m(res_pre16["t_step_ms"]), 1))
        put("GpuRFourLargePrefillFpOneSixTokMs", _fmt(_m(res_pre16["t_step_ms"]) / 512, 2))
        put("GpuRFourLargePrefillFpOneSixTokJ", _fmt(_m(res_pre16["energy_per_token_j"]), 3))
    for pol, tag in (("sync_pinned", "Sync"), ("overlap_pinned", "Overlap")):
        row = _find(lm["prefill"], precision="fp16", policy=pol, planned_f=0.5)
        if row:
            put(f"GpuRFourLargePrefillFpOneSix{tag}Ms", _fmt(_m(row["t_step_ms"]), 1))
            put(f"GpuRFourLargePrefillFpOneSix{tag}TokJ", _fmt(_m(row["energy_per_token_j"]), 3))
            put(f"GpuRFourLargePrefillFpOneSix{tag}Rb", _fmt(_m(row["r_b"]), 2))
    if res_dec:
        put("GpuRFourLargeDecodeResidentTokMs", _fmt(_m(res_dec["t_step_ms"]), 2))
        put("GpuRFourLargeDecodeResidentTokJ", _fmt(_m(res_dec["energy_per_token_j"]), 3))
    lchk = lm["checks"]
    if "H1_phase_contrast" in lchk:
        put("GpuRFourPhaseTimeRatio", _fmt(lchk["H1_phase_contrast"]["time_ratio"], 1))
        put("GpuRFourPhaseEnergyRatio", _fmt(lchk["H1_phase_contrast"]["energy_ratio"], 1))
    for phase, tag in (("prefill", "Prefill"), ("decode", "Decode")):
        h = lchk.get(f"H2_residency_{phase}")
        if h:
            put(f"GpuRFour{tag}SyncCapRatio", _fmt(h["ratio"], 2))
    if "H3_decode_rb" in lchk:
        put("GpuRFourDecodeRbMin", _fmt(lchk["H3_decode_rb"]["min"], 2))
        put("GpuRFourDecodeRbMax", _fmt(lchk["H3_decode_rb"]["max"], 2))
        put("GpuRFourDecodeRbBelowOneFrac", _fmt(lchk["H3_decode_rb"]["frac_below_one"], 2))
    if "decode_offloaded_vs_resident" in lchk:
        put("GpuRFourDecodeOffRatioMin", _fmt(lchk["decode_offloaded_vs_resident"]["min"], 1))
        put("GpuRFourDecodeOffRatioMax", _fmt(lchk["decode_offloaded_vs_resident"]["max"], 1))
    if "prefill_rb" in lchk:
        put("GpuRFourPrefillRbMin", _fmt(lchk["prefill_rb"]["min"], 2))
        put("GpuRFourPrefillRbMax", _fmt(lchk["prefill_rb"]["max"], 2))
    for phase, tag in (("prefill", "Prefill"), ("decode", "Decode")):
        o = lchk.get(f"overlap_f050_{phase}")
        if o:
            put(f"GpuRFour{tag}OverlapSpeedup", _fmt(o["speedup"], 2))

    dv = summary["dvfs"]
    dchk = dv["checks"]
    if dchk.get("clock_mean_range_mhz"):
        put("GpuRFourDvfsClockMin", f"{dchk['clock_mean_range_mhz'][0]:.0f}")
        put("GpuRFourDvfsClockMax", f"{dchk['clock_mean_range_mhz'][1]:.0f}")
    if dchk.get("temp_range_c"):
        put("GpuRFourDvfsTempMin", f"{dchk['temp_range_c'][0]:.0f}")
        put("GpuRFourDvfsTempMax", f"{dchk['temp_range_c'][1]:.0f}")
    if dchk.get("energy_per_token_range_j"):
        put("GpuRFourDvfsTokJMin", _fmt(dchk["energy_per_token_range_j"][0], 4))
        put("GpuRFourDvfsTokJMax", _fmt(dchk["energy_per_token_range_j"][1], 4))
        put("GpuRFourDvfsTokRatio", _fmt(dchk["energy_per_token_ratio"], 2))
    if dchk.get("power_range_w"):
        put("GpuRFourDvfsPowerMin", _fmt(dchk["power_range_w"][0], 1))
        put("GpuRFourDvfsPowerMax", _fmt(dchk["power_range_w"][1], 1))
    pl = summary["power_limit"]
    put("GpuRFourPowerCapModifiable", "yes" if pl.get("modifiable") else "no")
    if pl.get("before_w") is not None:
        put("GpuRFourPowerLimitW", _fmt(pl["before_w"], 0))

    dm = summary["design_map"]
    # key decode/prefill thresholds for the 70B model on H100 80 GB
    for model_b, mtag in ((70.0, "Seventy"), (7.0, "Seven"), (1.3, "OneThree"), (0.35, "ThreeFive")):
        for cap_label, ctag in (("H100 80 GB", "HOne"), ("H200 141 GB", "HTwo"), ("T4 16 GB", "TFour")):
            for phase, ptag in (("prefill-512", "Prefill"), ("decode-1", "Decode")):
                r = next((x for x in dm["rows"] if x["model_b"] == model_b
                          and x["capacity"] == cap_label and x["phase"] == phase), None)
                if not r:
                    continue
                b = r["b_star_gbs"]
                if b is None:
                    put(f"GpuRFourMap{mtag}{ctag}{ptag}Bstar", "0")
                else:
                    put(f"GpuRFourMap{mtag}{ctag}{ptag}Bstar", _fmt(b, 1))
                e = r["ebit_star_hi_pj_bit"]
                if e is not None:
                    put(f"GpuRFourMap{mtag}{ctag}{ptag}EbitHi", f"{e:.3g}")
                e2 = r["ebit_star_lo_pj_bit"]
                if e2 is not None:
                    put(f"GpuRFourMap{mtag}{ctag}{ptag}EbitLo", f"{e2:.3g}")
    # 70B H100 decode at measured PCIe and NVLink is implied by B*
    if "h2d_pinned" in dm.get("measured_links_gbs", {}):
        put("GpuRFourMapMeasuredPcie", _fmt(dm["measured_links_gbs"]["h2d_pinned"], 1))
    if "d2d_peer" in dm.get("measured_links_gbs", {}):
        put("GpuRFourMapMeasuredPeer", _fmt(dm["measured_links_gbs"]["d2d_peer"], 1))

    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    return "\n".join(lines) + "\n"


def table_interconnect(summary: dict) -> str:
    rows = summary["interconnect"]["rows"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Transfer & MiB & BW (GB/s) & Lat. (ms) & B0 (pJ/bit) & B1 (pJ/bit) & Total (pJ/bit) \\\\",
        "\\midrule",
    ]
    label = {"d2d_same": "D2D same", "d2d_peer": "GPU0$\\to$GPU1",
             "h2d_pinned": "Host$\\to$GPU", "d2h_pinned": "GPU$\\to$host"}
    for r in rows:
        be = [(_m(b) or 0.0) for b in r["board_energy_pj_per_bit"]]
        b0 = f"{be[0]:.1f}" if len(be) > 0 else "---"
        b1 = f"{be[1]:.1f}" if len(be) > 1 else "---"
        lines.append(
            f"{label.get(r['kind'], r['kind'])} & {r['size_mib']} & "
            f"{_fmt(_m(r['bandwidth_gbs']), 1)} & "
            f"{_fmt(_m(r['t_per_copy_s']) * 1e3, 3)} & {b0} & {b1} & "
            f"{_fmt(_m(r['energy_gross_pj_per_bit']), 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_package(summary: dict) -> str:
    rows = summary["host_vs_package"]["rows"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Policy & Brd & $T_{\\mathrm{lat}}$ (ms) & $T_{\\mathrm{xfer}}$ (ms) & $R_B$ & "
        "$E_{\\mathrm{step}}$ (J) & J/token & Moved (MB) & $\\max|\\Delta|$ \\\\",
        "\\midrule",
    ]
    label = {"resident": "Resident", "host_sync_pageable": "Host pageable sync",
             "host_sync_pinned": "Host pinned sync",
             "host_overlap_pinned": "Host pinned overlap",
             "dual_gpu_shard": "Dual-package shard"}
    for r in rows:
        moved = r["bytes_transferred"]
        moved_s = f"{moved / 1e6:.1f}" if moved else "---"
        lines.append(
            f"{label.get(r['policy'], r['policy'])} & "
            f"{len(r.get('boards') or [0])} & "
            f"{_fmt(_mean_or_none(r.get('t_step_isolated_ms')) or _m(r['t_step_ms']), 1)} & "
            f"{_fmt(_mean_or_none(r.get('t_transfer_ms')), 2)} & "
            f"{_fmt(_m(r['r_b']), 2)} & "
            f"{_fmt(_m(r['energy_per_step_j']), 2)} & "
            f"{_fmt(_m(r['energy_per_token_j']), 3)} & {moved_s} & "
            f"{_fmt(r['logit_max_abs_diff']['max'], 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_precision(summary: dict) -> str:
    rows = summary["precision"]["rows"]
    off = summary["precision"]["offload_rows"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Format & Dec. MB & Peak MB & $T$ (ms) & J/token & "
        "$\\max|\\Delta|$ & KL & $R_C^{\\mathrm{eff}}$ \\\\",
        "\\midrule",
    ]
    label = {"fp32": "fp32 (ref.)", "fp16": "fp16", "bf16": "bf16",
             "int8_wo": "int8 w-only"}
    for r in rows:
        lines.append(
            f"{label.get(r['mode'], r['mode'])} & "
            f"{_fmt((r['decoder_weight_bytes'] or 0) / 1e6, 0)} & "
            f"{_fmt((r['peak_memory_bytes'] or 0) / 1e6, 0)} & "
            f"{_fmt(_m(r['t_step_ms']), 1)} & {_fmt(_m(r['energy_per_token_j']), 4)} & "
            f"{r['logit_max_abs_diff_initial']:.3g} & "
            f"{r['kl_divergence']['mean']:.2e} & "
            f"{_fmt(r['effective_rc_512mib_budget'], 2)} \\\\")
    if off:
        lines += ["\\midrule",
                  "\\multicolumn{8}{l}{\\emph{Offloaded at $f=0.5$ (12 layers); Moved = MB transferred per step}} \\\\"]
        for r in off:
            pol = r['policy'].replace('_', chr(92) + '_')
            lines.append(
                f"\\quad {r['precision']} {pol} & "
                f"{_fmt((r['bytes_transferred'] or 0) / 1e6, 0)} & --- & "
                f"{_fmt(_m(r['t_step_ms']), 1)} & {_fmt(_m(r['energy_per_token_j']), 4)} & "
                f"{_fmt(r['logit_max_abs_diff']['max'], 1)} & --- & "
                f"$R_B={_fmt(_m(r['r_b']), 2)}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_large_model(summary: dict) -> str:
    lm = summary["large_model"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lllrrrrrr}",
        "\\toprule",
        "Phase & Format & Policy & $f$ & $R_C$ & $R_B$ & $T$ (ms) & E/token (J) & Logit valid \\\\",
        "\\midrule",
    ]
    for phase, rows in (("Prefill", lm["prefill"]), ("Decode", lm["decode"])):
        for r in rows:
            pol = r['policy'].replace('_', chr(92) + '_')
            lines.append(
                f"{phase} & {r['precision']} & {pol} & "
                f"{r['planned_f']} & {_fmt(r['r_c'], 2)} & {_fmt(_m(r['r_b']), 2)} & "
                f"{_fmt(_m(r['t_step_ms']), 1)} & {_fmt(_m(r['energy_per_token_j']), 3)} & "
                f"{int(round(100 * r['logit_valid_frac']))}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_dvfs(summary: dict) -> str:
    dv = summary["dvfs"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Block & $T$ & Power (W) & Clock (MHz) & Temp ($^\\circ$C) & "
        "Thr. (\\%) & $T$ (ms) & E/token (J) \\\\",
        "\\midrule",
    ]
    for r in dv["sweep"]:
        lines.append(
            f"Sweep & {r['seq_len']} & {_fmt(_m(r['power_mean_w']), 1)} & "
            f"{_fmt(_m(r['sm_clock_win_mean_mhz']), 0)} & {_fmt(_m(r['temp_win_mean_c']), 0)} & "
            f"{_fmt(100 * (_m(r['throttle_nonzero_win']) or 0), 0)} & "
            f"{_fmt(_m(r['t_step_ms']), 1)} & {_fmt(_m(r['energy_per_token_j']), 4)} \\\\")
    if dv.get("power_cap"):
        lines += ["\\midrule"]
        for r in dv["power_cap"]:
            lines.append(
                f"Cap {r['power_limit_w']} W & 512 & {_fmt(_m(r['power_mean_w']), 1)} & "
                f"{_fmt(_m(r['sm_clock_win_mean_mhz']), 0)} & --- & --- & --- & "
                f"{_fmt(_m(r['energy_per_token_j']), 4)} \\\\")
    if dv["soak"]:
        lines += ["\\midrule"]
        for r in dv["soak"]:
            lines.append(
                f"Soak {r['block']} & 512 & {_fmt(_m(r['power_mean_w']), 1)} & "
                f"{_fmt(_m(r['sm_clock_win_mean_mhz']), 0)} & {_fmt(_m(r['temp_win_mean_c']), 0)} & "
                f"{_fmt(100 * (_m(r['throttle_nonzero_win']) or 0), 0)} & "
                f"{_fmt(_m(r['t_step_ms']), 1)} & {_fmt(_m(r['energy_per_token_j']), 4)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_links(summary: dict) -> str:
    lk = summary["links"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lrrrl}",
        "\\toprule",
        "Link & BW (GB/s) & pJ/bit gross & pJ/bit inc. & Basis \\\\",
        "\\midrule",
    ]
    label = {"d2d_same": "D2D copy, same board", "d2d_peer": "GPU0$\\to$GPU1 copy",
             "h2d_pinned": "Host pinned$\\to$GPU",
             "d2h_pinned": "GPU$\\to$host pinned"}
    short_ds = {"hbm3_h100": "HBM3 (H100 80 GB)", "hbm3e_h200": "HBM3e (H200 141 GB)",
                "hbm3_mi300x": "HBM3 (MI300X 192 GB)", "nvlink_h100": "NVLink 4 (H100)",
                "pcie5_x16": "PCIe Gen5 x16", "pcie4_x16": "PCIe Gen4 x16",
                "lpddr5_orin": "LPDDR5 (Orin 64 GB)"}
    short_src = {"hbm3_h100": "NVIDIA H100 datasheet",
                 "hbm3e_h200": "NVIDIA H200 datasheet",
                 "hbm3_mi300x": "AMD MI300X datasheet",
                 "nvlink_h100": "NVIDIA H100 datasheet",
                 "pcie5_x16": "PCIe 5.0 spec.",
                 "pcie4_x16": "PCIe 4.0 spec.",
                 "lpddr5_orin": "NVIDIA Orin datasheet"}
    for r in lk["measured"]:
        if r["size_mib"] != 512:
            continue
        lines.append(
            f"{label.get(r['kind'], r['kind'])} & "
            f"{_fmt(r['bandwidth_gbs'], 1)} & {_fmt(r['energy_gross_pj_per_bit'], 1)} & "
            f"{_fmt(r['energy_inc_pj_per_bit'], 1)} & measured \\\\")
    for r in lk["datasheet"]:
        lines.append(
            f"{short_ds.get(r['id'], r['label'])} & {_fmt(r['bandwidth_gbs'], 1)} & --- & --- & "
            f"{short_src.get(r['id'], 'datasheet')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_map(summary: dict) -> str:
    rows = summary["design_map"]["rows"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r4.py; do not edit.",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Model (B) & Package & $W$ & Non-res. & Phase & $T_{\\mathrm{comp}}$ & "
        "$B^*$ (GB/s) & $e_{\\mathrm{bit}}^*$ (pJ/bit) \\\\",
        "\\midrule",
    ]
    phase_label = {"prefill-512": "prefill", "decode-1": "decode"}
    for r in rows:
        e = "---"
        if r["ebit_star_lo_pj_bit"] is not None:
            e = f"{r['ebit_star_lo_pj_bit']:.3g}--{r['ebit_star_hi_pj_bit']:.3g}"
        b = _fmt(r["b_star_gbs"], 1) if r["b_star_gbs"] is not None else "fits"
        lines.append(
            f"{r['model_b']:g} & {r['capacity']} & {r['weights_gb']:g} & "
            f"{r['nonresident_gb']:.1f} & {phase_label.get(r['phase'], r['phase'])} & "
            f"{_fmt(r['t_comp_ms'], 3)} & {b} & {e} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=R4_RESULTS)
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    ap.add_argument("--interconnect-table", type=Path, default=DEFAULT_INTERCONNECT_TABLE)
    ap.add_argument("--package-table", type=Path, default=DEFAULT_PACKAGE_TABLE)
    ap.add_argument("--precision-table", type=Path, default=DEFAULT_PRECISION_TABLE)
    ap.add_argument("--large-model-table", type=Path, default=DEFAULT_LARGE_MODEL_TABLE)
    ap.add_argument("--dvfs-table", type=Path, default=DEFAULT_DVFS_TABLE)
    ap.add_argument("--links-table", type=Path, default=DEFAULT_LINKS_TABLE)
    ap.add_argument("--map-table", type=Path, default=DEFAULT_MAP_TABLE)
    args = ap.parse_args()

    records: list[dict] = []
    info = None
    for tag in R4_SESSIONS:
        rec_path = args.results / f"records_{tag}.jsonl"
        info_path = args.results / f"run_info_{tag}.json"
        if not rec_path.exists():
            continue
        records += load_jsonl(rec_path)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        break
    if info is None:
        raise SystemExit("no Round-4 records found")
    summary = analyze(records, info)
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    args.tex.write_text(latex_macros(summary), encoding="utf-8")
    args.interconnect_table.write_text(table_interconnect(summary), encoding="utf-8")
    args.package_table.write_text(table_package(summary), encoding="utf-8")
    args.precision_table.write_text(table_precision(summary), encoding="utf-8")
    args.large_model_table.write_text(table_large_model(summary), encoding="utf-8")
    args.dvfs_table.write_text(table_dvfs(summary), encoding="utf-8")
    args.links_table.write_text(table_links(summary), encoding="utf-8")
    args.map_table.write_text(table_map(summary), encoding="utf-8")
    print(f"wrote {args.results / 'summary.json'}")
    print(f"wrote {args.tex}")
    print(f"wrote {args.interconnect_table}")
    print(f"wrote {args.package_table}")
    print(f"wrote {args.precision_table}")
    print(f"wrote {args.large_model_table}")
    print(f"wrote {args.dvfs_table}")
    print(f"wrote {args.links_table}")
    print(f"wrote {args.map_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
