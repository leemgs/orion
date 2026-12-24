#!/usr/bin/env python3
"""Analyze the preregistered Round-5 measurements (Tesla T4 x2 + host CPU).

Reads the committed raw per-window records only
(``code/results/gpu_energy_r5/records_r5_t4.jsonl`` and
``run_info_r5_t4.json``), plus the committed Round-4 records/summary (X1 links
and X2 host-vs-package policies for the idle-power crossover law) and
``code/results/gpu_energy/summary.json`` (Round-2 streaming rows for the
energy-versus-bandwidth boundary), and writes

  * ``code/results/gpu_energy_r5/summary.json``
  * ``paper/generated_gpu_energy_r5.tex``                       (main macros)
  * ``paper/generated_gpu_energy_r5_cpu_table.tex``             (SI: Y1)
  * ``paper/generated_gpu_energy_r5_scale_table.tex``           (SI: Y2)
  * ``paper/generated_gpu_energy_r5_gap_table.tex``             (SI: Y3)
  * ``paper/generated_gpu_energy_r5_batch_table.tex``           (SI: Y4a)
  * ``paper/generated_gpu_energy_r5_kv_table.tex``              (SI: Y4b)
  * ``paper/generated_gpu_energy_r5_crossover_table.tex``       (SI: Y4-H2)
  * ``paper/generated_gpu_energy_r5_boundary_table.tex``        (SI: Y5)

Nothing here measures anything; every measured number comes from the committed
raw records. The X6-style projection and the Y5 boundary use datasheet and
literature constants from ``code/results/hardware_context/hardware_tiers.json``
and are labelled as projections/literature, never as measurements.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R5_RESULTS = ROOT / "code/results/gpu_energy_r5"
R4_RESULTS = ROOT / "code/results/gpu_energy_r4"
R2_SUMMARY = ROOT / "code/results/gpu_energy/summary.json"
TIERS = ROOT / "code/results/hardware_context/hardware_tiers.json"
DEFAULT_TEX = ROOT / "paper/generated_gpu_energy_r5.tex"
DEFAULT_CPU_TABLE = ROOT / "paper/generated_gpu_energy_r5_cpu_table.tex"
DEFAULT_SCALE_TABLE = ROOT / "paper/generated_gpu_energy_r5_scale_table.tex"
DEFAULT_GAP_TABLE = ROOT / "paper/generated_gpu_energy_r5_gap_table.tex"
DEFAULT_BATCH_TABLE = ROOT / "paper/generated_gpu_energy_r5_batch_table.tex"
DEFAULT_KV_TABLE = ROOT / "paper/generated_gpu_energy_r5_kv_table.tex"
DEFAULT_CROSSOVER_TABLE = ROOT / "paper/generated_gpu_energy_r5_crossover_table.tex"
DEFAULT_BOUNDARY_TABLE = ROOT / "paper/generated_gpu_energy_r5_boundary_table.tex"

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 10000
R5_SESSIONS = ("r5_t4",)
R4_SESSION = "r4_t4"

# X6 projection constants (same as the Round-4 analysis; datasheet values)
F_T4_FP16 = 65.0e12
PREFILL_TOKENS = 512

# Literature / datasheet constants for Y5 (from hardware_tiers.json)
E_SRAM_PJ_BIT = (0.16, 1.6)
E_HBM2_PJ_BIT = 3.9
E_DRAM_IO_PJ_BIT = (10.0, 20.0)
WEIGHT_PASS_BYTES = 14.0e9  # one fp16 7B weight pass (labelled)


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
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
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


def _mean(stat: dict | None):
    if not stat or stat.get("mean") is None:
        return None
    return stat["mean"]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _group(rows: list[dict], keys: tuple) -> dict:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    return groups


def _win_mean(vals):
    v = [x for x in vals if x is not None]
    return statistics.mean(v) if v else None


def enrich(rec: dict) -> dict:
    out = dict(rec)
    if rec.get("clock_samples_mhz"):
        out["sm_clock_win_mean_mhz"] = _win_mean(rec["clock_samples_mhz"])
    if rec.get("temp_samples_c"):
        out["temp_win_mean_c"] = _win_mean(rec["temp_samples_c"])
    if rec.get("throttle_samples"):
        out["throttle_nonzero_win"] = (
            1.0 if any(x != 0 for x in rec["throttle_samples"]) else 0.0)
    if rec.get("t_step_s"):
        out["t_step_ms"] = rec["t_step_s"] * 1e3
    if rec.get("t_step_s") and rec.get("energy_per_step_j") is not None:
        out["power_step_w"] = rec["energy_per_step_j"] / rec["t_step_s"]
    return out


# ---------------------------------------------------------------------------
# block analyses
# ---------------------------------------------------------------------------
def analyze_cpu(recs: list[dict], info: dict) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "cpu_mem_bw"]
    mem = []
    for (size, op), sub in sorted(_group(rows, ("size_mib", "op")).items()):
        mem.append({"size_mib": size, "op": op, "n_windows": len(sub),
                    "bandwidth_gbs": _stats([r.get("bandwidth_gbs") for r in sub]),
                    "t_op_s": _stats([r.get("t_op_s") for r in sub])})
    irows = [enrich(r) for r in recs if r.get("experiment") == "cpu_infer"]
    infer = []
    for (phase, threads), sub in sorted(_group(irows, ("phase", "threads")).items()):
        infer.append({
            "phase": phase, "threads": threads, "n_windows": len(sub),
            "t_step_ms": _stats([r.get("t_step_ms") for r in sub]),
            "t_token_ms": _stats([r.get("t_token_s", 0.0) * 1e3 for r in sub]),
            "achieved_weight_bw_gbs": _stats([r.get("achieved_weight_bw_gbs") for r in sub]),
            "logit_max_abs_diff": _stats([r.get("logit_max_abs_diff_vs_single_thread")
                                          if r.get("logit_max_abs_diff_vs_single_thread") is not None
                                          else r.get("logit_max_abs_diff_vs_resident")
                                          for r in sub]),
            "host_rapl_j": _stats([r.get("host_rapl_j") for r in sub]),
        })
    checks: dict = {}
    dram = next((m for m in mem if m["size_mib"] == 512 and m["op"] == "copy"), None)
    l3 = next((m for m in mem if m["size_mib"] == 8 and m["op"] == "copy"), None)
    pre_def = next((i for i in infer if i["phase"] == "prefill" and i["threads"] not in (1, "1")), None)
    pre_one = next((i for i in infer if i["phase"] == "prefill" and i["threads"] in (1, "1")), None)
    dec_def = next((i for i in infer if i["phase"] == "decode"), None)
    if dram and pre_def:
        bw = _mean(dram["bandwidth_gbs"])
        ach = _mean(pre_def["achieved_weight_bw_gbs"])
        checks["H1_cpu_stream_bound"] = {
            "host_dram_copy_gbs": bw,
            "achieved_weight_bw_gbs": ach,
            "fraction_of_dram": (ach / bw) if (bw and ach) else None,
        }
    if l3 and dram:
        checks["cache_vs_dram_ratio"] = _mean(l3["bandwidth_gbs"]) / _mean(dram["bandwidth_gbs"])
    if pre_one and pre_def:
        checks["prefill_thread_speedup_1_to_default"] = (
            _mean(pre_one["t_step_ms"]) / _mean(pre_def["t_step_ms"]))
    if dec_def:
        checks["decode_token_ms_default"] = _mean(dec_def["t_token_ms"])
        checks["decode_achieved_bw_gbs"] = _mean(dec_def["achieved_weight_bw_gbs"])
        if dram:
            checks["decode_dram_fraction"] = (
                _mean(dec_def["achieved_weight_bw_gbs"]) / _mean(dram["bandwidth_gbs"]))
    info_out = {
        "cpu_model": (info.get("cpu") or {}).get("cpu_model"),
        "logical_cpus": (info.get("cpu") or {}).get("logical_cpus"),
        "l3_cache_size": (info.get("cpu") or {}).get("cache_index3_size"),
        "meminfo_MemTotal": (info.get("cpu") or {}).get("meminfo_MemTotal"),
        "host_rapl_paths": info.get("host_rapl_paths"),
        "cpu_energy_measurable": bool(info.get("host_rapl_paths")),
        "torch_num_threads_default": (info.get("y1") or {}).get("torch_num_threads_default"),
        "n_params": (info.get("y1") or {}).get("n_params"),
        "decoder_param_bytes": (info.get("y1") or {}).get("decoder_param_bytes"),
        "cpu_infer_error": (info.get("y1") or {}).get("cpu_infer_error"),
    }
    return {"mem": mem, "infer": infer, "checks": checks, "info": info_out}


def analyze_scale(recs: list[dict], info: dict) -> dict:
    rows = [enrich(r) for r in recs
            if r.get("experiment") in ("scale_prefill", "scale_decode")]
    out = []
    for (tag, phase, policy, f), sub in sorted(
            _group(rows, ("scale_tag", "phase", "policy", "planned_f")).items(),
            key=lambda kv: (str(kv[0][0]), str(kv[0][1]), str(kv[0][2]), float(kv[0][3] or 0))):
        entry = {
            "scale_tag": tag, "phase": phase, "policy": policy, "planned_f": f,
            "n_windows": len(sub), "precision": sub[0].get("precision"),
            "placement": sub[0].get("placement"),
            "model_id": sub[0].get("model_id"),
            "params": sub[0].get("params"),
            "r_c": sub[0].get("r_c"),
            "n_layers": sub[0].get("n_layers"),
            "n_offloaded_layers": sub[0].get("n_offloaded_layers"),
            "bytes_transferred": sub[0].get("bytes_transferred"),
            "decode_steps": sub[0].get("decode_steps"),
            "peak_memory_allocated_bytes": sub[0].get("peak_memory_allocated_bytes"),
        }
        for field in ("t_step_ms", "energy_per_step_j", "energy_per_token_j", "r_b",
                      "t_comp_iso_s", "t_transfer_iso_s", "logit_max_abs_diff",
                      "sm_clock_win_mean_mhz", "temp_win_mean_c"):
            entry[field] = _stats([r.get(field) for r in sub])
        entry["logit_valid_frac"] = (
            sum(1 for r in sub if r.get("logit_valid")) / len(sub))
        entry["t_token_ms"] = (
            _mean(entry["t_step_ms"]) / 512.0 if phase == "prefill" and entry["t_step_ms"]["mean"]
            is not None else (entry["t_step_ms"]["mean"] if phase == "decode" else None))
        out.append(entry)

    def find(tag, phase, policy, f=None):
        for r in out:
            if r["scale_tag"] == tag and r["phase"] == phase and r["policy"] == policy and \
                    (f is None or r["planned_f"] == f):
                return r
        return None

    checks: dict = {}
    tags = sorted({r["scale_tag"] for r in out})
    checks["tags"] = tags
    for tag in tags:
        res_pre = find(tag, "prefill", "resident")
        res_dec = find(tag, "decode", "resident")
        sync_pre = find(tag, "prefill", "sync_pinned", 0.5)
        ovl_pre = find(tag, "prefill", "overlap_pinned", 0.5)
        sync_dec = find(tag, "decode", "sync_pinned", 0.5)
        ovl_dec = find(tag, "decode", "overlap_pinned", 0.5)
        t = {"resident_prefill_ms": _mean(res_pre["t_step_ms"]) if res_pre else None,
             "resident_prefill_tok_ms": (_mean(res_pre["t_step_ms"]) / 512.0) if res_pre else None,
             "resident_prefill_tok_j": _mean(res_pre["energy_per_token_j"]) if res_pre else None,
             "resident_decode_ms": _mean(res_dec["t_step_ms"]) if res_dec else None,
             "resident_decode_tok_j": _mean(res_dec["energy_per_token_j"]) if res_dec else None,
             "sync_prefill_ms": _mean(sync_pre["t_step_ms"]) if sync_pre else None,
             "sync_prefill_rb": _mean(sync_pre["r_b"]) if sync_pre else None,
             "sync_prefill_transfer_ms": (_mean(sync_pre["t_transfer_iso_s"]) * 1e3) if sync_pre and sync_pre["t_transfer_iso_s"]["mean"] is not None else None,
             "overlap_prefill_ms": _mean(ovl_pre["t_step_ms"]) if ovl_pre else None,
             "sync_decode_ms": _mean(sync_dec["t_step_ms"]) if sync_dec else None,
             "sync_decode_rb": _mean(sync_dec["r_b"]) if sync_dec else None,
             "overlap_decode_ms": _mean(ovl_dec["t_step_ms"]) if ovl_dec else None,
             "placement": (res_pre or res_dec or {}).get("placement"),
             "params": (res_pre or res_dec or {}).get("params"),
             "model_id": (res_pre or res_dec or {}).get("model_id"),
             }
        if res_pre and res_dec:
            tp = t["resident_prefill_tok_ms"]
            td = t["resident_decode_ms"]
            t["phase_time_ratio"] = (td / tp) if (tp and td) else None
            ep = t["resident_prefill_tok_j"]
            ed = t["resident_decode_tok_j"]
            t["phase_energy_ratio"] = (ed / ep) if (ep and ed) else None
        if sync_pre and sync_dec:
            t["prefill_off_ratio"] = _mean(sync_pre["t_step_ms"]) / t["resident_prefill_ms"]
            t["decode_off_ratio"] = _mean(sync_dec["t_step_ms"]) / t["resident_decode_ms"]
        if ovl_dec and sync_dec:
            t["decode_overlap_speedup"] = _mean(sync_dec["t_step_ms"]) / _mean(ovl_dec["t_step_ms"])
        # ---- X6-style projection error for the offloaded prefill point ----
        if sync_pre and res_pre and t.get("params"):
            n_params = float(t["params"])
            t_comp_proj = 2.0 * n_params * PREFILL_TOKENS / F_T4_FP16
            d_bytes = float(sync_pre["bytes_transferred"] or 0)
            bw_pinned = checks.get("measured_pinned_gbs")
            if bw_pinned:
                t_xfer_proj = d_bytes / (bw_pinned * 1e9)
                t_meas = _mean(sync_pre["t_comp_iso_s"])
                t_xfer_meas = _mean(sync_pre["t_transfer_iso_s"])
                t["proj_t_comp_s"] = t_comp_proj
                t["proj_t_transfer_s"] = t_xfer_proj
                t["proj_t_comp_err_pct"] = (
                    (t_comp_proj - t_meas) / t_meas * 100.0 if t_meas else None)
                t["proj_t_transfer_err_pct"] = (
                    (t_xfer_proj - t_xfer_meas) / t_xfer_meas * 100.0
                    if t_xfer_meas else None)
                t["proj_rb"] = t_comp_proj / t_xfer_proj if t_xfer_proj > 0 else None
                t["proj_rb_err_pct"] = (
                    (t["proj_rb"] - _mean(sync_pre["r_b"])) / _mean(sync_pre["r_b"]) * 100.0
                    if (_mean(sync_pre["r_b"]) and t["proj_rb"]) else None)
        checks[tag] = t
    return {"rows": out, "checks": checks}


def analyze_gap(recs: list[dict]) -> dict:
    fp16_rows = [enrich(r) for r in recs if r.get("experiment") == "gap_fp16_prefill"]
    out16 = None
    if fp16_rows:
        out16 = {"n_windows": len(fp16_rows),
                 "t_step_ms": _stats([r.get("t_step_ms") for r in fp16_rows]),
                 "energy_per_step_j": _stats([r.get("energy_per_step_j") for r in fp16_rows]),
                 "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in fp16_rows]),
                 "logit_max_abs_diff": _stats([r.get("logit_max_abs_diff") for r in fp16_rows]),
                 "logit_valid_frac": sum(1 for r in fp16_rows if r.get("logit_valid")) / len(fp16_rows)}
    drow = [enrich(r) for r in recs if r.get("experiment") == "gap_decode"]
    dec = []
    for (policy, f), sub in sorted(_group(drow, ("policy", "planned_f")).items(),
                                   key=lambda kv: (str(kv[0][0]), float(kv[0][1] or 0))):
        dec.append({
            "policy": policy, "planned_f": f, "n_windows": len(sub),
            "r_c": sub[0].get("r_c"), "decode_steps": sub[0].get("decode_steps"),
            "t_step_ms": _stats([r.get("t_step_ms") for r in sub]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in sub]),
            "r_b": _stats([r.get("r_b") for r in sub]),
            "t_comp_iso_s": _stats([r.get("t_comp_iso_s") for r in sub]),
            "t_transfer_iso_s": _stats([r.get("t_transfer_iso_s") for r in sub]),
            "logit_max_abs_diff": _stats([r.get("logit_max_abs_diff") for r in sub]),
            "logit_valid_frac": sum(1 for r in sub if r.get("logit_valid")) / len(sub),
        })
    checks: dict = {}
    res = next((r for r in dec if r["policy"] == "resident"), None)
    if res:
        cap = [r for r in dec if r["policy"] == "sync_pinned" and (r["planned_f"] or 0) < 0.5]
        if cap:
            cap_ms = statistics.mean([_mean(r["t_step_ms"]) for r in cap])
            checks["H1_decode_residency"] = {
                "capacity_limited_mean_ms": cap_ms,
                "resident_ms": _mean(res["t_step_ms"]),
                "ratio": cap_ms / _mean(res["t_step_ms"]),
                "f_values": [r["planned_f"] for r in cap],
            }
        for pol in ("sync_pinned", "overlap_pinned"):
            for f in (0.0, 0.25, 0.5, 0.75):
                r = next((x for x in dec if x["policy"] == pol and x["planned_f"] == f), None)
                s = next((x for x in dec if x["policy"] == "sync_pinned" and x["planned_f"] == f), None)
                if r and pol == "overlap_pinned" and s:
                    checks[f"overlap_speedup_f{f}"] = (
                        _mean(s["t_step_ms"]) / _mean(r["t_step_ms"]))
        offs = [r for r in dec if r["policy"] != "resident"]
        rb = [_mean(r["r_b"]) for r in offs if _mean(r["r_b"]) is not None]
        if rb:
            checks["decode_rb_range"] = {"min": min(rb), "max": max(rb),
                                         "frac_below_one": sum(1 for v in rb if v < 1.0) / len(rb)}
        ratios = [_mean(r["t_step_ms"]) / _mean(res["t_step_ms"]) for r in offs]
        if ratios:
            checks["decode_off_ratio_range"] = {"min": min(ratios), "max": max(ratios)}
    if out16:
        checks["fp16_prefill_ms"] = _mean(out16["t_step_ms"])
        checks["fp16_prefill_tok_j"] = _mean(out16["energy_per_token_j"])
    return {"fp16_prefill": out16, "decode": dec, "checks": checks}


def analyze_batch(recs: list[dict]) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "batch_sweep"]
    out = []
    for (B, policy), sub in sorted(_group(rows, ("batch", "policy")).items(),
                                   key=lambda kv: (int(kv[0][0]), str(kv[0][1]))):
        out.append({
            "batch": B, "policy": policy, "n_windows": len(sub),
            "r_c": sub[0].get("r_c"),
            "t_step_ms": _stats([r.get("t_step_ms") for r in sub]),
            "energy_per_step_j": _stats([r.get("energy_per_step_j") for r in sub]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in sub]),
            "r_b": _stats([r.get("r_b") for r in sub]),
            "t_comp_iso_s": _stats([r.get("t_comp_iso_s") for r in sub]),
            "t_transfer_iso_s": _stats([r.get("t_transfer_iso_s") for r in sub]),
            "logit_max_abs_diff": _stats([r.get("logit_max_abs_diff") for r in sub]),
            "logit_valid_frac": sum(1 for r in sub if r.get("logit_valid")) / len(sub),
        })
    checks: dict = {}
    sync = [r for r in out if r["policy"] == "sync_pinned"]
    if sync:
        rb = [(r["batch"], _mean(r["r_b"])) for r in sync if _mean(r["r_b"]) is not None]
        xfer = [_mean(r["t_transfer_iso_s"]) for r in sync if _mean(r["t_transfer_iso_s"]) is not None]
        comp = [(r["batch"], _mean(r["t_comp_iso_s"])) for r in sync]
        checks["H1_batch_rb"] = {
            "rb_by_batch": {str(b): v for b, v in rb},
            "transfer_spread_ratio": (max(xfer) / min(xfer)) if len(xfer) > 1 else None,
            "t_comp_by_batch": {str(b): v for b, v in comp},
            "crossing_batch": next((b for b, v in sorted(rb) if v >= 1.0), None),
        }
        res = [r for r in out if r["policy"] == "resident"]
        if res:
            checks["H1_batch_rb"]["resident_step_by_batch"] = {
                str(r["batch"]): _mean(r["t_step_ms"]) for r in res}
    return {"rows": out, "checks": checks}


def analyze_kv(recs: list[dict]) -> dict:
    rows = [enrich(r) for r in recs if r.get("experiment") == "kv_sweep"]
    out = []
    for (S, policy), sub in sorted(_group(rows, ("prompt_len", "policy")).items(),
                                   key=lambda kv: (int(kv[0][0]), str(kv[0][1]))):
        out.append({
            "prompt_len": S, "policy": policy, "n_windows": len(sub),
            "r_c": sub[0].get("r_c"), "kv_bytes_per_step": sub[0].get("kv_bytes_per_step"),
            "decode_steps": sub[0].get("decode_steps"),
            "t_step_ms": _stats([r.get("t_step_ms") for r in sub]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in sub]),
            "r_b": _stats([r.get("r_b") for r in sub]),
            "logit_max_abs_diff": _stats([r.get("logit_max_abs_diff") for r in sub]),
            "logit_valid_frac": sum(1 for r in sub if r.get("logit_valid")) / len(sub),
        })
    checks: dict = {}
    for pol in ("resident", "sync_pinned"):
        sub = sorted([r for r in out if r["policy"] == pol], key=lambda r: r["prompt_len"])
        if len(sub) >= 2:
            first, last = sub[0], sub[-1]
            checks[f"kv_growth_{pol}"] = {
                "first_S": first["prompt_len"], "last_S": last["prompt_len"],
                "t_ratio": _mean(last["t_step_ms"]) / _mean(first["t_step_ms"]),
                "e_ratio": _mean(last["energy_per_token_j"]) / _mean(first["energy_per_token_j"]),
                "rb_first": _mean(first["r_b"]), "rb_last": _mean(last["r_b"]),
                "kv_bytes_last": last["kv_bytes_per_step"],
            }
    return {"rows": out, "checks": checks}


def analyze_idle(recs: list[dict], info: dict) -> dict:
    rows = [r for r in recs if r.get("experiment") == "idle_power"]
    by_dev: dict = {}
    for (dev,), sub in _group(rows, ("device_index",)).items():
        by_dev[str(dev)] = {
            "n_blocks": len(sub),
            "power_mean_w": _stats([r.get("power_mean_w") for r in sub]),
            "energy_counter_rate_w": _stats([r.get("energy_counter_rate_w") for r in sub]),
            "seconds": _stats([r.get("seconds") for r in sub]),
        }
    all_p = [r.get("power_mean_w") for r in rows if r.get("power_mean_w") is not None]
    all_rate = [r.get("energy_counter_rate_w") for r in rows
                if r.get("energy_counter_rate_w") is not None]
    checks = {
        "p_idle_by_board_w": {k: _mean(v["power_mean_w"]) for k, v in by_dev.items()},
        "p_idle_rate_by_board_w": {k: _mean(v["energy_counter_rate_w"]) for k, v in by_dev.items()},
        "p_idle_mean_w": statistics.mean(all_p) if all_p else None,
        "p_idle_rate_mean_w": statistics.mean(all_rate) if all_rate else None,
        "r4_idle_before_w": [
            e.get("power_mean_w") for e in (info.get("idle_baseline") or [])
            if e.get("where") == "before"],
    }
    return {"by_device": by_dev, "checks": checks}


def analyze_crossover(r5_idle: dict, r4_recs: list[dict], r4_info: dict) -> dict:
    """Idle-power-floor crossover law evaluated on the Round-4 X2 records."""
    x2 = [r for r in r4_recs if r.get("experiment") == "host_vs_package"]
    out_rows = []
    for (policy,), sub in sorted(_group(x2, ("policy",)).items()):
        out_rows.append({
            "policy": policy, "n_windows": len(sub),
            "t_lat_ms": _stats([(r.get("t_step_isolated_s") or r.get("t_step_s") or 0.0) * 1e3
                                for r in sub]),
            "t_thru_ms": _stats([(r.get("t_step_s") or 0.0) * 1e3 for r in sub]),
            "energy_step_j": _stats([r.get("energy_per_step_j") for r in sub]),
            "boards": sub[0].get("boards"),
            "board_energy_j": sub[0].get("board_energy_counter_j"),
        })
    checks: dict = {}
    p_idle = r5_idle["checks"].get("p_idle_mean_w")
    res = next((r for r in out_rows if r["policy"] == "resident"), None)
    dual = next((r for r in out_rows if r["policy"] == "dual_gpu_shard"), None)
    hsync = next((r for r in out_rows if r["policy"] == "host_sync_pinned"), None)
    if p_idle is None:
        return {"rows": out_rows, "checks": {"error": "idle power missing"}}
    checks["p_idle_w"] = p_idle

    def law(single, multi, label):
        if single is None or multi is None:
            return None
        t1 = _mean(single["t_lat_ms"]) / 1e3
        t2 = _mean(multi["t_lat_ms"]) / 1e3
        e1 = _mean(single["energy_step_j"])
        e2 = _mean(multi["energy_step_j"])
        k2 = len(multi.get("boards") or [0, 1]) if multi.get("boards") else 2
        e_idle1 = p_idle * t1 * max(len(single.get("boards") or [0]), 1)
        e_idle2 = p_idle * t2 * k2
        e_dyn1 = e1 - e_idle1
        e_dyn2 = e2 - e_idle2
        if e_dyn1 <= 0 or e_dyn2 <= 0:
            return {"label": label, "error": "non-positive dynamic energy"}
        phi = e_dyn1 / (p_idle * t1)
        gamma = e_dyn2 / e_dyn1
        s = t1 / t2
        # accounting decomposition with the measured dynamic energies (exact)
        pred_ratio = (e_idle2 + e_dyn2) / (e_idle1 + e_dyn1)
        denom = 1.0 - (gamma - 1.0) * phi
        s_star = (2.0 / denom) if denom > 0 else None
        # prediction with the law alone: symmetric dynamic energy (gamma = 1),
        # using only the single-board dynamic energy, the idle floor and s
        pred_ratio_g1 = (k2 * p_idle * t2 + e_dyn1) / (p_idle * t1 + e_dyn1)
        # alternative single-board reference form (2*P_idle*t2 + gamma*E_dyn1)
        pred_ratio_alt = (k2 * p_idle * t2 + gamma * e_dyn1) / (p_idle * t1 + e_dyn1)
        return {
            "label": label,
            "t1_ms": t1 * 1e3, "t2_ms": t2 * 1e3,
            "e1_j": e1, "e2_j": e2,
            "idle_share1_j": e_idle1, "idle_share2_j": e_idle2,
            "e_dyn1_j": e_dyn1, "e_dyn2_j": e_dyn2,
            "phi_dyn_over_idle": phi,
            "gamma_dyn2_over_dyn1": gamma,
            "measured_speedup": s,
            "measured_ratio_e2_e1": e2 / e1,
            "predicted_ratio_e2_e1": pred_ratio_g1,
            "accounting_ratio_with_measured_gamma": pred_ratio,
            "predicted_ratio_from_gamma": pred_ratio_alt,
            "pred_err_pct": (pred_ratio_g1 - e2 / e1) / (e2 / e1) * 100.0,
            "accounting_err_pct": (pred_ratio - e2 / e1) / (e2 / e1) * 100.0,
            "crossover_speedup_s_star": s_star,
            "crossover_speedup_s_star_gamma1": (k2 / (1.0 - (1.0 - 1.0) * phi)),
            "energy_saving_predicted": bool(s_star is not None and s > s_star),
            "measured_energy_saving": bool(e2 < e1),
            "required_gamma_at_measured_s": (
                (1.0 + phi - 2.0 / s) / phi if s > 0 else None),
        }

    if res and dual:
        checks["dual_vs_resident"] = law(res, dual, "dual_gpu_shard vs resident")
    if hsync and dual:
        checks["dual_vs_host_sync"] = law(hsync, dual, "dual_gpu_shard vs host_sync_pinned")
    return {"rows": out_rows, "checks": checks}


def analyze_boundary(r4_summary: dict, r2_summary: dict, r5_cpu: dict,
                     r4_recs: list[dict], tiers: dict,
                     compute_err_pct: float | None = None) -> dict:
    """Energy-versus-bandwidth-density boundary: measured + literature rows."""
    rows = []
    # measured GPU links from the Round-4 summary (X1, 512 MiB)
    links = {r["kind"]: r for r in (r4_summary.get("links", {}).get("measured", []) or [])
             if r.get("size_mib") == 512}
    for kind, label, cls in (
            ("d2d_same", "GPU DRAM (device-to-device copy, same board)", "on-board GDDR6"),
            ("d2d_peer", "GPU0->GPU1 over PCIe (board-to-board copy)", "board-to-board PCIe"),
            ("h2d_pinned", "Host pinned -> GPU (PCIe copy)", "host PCIe"),
            ("d2h_pinned", "GPU -> host pinned (PCIe copy)", "host PCIe")):
        r = links.get(kind)
        if not r:
            continue
        rows.append({
            "class": cls, "link": label, "basis": "measured (Round-4 X1, T4 x2)",
            "bandwidth_gbs": r.get("bandwidth_gbs"),
            "energy_gross_pj_bit": r.get("energy_gross_pj_per_bit"),
            "energy_inc_pj_bit": r.get("energy_inc_pj_per_bit"),
        })
    # Round-2 streaming rows (measured)
    stream = {r["size_mib"]: r for r in (r2_summary.get("p1_stream") or [])}
    for size, label, cls in ((4, "GPU L2-resident stream (4 MiB)", "on-chip L2 (T4)"),
                             (512, "GPU DRAM stream (512 MiB)", "on-board GDDR6")):
        r = stream.get(size)
        if not r:
            continue
        rows.append({
            "class": cls, "link": label, "basis": "measured (Round-2 T4)",
            "bandwidth_gbs": _mean(r.get("bandwidth_gbs")),
            "energy_gross_pj_bit": _mean(r.get("energy_gross_pj_per_bit")),
            "energy_inc_pj_bit": _mean(r.get("energy_incremental_pj_per_bit")),
        })
    # Round-5 host DRAM copy (measured; no host energy -> energy columns blank)
    dram = next((m for m in r5_cpu.get("mem", []) if m["size_mib"] == 512 and m["op"] == "copy"), None)
    if dram:
        rows.append({
            "class": "host DRAM (x86 CPU)", "link": "Host DRAM copy (512 MiB, numpy)",
            "basis": "measured (Round-5 Y1)",
            "bandwidth_gbs": _mean(dram["bandwidth_gbs"]),
            "energy_gross_pj_bit": None, "energy_inc_pj_bit": None,
            "note": "host RAPL absent: energy not measurable",
        })
    # literature energy references and datasheet bandwidths
    refs = (tiers.get("energy_references") or {})
    sram = refs.get("sram_pj_per_bit", {})
    hbm2 = refs.get("hbm2_pj_per_bit", {})
    dramio = refs.get("offchip_dram_pj_per_bit", {})
    rows.append({
        "class": "on-die SRAM (literature)", "link": "SRAM read, 0.16-1.6 pJ/bit (Horowitz 2014)",
        "basis": "literature", "bandwidth_gbs": None,
        "energy_gross_pj_bit": None, "energy_inc_pj_bit": None,
        "energy_lit_lo": sram.get("low"), "energy_lit_hi": sram.get("high"),
    })
    rows.append({
        "class": "on-package HBM2 (literature)", "link": "HBM2 access, 3.9 pJ/bit (O'Connor 2017)",
        "basis": "literature", "bandwidth_gbs": None,
        "energy_gross_pj_bit": None, "energy_inc_pj_bit": None,
        "energy_lit_lo": hbm2.get("value"), "energy_lit_hi": hbm2.get("value"),
    })
    rows.append({
        "class": "off-chip DRAM I/O (literature)", "link": "DRAM I/O, 10-20 pJ/bit (Horowitz 2014)",
        "basis": "literature", "bandwidth_gbs": None,
        "energy_gross_pj_bit": None, "energy_inc_pj_bit": None,
        "energy_lit_lo": dramio.get("low"), "energy_lit_hi": dramio.get("high"),
    })
    for d in (r4_summary.get("links", {}).get("datasheet", []) or []):
        rows.append({
            "class": d.get("class"), "link": d.get("label") + " (datasheet peak, projection)",
            "basis": "datasheet (projection)", "bandwidth_gbs": d.get("bandwidth_gbs"),
            "energy_gross_pj_bit": None, "energy_inc_pj_bit": None,
            "note": "per-bit energy not assumed",
        })
    # derived: time and energy for one 14 GB fp16 7B weight pass
    for r in rows:
        bw = r.get("bandwidth_gbs")
        r["time_14gb_ms"] = (WEIGHT_PASS_BYTES / (bw * 1e9) * 1e3) if bw else None
        e_bits = WEIGHT_PASS_BYTES * 8.0
        if r.get("energy_inc_pj_bit") is not None:
            r["energy_14gb_inc_j"] = e_bits * r["energy_inc_pj_bit"] * 1e-12
        if r.get("energy_gross_pj_bit") is not None:
            r["energy_14gb_gross_j"] = e_bits * r["energy_gross_pj_bit"] * 1e-12
        if r.get("energy_lit_lo") is not None:
            r["energy_14gb_lit_lo_j"] = e_bits * r["energy_lit_lo"] * 1e-12
            r["energy_14gb_lit_hi_j"] = e_bits * r["energy_lit_hi"] * 1e-12
    checks: dict = {}
    hbm_pj = hbm2.get("value")
    h2d = links.get("h2d_pinned")
    peer = links.get("d2d_peer")
    if hbm_pj and h2d:
        inc = h2d.get("energy_inc_pj_per_bit")
        gross = h2d.get("energy_gross_pj_per_bit")
        checks["Y5_H1_host_vs_hbm2"] = {
            "hbm2_pj_bit": hbm_pj,
            "host_pinned_inc_pj_bit": inc, "host_pinned_gross_pj_bit": gross,
            "ratio_inc": (inc / hbm_pj) if inc else None,
            "ratio_gross": (gross / hbm_pj) if gross else None,
            "peer_inc_pj_bit": peer.get("energy_inc_pj_per_bit") if peer else None,
            "peer_gross_pj_bit": peer.get("energy_gross_pj_per_bit") if peer else None,
            "peer_ratio_inc": (peer.get("energy_inc_pj_per_bit") / hbm_pj) if (peer and peer.get("energy_inc_pj_per_bit")) else None,
            "peer_ratio_gross": (peer.get("energy_gross_pj_per_bit") / hbm_pj) if (peer and peer.get("energy_gross_pj_per_bit")) else None,
            "hbm2_14gb_j": WEIGHT_PASS_BYTES * 8.0 * hbm_pj * 1e-12,
            "host_14gb_inc_j": WEIGHT_PASS_BYTES * 8.0 * inc * 1e-12 if inc else None,
            "host_14gb_gross_j": WEIGHT_PASS_BYTES * 8.0 * gross * 1e-12 if gross else None,
        }
        hbm3e = next((d for d in (r4_summary.get("links", {}).get("datasheet", []) or [])
                      if d.get("id") == "hbm3e_h200"), None)
        if hbm3e:
            checks["Y5_H1_host_vs_hbm2"]["hbm3e_time_14gb_ms"] = (
                WEIGHT_PASS_BYTES / (hbm3e["bandwidth_gbs"] * 1e9) * 1e3)
        if inc:
            checks["Y5_H1_host_vs_hbm2"]["host_time_14gb_ms"] = (
                WEIGHT_PASS_BYTES / (((h2d.get("bandwidth_gbs") or 0)) * 1e9) * 1e3)
    # measured-efficiency correction of the X6 70B thresholds: the datasheet
    # compute term 2N/F is scaled by the measured compute-time ratio at the
    # 6.7B checkpoint (1 + proj_err/100); clearly a corrected projection
    if compute_err_pct is not None:
        factor = 1.0 + compute_err_pct / 100.0
        if factor > 0:
            dm = (r4_summary.get("design_map") or {}).get("rows", [])
            r70p = next((x for x in dm if x.get("model_b") == 70.0
                         and x.get("capacity") == "H100 80 GB"
                         and x.get("phase") == "prefill-512"), None)
            r70d = next((x for x in dm if x.get("model_b") == 70.0
                         and x.get("capacity") == "H100 80 GB"
                         and x.get("phase") == "decode-1"), None)
            corr = {"compute_ratio_measured_over_projected": factor,
                    "basis": "measured 6.7B compute-time projection error"}
            if r70p and r70p.get("b_star_gbs"):
                corr["seventy_h100_prefill_bstar_corr_gbs"] = r70p["b_star_gbs"] * factor
            if r70d and r70d.get("b_star_gbs"):
                corr["seventy_h100_decode_bstar_corr_gbs"] = r70d["b_star_gbs"] * factor
            checks["X6_compute_correction"] = corr
    return {"rows": rows, "checks": checks}


def analyze(recs: list[dict], info: dict, r4_recs: list[dict] | None = None,
            r4_info: dict | None = None, r4_summary: dict | None = None,
            r2_summary: dict | None = None, tiers: dict | None = None) -> dict:
    r4_recs = r4_recs or []
    r4_info = r4_info or {}
    r4_summary = r4_summary or {}
    r2_summary = r2_summary or {}
    tiers = tiers or {}
    idle = analyze_idle(recs, info)
    cpu = analyze_cpu(recs, info)
    scale = analyze_scale(recs, info)
    # measured pinned host bandwidth from Round-4 X1 (for the projection test)
    pinned = None
    for r in (r4_summary.get("links", {}).get("measured", []) or []):
        if r.get("kind") == "h2d_pinned" and r.get("size_mib") == 512:
            pinned = r.get("bandwidth_gbs")
    if pinned:
        scale["checks"]["measured_pinned_gbs"] = pinned
        # re-run projection values now that the measured link is known
        for tag in scale["checks"].get("tags", []):
            t = scale["checks"][tag]
            if t.get("sync_prefill_ms") is None:
                continue
            row = next((r for r in scale["rows"] if r["scale_tag"] == tag
                        and r["phase"] == "prefill" and r["policy"] == "sync_pinned"), None)
            res = next((r for r in scale["rows"] if r["scale_tag"] == tag
                        and r["phase"] == "prefill" and r["policy"] == "resident"), None)
            if not row or not res or not t.get("params"):
                continue
            n_params = float(t["params"])
            t_comp_proj = 2.0 * n_params * PREFILL_TOKENS / F_T4_FP16
            d_bytes = float(row["bytes_transferred"] or 0)
            t_xfer_proj = d_bytes / (pinned * 1e9)
            t_meas = _mean(row["t_comp_iso_s"])
            t_xfer_meas = _mean(row["t_transfer_iso_s"])
            if t_meas and t_xfer_meas:
                t["proj_t_comp_s"] = t_comp_proj
                t["proj_t_transfer_s"] = t_xfer_proj
                t["proj_t_comp_err_pct"] = (t_comp_proj - t_meas) / t_meas * 100.0
                t["proj_t_transfer_err_pct"] = (t_xfer_proj - t_xfer_meas) / t_xfer_meas * 100.0
                t["proj_rb"] = t_comp_proj / t_xfer_proj if t_xfer_proj > 0 else None
                if _mean(row["r_b"]):
                    t["proj_rb_err_pct"] = (
                        (t["proj_rb"] - _mean(row["r_b"])) / _mean(row["r_b"]) * 100.0)
    gap = analyze_gap(recs)
    batch = analyze_batch(recs)
    kv = analyze_kv(recs)
    cross = analyze_crossover(idle, r4_recs, r4_info)
    compute_err = None
    for tag in scale["checks"].get("tags", []):
        t = scale["checks"][tag]
        if t.get("proj_t_comp_err_pct") is not None:
            compute_err = t["proj_t_comp_err_pct"]
    boundary = analyze_boundary(r4_summary, r2_summary, cpu, r4_recs, tiers,
                                compute_err_pct=compute_err)
    return {
        "provenance": {
            "session": R5_SESSIONS[0],
            "source": f"code/results/gpu_energy_r5/records_{R5_SESSIONS[0]}.jsonl",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "device": info.get("device_name"),
            "driver": info.get("nvml_driver_version"),
            "script_sha256": info.get("script_sha256"),
            "protocol": info.get("protocol"),
            "started_utc": info.get("started_utc"),
            "finished_utc": info.get("finished_utc"),
            "gpu_count": info.get("gpu_count"),
            "power_limit_w": info.get("power_limit_w"),
            "cpu": info.get("cpu"),
            "host_rapl_paths": info.get("host_rapl_paths"),
            "x3_events": info.get("capability", {}).get("nvidia_smi_attempts"),
        },
        "cpu": cpu,
        "scale": scale,
        "gap": gap,
        "batch": batch,
        "kv": kv,
        "idle": idle,
        "crossover": cross,
        "boundary": boundary,
    }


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


def latex_macros(summary: dict) -> str:
    lines = ["% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit."]
    macros: dict[str, str] = {}

    def put(name, value):
        if value is not None:
            macros[name] = str(value)

    cpu = summary["cpu"]
    cchk = cpu["checks"]
    dram = next((m for m in cpu["mem"] if m["size_mib"] == 512 and m["op"] == "copy"), None)
    l3 = next((m for m in cpu["mem"] if m["size_mib"] == 8 and m["op"] == "copy"), None)
    if dram:
        put("GpuRFiveCpuDramBw", _fmt(_mean(dram["bandwidth_gbs"]), 1))
    if l3:
        put("GpuRFiveCpuLThreeBw", _fmt(_mean(l3["bandwidth_gbs"]), 1))
    pres = [i for i in cpu["infer"] if i["phase"] == "prefill"]
    if pres:
        p_default = next((i for i in pres if i["threads"] not in (1, "1")), pres[-1])
        p_one = next((i for i in pres if i["threads"] in (1, "1")), None)
        put("GpuRFiveCpuPrefillMs", _fmt(_mean(p_default["t_step_ms"]), 1))
        put("GpuRFiveCpuPrefillTokMs", _fmt(_mean(p_default["t_token_ms"]), 2))
        put("GpuRFiveCpuPrefillAchievedBw", _fmt(_mean(p_default["achieved_weight_bw_gbs"]), 1))
        if p_one:
            put("GpuRFiveCpuPrefillOneMs", _fmt(_mean(p_one["t_step_ms"]), 1))
    dec = next((i for i in cpu["infer"] if i["phase"] == "decode"), None)
    if dec:
        put("GpuRFiveCpuDecodeTokMs", _fmt(_mean(dec["t_token_ms"]), 1))
        put("GpuRFiveCpuDecodeTokJ", "not measured")
    h1 = cchk.get("H1_cpu_stream_bound")
    if h1 and h1.get("fraction_of_dram") is not None:
        put("GpuRFiveCpuBwFrac", _fmt(h1["fraction_of_dram"], 2))
    put("GpuRFiveCpuDecodeBwFrac", _fmt(cchk.get("decode_dram_fraction"), 2))
    if dec:
        put("GpuRFiveCpuDecodeAchievedBw", _fmt(_mean(dec["achieved_weight_bw_gbs"]), 1))
    put("GpuRFiveCpuThreads", str(cpu["info"].get("logical_cpus") or "---"))
    put("GpuRFiveCpuEnergyMeasurable", "yes" if cpu["info"].get("cpu_energy_measurable") else "no")
    if cpu["info"].get("l3_cache_size"):
        put("GpuRFiveCpuLThreeSize", str(cpu["info"]["l3_cache_size"]))

    sc = summary["scale"]["checks"]
    for tag, prefix in (("opt2p7b", "TwoSeven"), ("opt6p7b", "SixSeven"),
                        ("qwen2p5_7b", "QwenSeven"), ("qwen2p5_3b", "QwenThree")):
        t = sc.get(tag)
        if not t:
            continue
        put(f"GpuRFive{prefix}Params", f"{float(t['params']) / 1e9:.2f}" if t.get("params") else None)
        put(f"GpuRFive{prefix}PrefillMs", _fmt(t.get("resident_prefill_ms"), 1))
        put(f"GpuRFive{prefix}PrefillTokMs", _fmt(t.get("resident_prefill_tok_ms"), 2))
        put(f"GpuRFive{prefix}PrefillTokJ", _fmt(t.get("resident_prefill_tok_j"), 3))
        put(f"GpuRFive{prefix}DecodeMs", _fmt(t.get("resident_decode_ms"), 1))
        put(f"GpuRFive{prefix}DecodeTokJ", _fmt(t.get("resident_decode_tok_j"), 3))
        put(f"GpuRFive{prefix}OffPrefillMs", _fmt(t.get("sync_prefill_ms"), 1))
        put(f"GpuRFive{prefix}OffRb", _fmt(t.get("sync_prefill_rb"), 2))
        put(f"GpuRFive{prefix}OffDecodeMs", _fmt(t.get("sync_decode_ms"), 1))
        put(f"GpuRFive{prefix}Placement", t.get("placement"))
        put(f"GpuRFive{prefix}PhaseRatio", _fmt(t.get("phase_time_ratio"), 1))
        put(f"GpuRFive{prefix}CompProjErr", _fmt(t.get("proj_t_comp_err_pct"), 0))
        put(f"GpuRFive{prefix}TransferProjErr", _fmt(t.get("proj_t_transfer_err_pct"), 0))
        put(f"GpuRFive{prefix}RbProjErr", _fmt(t.get("proj_rb_err_pct"), 0))
        put(f"GpuRFive{prefix}ProjRb", _fmt(t.get("proj_rb"), 2))
    gap = summary["gap"]
    gchk = gap["checks"]
    put("GpuRFiveGapFpSixPrefillMs", _fmt(gchk.get("fp16_prefill_ms"), 1))
    put("GpuRFiveGapFpSixTokJ", _fmt(gchk.get("fp16_prefill_tok_j"), 3))
    h1g = gchk.get("H1_decode_residency")
    if h1g:
        put("GpuRFiveGapDecCapRatio", _fmt(h1g["ratio"], 1))
    put("GpuRFiveGapDecOvlSpeedup", _fmt(gchk.get("overlap_speedup_f0.25"), 2))
    put("GpuRFiveGapDecOvlSpeedupHalf", _fmt(gchk.get("overlap_speedup_f0.5"), 2))
    rb = gchk.get("decode_rb_range")
    if rb:
        put("GpuRFiveGapDecRbMin", _fmt(rb["min"], 2))
        put("GpuRFiveGapDecRbMax", _fmt(rb["max"], 2))
    bchk = summary["batch"]["checks"].get("H1_batch_rb")
    if bchk:
        put("GpuRFiveBatchRbOne", _fmt(bchk["rb_by_batch"].get("1"), 2))
        put("GpuRFiveBatchRbEight", _fmt(bchk["rb_by_batch"].get("8"), 2))
        put("GpuRFiveBatchCross", str(bchk.get("crossing_batch") or "none"))
        put("GpuRFiveBatchTransferSpread", _fmt(bchk.get("transfer_spread_ratio"), 2))
    kchk = summary["kv"]["checks"]
    for pol, tag in (("resident", "Res"), ("sync_pinned", "Sync")):
        k = kchk.get(f"kv_growth_{pol}")
        if k:
            put(f"GpuRFiveKv{tag}Ratio", _fmt(k["t_ratio"], 2))
            put(f"GpuRFiveKv{tag}LastRb", _fmt(k["rb_last"], 2))
            put(f"GpuRFiveKv{tag}ERatio", _fmt(k["e_ratio"], 2))
    ichk = summary["idle"]["checks"]
    put("GpuRFiveIdleW", _fmt(ichk.get("p_idle_mean_w"), 1))
    cchk2 = summary["crossover"]["checks"]
    d = cchk2.get("dual_vs_resident")
    if d and "error" not in d:
        put("GpuRFiveCrossMeasSpeedup", _fmt(d["measured_speedup"], 2))
        put("GpuRFiveCrossSStar", _fmt(d["crossover_speedup_s_star"], 2))
        put("GpuRFiveCrossPredRatio", _fmt(d["predicted_ratio_e2_e1"], 2))
        put("GpuRFiveCrossMeasRatio", _fmt(d["measured_ratio_e2_e1"], 2))
        put("GpuRFiveCrossPredErrPct", _fmt(d["pred_err_pct"], 1))
        put("GpuRFiveCrossPhi", _fmt(d["phi_dyn_over_idle"], 2))
        put("GpuRFiveCrossGamma", _fmt(d["gamma_dyn2_over_dyn1"], 2))
        put("GpuRFiveCrossIdleShareOne", _fmt(d["idle_share1_j"], 2))
    hs = cchk2.get("dual_vs_host_sync")
    if hs and "error" not in hs:
        put("GpuRFiveCrossHostMeasRatio", _fmt(hs["measured_ratio_e2_e1"], 2))
        put("GpuRFiveCrossHostPredRatio", _fmt(hs["predicted_ratio_e2_e1"], 2))
        put("GpuRFiveCrossHostSStar", _fmt(hs["crossover_speedup_s_star"], 2))
    b = summary["boundary"]["checks"].get("Y5_H1_host_vs_hbm2")
    if b:
        put("GpuRFiveBoundHbmPj", _fmt(b.get("hbm2_pj_bit"), 2))
        put("GpuRFiveBoundHostIncPj", _fmt(b.get("host_pinned_inc_pj_bit"), 1))
        put("GpuRFiveBoundHostGrossPj", _fmt(b.get("host_pinned_gross_pj_bit"), 0))
        put("GpuRFiveBoundPeerIncPj", _fmt(b.get("peer_inc_pj_bit"), 1))
        put("GpuRFiveBoundPeerGrossPj", _fmt(b.get("peer_gross_pj_bit"), 0))
        put("GpuRFiveBoundHostRatioInc", _fmt(b.get("ratio_inc"), 0))
        put("GpuRFiveBoundHostRatioGross", _fmt(b.get("ratio_gross"), 0))
        put("GpuRFiveBoundPeerRatioInc", _fmt(b.get("peer_ratio_inc"), 0))
        put("GpuRFiveBoundHbmJ", _fmt(b.get("hbm2_14gb_j"), 2))
        put("GpuRFiveBoundHostJ", _fmt(b.get("host_14gb_inc_j"), 1))
        put("GpuRFiveBoundHostGrossJ", _fmt(b.get("host_14gb_gross_j"), 0))
        put("GpuRFiveBoundHbmMs", _fmt(b.get("hbm3e_time_14gb_ms"), 1))
        put("GpuRFiveBoundHostMs", _fmt(b.get("host_time_14gb_ms"), 0))
    cc = summary["boundary"]["checks"].get("X6_compute_correction")
    if cc:
        put("GpuRFiveMapCorrectFactor", _fmt(cc.get("compute_ratio_measured_over_projected"), 2))
        put("GpuRFiveMapSeventyPrefillBstarCorr", _fmt(cc.get("seventy_h100_prefill_bstar_corr_gbs"), 0))
        put("GpuRFiveMapSeventyDecodeBstarCorr", _fmt(cc.get("seventy_h100_decode_bstar_corr_gbs"), 0))

    for k in sorted(macros):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    return "\n".join(lines) + "\n"


def _header(name: str, colspec: str, caption: str) -> list[str]:
    return [
        f"% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        f"{caption} \\\\",
        "\\midrule",
    ]


def table_cpu(summary: dict) -> str:
    cpu = summary["cpu"]
    lines = _header("cpu", "llrrr",
                    "Unit & Op / phase & MiB / threads & BW (GB/s) or $T$ (ms) & --- \\\\")
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Unit & Op / phase & Size / thr. & BW (GB/s) & $T$ (ms) \\\\",
        "\\midrule",
    ]
    for m in cpu["mem"]:
        lines.append(
            f"Host DRAM & {m['op']} & {m['size_mib']} MiB & "
            f"{_fmt(_mean(m['bandwidth_gbs']), 1)} & --- \\\\")
    for i in cpu["infer"]:
        t_ms = (_mean(i["t_step_ms"]) if i["phase"] == "prefill"
                else _mean(i["t_token_ms"]))
        lines.append(
            f"CPU OPT-350M & {i['phase']} & {i['threads']} thr & "
            f"{_fmt(_mean(i['achieved_weight_bw_gbs']), 1)} & {_fmt(t_ms, 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_scale(summary: dict) -> str:
    rows = summary["scale"]["rows"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{lllrrrrr}",
        "\\toprule",
        "Checkpoint & Phase & Policy & $R_C$ & $R_B$ & $T$ (ms) & J/token & $\\max|\\Delta|$ \\\\",
        "\\midrule",
    ]
    for r in rows:
        if r["phase"] == "decode" and r["policy"] == "overlap_pinned":
            pass
        lines.append(
            f"{r['model_id']} & {r['phase']} & {r['policy'].replace('_', chr(92) + '_')} & "
            f"{_fmt(r['r_c'], 2)} & {_fmt(_mean(r['r_b']), 2)} & "
            f"{_fmt(_mean(r['t_step_ms']), 1)} & "
            f"{_fmt(_mean(r['energy_per_token_j']), 3)} & "
            f"{_fmt(_mean(r['logit_max_abs_diff']), 3)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_gap(summary: dict) -> str:
    gap = summary["gap"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Point & $f$ & $R_C$ & $R_B$ & $T$ (ms/token) & J/token \\\\",
        "\\midrule",
    ]
    fp16 = gap.get("fp16_prefill")
    if fp16:
        lines.append(
            f"OPT-1.3B fp16 resident prefill & 1.00 & 1.00 & --- & "
            f"{_fmt(_mean(fp16['t_step_ms']) / 512.0, 2)} & "
            f"{_fmt(_mean(fp16['energy_per_token_j']), 3)} \\\\")
    for r in gap["decode"]:
        lines.append(
            f"OPT-1.3B fp32 decode {r['policy'].replace('_', chr(92) + '_')} & {_fmt(r['planned_f'], 2)} & "
            f"{_fmt(r['r_c'], 2)} & {_fmt(_mean(r['r_b']), 2)} & "
            f"{_fmt(_mean(r['t_step_ms']), 1)} & "
            f"{_fmt(_mean(r['energy_per_token_j']), 3)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_batch(summary: dict) -> str:
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{rlrrrrr}",
        "\\toprule",
        "$B$ & Policy & $R_C$ & $R_B$ & $T_{\\mathrm{comp}}$ (ms) & $T$ (ms) & J/token \\\\",
        "\\midrule",
    ]
    for r in summary["batch"]["rows"]:
        lines.append(
            f"{r['batch']} & {r['policy'].replace('_', chr(92) + '_')} & {_fmt(r['r_c'], 2)} & "
            f"{_fmt(_mean(r['r_b']), 2)} & {_fmt((_mean(r['t_comp_iso_s']) or 0) * 1e3, 1)} & "
            f"{_fmt(_mean(r['t_step_ms']), 1)} & "
            f"{_fmt(_mean(r['energy_per_token_j']), 4)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_kv(summary: dict) -> str:
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{rlrrrrr}",
        "\\toprule",
        "$S$ & Policy & KV MB/step & $R_B$ & $T$ (ms/token) & J/token & $\\max|\\Delta|$ \\\\",
        "\\midrule",
    ]
    for r in summary["kv"]["rows"]:
        kvmb = (r["kv_bytes_per_step"] or 0) / 1e6
        lines.append(
            f"{r['prompt_len']} & {r['policy'].replace('_', chr(92) + '_')} & {kvmb:.1f} & "
            f"{_fmt(_mean(r['r_b']), 2)} & {_fmt(_mean(r['t_step_ms']), 1)} & "
            f"{_fmt(_mean(r['energy_per_token_j']), 4)} & "
            f"{_fmt(_mean(r['logit_max_abs_diff']), 3)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_crossover(summary: dict) -> str:
    ichk = summary["idle"]["checks"]
    c = summary["crossover"]["checks"]
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Evaluation & $s=T_1/T_2$ & $\\phi$ & $\\gamma$ & pred.\\ $E_2/E_1$ & meas.\\ $E_2/E_1$ & $s^*$ \\\\",
        "\\midrule",
    ]
    for key, label in (("dual_vs_resident", "Dual vs resident"),
                       ("dual_vs_host_sync", "Dual vs host sync")):
        d = c.get(key)
        if d and "error" not in d:
            lines.append(
                f"{label} & {_fmt(d['measured_speedup'], 2)} & "
                f"{_fmt(d['phi_dyn_over_idle'], 2)} & {_fmt(d['gamma_dyn2_over_dyn1'], 2)} & "
                f"{_fmt(d['predicted_ratio_e2_e1'], 2)} & "
                f"{_fmt(d['measured_ratio_e2_e1'], 2)} & "
                f"{_fmt(d['crossover_speedup_s_star'], 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def table_boundary(summary: dict) -> str:
    short_cls = {
        "on-board GDDR6": "GDDR6 (board)",
        "board-to-board PCIe": "PCIe board-board",
        "host PCIe": "PCIe host",
        "on-chip L2 (T4)": "L2 (T4)",
        "host DRAM (x86 CPU)": "Host DRAM",
        "on-die SRAM (literature)": "On-die SRAM",
        "on-package HBM2 (literature)": "HBM2 (on-pkg)",
        "off-chip DRAM I/O (literature)": "DRAM I/O",
        "on-package HBM3": "HBM3 (on-pkg)",
        "on-package HBM3e": "HBM3e (on-pkg)",
        "package-to-package NVLink": "NVLink",
        "host/slot PCIe": "PCIe slot",
        "edge LPDDR5": "LPDDR5",
    }
    short_link = {
        "GPU DRAM (device-to-device copy, same board)": "D2D same board",
        "GPU0->GPU1 over PCIe (board-to-board copy)": "GPU0$\\to$GPU1",
        "Host pinned -> GPU (PCIe copy)": "Host pinned$\\to$GPU",
        "GPU -> host pinned (PCIe copy)": "GPU$\\to$host pinned",
        "GPU L2-resident stream (4 MiB)": "4 MiB stream",
        "GPU DRAM stream (512 MiB)": "512 MiB stream",
        "Host DRAM copy (512 MiB, numpy)": "512 MiB copy",
        "SRAM read, 0.16-1.6 pJ/bit (Horowitz 2014)": "Horowitz 2014",
        "HBM2 access, 3.9 pJ/bit (O'Connor 2017)": "O'Connor 2017",
        "DRAM I/O, 10-20 pJ/bit (Horowitz 2014)": "Horowitz 2014",
    }
    short_ds = {
        "HBM3 (H100 SXM, 80 GB)": "H100 HBM3 80 GB",
        "HBM3e (H200 SXM, 141 GB)": "H200 HBM3e 141 GB",
        "HBM3 (MI300X, 192 GB)": "MI300X HBM3 192 GB",
        "NVLink 4 (H100, per GPU)": "NVLink 4 (H100)",
        "PCIe Gen5 x16 (unidirectional)": "PCIe Gen5 x16",
        "PCIe Gen4 x16 (unidirectional)": "PCIe Gen4 x16",
        "LPDDR5 (Jetson AGX Orin 64 GB)": "Jetson Orin 64 GB",
    }
    lines = [
        "% Generated by code/experiments/analyze_gpu_energy_r5.py; do not edit.",
        "\\begin{tabular}{@{}lrrrrl@{}}",
        "\\toprule",
        "Tier / link & BW (GB/s) & pJ/bit & $t_{14}$ (ms) & $E_{14}$ (J) & Basis \\\\",
        "\\midrule",
    ]
    for r in summary["boundary"]["rows"]:
        bw = _fmt(r.get("bandwidth_gbs"), 1)
        e = r.get("energy_inc_pj_bit")
        if e is not None and r.get("energy_gross_pj_bit") is not None:
            es = f"{e:.1f}/{r['energy_gross_pj_bit']:.0f}"
        elif e is not None:
            es = f"{e:.1f}"
        elif r.get("energy_lit_lo") is not None:
            lo, hi = r["energy_lit_lo"], r["energy_lit_hi"]
            es = f"{lo:.2g}" if lo == hi else f"{lo:.2g}-{hi:.2g}"
        else:
            es = "---"
        en = r.get("energy_14gb_inc_j")
        if en is not None and r.get("energy_14gb_gross_j") is not None:
            ens = f"{en:.1f}/{r['energy_14gb_gross_j']:.0f}"
        elif en is not None:
            ens = f"{en:.1f}"
        elif r.get("energy_14gb_lit_lo_j") is not None:
            lo_j, hi_j = r["energy_14gb_lit_lo_j"], r["energy_14gb_lit_hi_j"]
            ens = (f"{lo_j:.2f}" if abs(hi_j - lo_j) <= 1e-9 * max(lo_j, 1e-12)
                   else f"{lo_j:.2f}-{hi_j:.1f}")
        else:
            ens = "---"
        basis = "measured" if str(r.get("basis", "")).startswith("measured") else (
            "literature" if r.get("basis") == "literature" else "datasheet proj.")
        cls = short_cls.get(r.get("class"), r.get("class"))
        lk = short_link.get(r.get("link"))
        if lk is None:
            lk = str(r.get("link", "")).replace(" (datasheet peak, projection)", "")
            lk = short_ds.get(lk, lk)
        lines.append(
            f"{cls}: {lk} & {bw} & {es} & "
            f"{_fmt(r.get('time_14gb_ms'), 1)} & {ens} & {basis} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=R5_RESULTS)
    ap.add_argument("--r4-results", type=Path, default=R4_RESULTS)
    ap.add_argument("--r2-summary", type=Path, default=R2_SUMMARY)
    ap.add_argument("--tiers", type=Path, default=TIERS)
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    ap.add_argument("--cpu-table", type=Path, default=DEFAULT_CPU_TABLE)
    ap.add_argument("--scale-table", type=Path, default=DEFAULT_SCALE_TABLE)
    ap.add_argument("--gap-table", type=Path, default=DEFAULT_GAP_TABLE)
    ap.add_argument("--batch-table", type=Path, default=DEFAULT_BATCH_TABLE)
    ap.add_argument("--kv-table", type=Path, default=DEFAULT_KV_TABLE)
    ap.add_argument("--crossover-table", type=Path, default=DEFAULT_CROSSOVER_TABLE)
    ap.add_argument("--boundary-table", type=Path, default=DEFAULT_BOUNDARY_TABLE)
    args = ap.parse_args()

    recs: list[dict] = []
    for sess in R5_SESSIONS:
        recs += load_jsonl(args.results / f"records_{sess}.jsonl")
    info_path = args.results / f"run_info_{R5_SESSIONS[0]}.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    r4_recs = load_jsonl(args.r4_results / f"records_{R4_SESSION}.jsonl")
    r4_info_path = args.r4_results / f"run_info_{R4_SESSION}.json"
    r4_info = json.loads(r4_info_path.read_text(encoding="utf-8")) if r4_info_path.exists() else {}
    r4_summary_path = args.r4_results / "summary.json"
    r4_summary = json.loads(r4_summary_path.read_text(encoding="utf-8")) if r4_summary_path.exists() else {}
    r2_summary = json.loads(args.r2_summary.read_text(encoding="utf-8")) if args.r2_summary.exists() else {}
    tiers = json.loads(args.tiers.read_text(encoding="utf-8")) if args.tiers.exists() else {}

    summary = analyze(recs, info, r4_recs=r4_recs, r4_info=r4_info,
                      r4_summary=r4_summary, r2_summary=r2_summary, tiers=tiers)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    args.tex.write_text(latex_macros(summary), encoding="utf-8")
    args.cpu_table.write_text(table_cpu(summary), encoding="utf-8")
    args.scale_table.write_text(table_scale(summary), encoding="utf-8")
    args.gap_table.write_text(table_gap(summary), encoding="utf-8")
    args.batch_table.write_text(table_batch(summary), encoding="utf-8")
    args.kv_table.write_text(table_kv(summary), encoding="utf-8")
    args.crossover_table.write_text(table_crossover(summary), encoding="utf-8")
    args.boundary_table.write_text(table_boundary(summary), encoding="utf-8")
    print(f"wrote {args.results / 'summary.json'} ({len(recs)} records)")
    print(f"wrote {args.tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
