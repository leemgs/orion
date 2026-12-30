#!/usr/bin/env python3
"""Analyze the preregistered Round-6 measurements (Tesla T4 x2, second session).

Reads the committed raw per-window records only
(``code/results/gpu_energy_r6/records_r6_t4.jsonl`` and ``run_info_r6_t4.json``),
plus the committed Round-4 and Round-5 records/summaries (for the unified
cross-architecture design law Z1 evaluated on all measured operating points),
and writes

  * ``code/results/gpu_energy_r6/summary.json``
  * ``paper/generated_gpu_energy_r6.tex``                  (main macros)
  * ``paper/generated_gpu_energy_r6_law_table.tex``        (SI: Z1 LOMO/LORO)
  * ``paper/generated_gpu_energy_r6_boundary_table.tex``   (SI: Z1 f* boundary)
  * ``paper/generated_gpu_energy_r6_kv_batch_table.tex``   (SI: Z2 grid)
  * ``paper/generated_gpu_energy_r6_family_table.tex``     (SI: Z3a Qwen family)
  * ``paper/generated_gpu_energy_r6_repeat_table.tex``     (SI: Z3b repeat)
  * ``paper/figures/orion_design_law.png``                 (main Fig. 1)

Nothing here measures anything; every measured number comes from the committed
raw records. Literature and datasheet constants (HBM2 pJ/bit, HBM3e bandwidth,
datasheet peak FLOPS) are labelled as such and never counted as measurements.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R6_RESULTS = ROOT / "code/results/gpu_energy_r6"
R5_RESULTS = ROOT / "code/results/gpu_energy_r5"
R4_RESULTS = ROOT / "code/results/gpu_energy_r4"
R2_SUMMARY = ROOT / "code/results/gpu_energy/summary.json"
TIERS = ROOT / "code/results/hardware_context/hardware_tiers.json"
DEFAULT_TEX = ROOT / "paper/generated_gpu_energy_r6.tex"
DEFAULT_LAW_TABLE = ROOT / "paper/generated_gpu_energy_r6_law_table.tex"
DEFAULT_BOUNDARY_TABLE = ROOT / "paper/generated_gpu_energy_r6_boundary_table.tex"
DEFAULT_KV_TABLE = ROOT / "paper/generated_gpu_energy_r6_kv_batch_table.tex"
DEFAULT_FAMILY_TABLE = ROOT / "paper/generated_gpu_energy_r6_family_table.tex"
DEFAULT_REPEAT_TABLE = ROOT / "paper/generated_gpu_energy_r6_repeat_table.tex"
DEFAULT_FIG = ROOT / "paper/figures/orion_design_law.png"

BOOTSTRAP_SEED = 20261224
BOOTSTRAP_RESAMPLES = 10000

R7_RESULTS = ROOT / "code/results/gpu_energy_r7"
DEFAULT_R7_SMOKE = ROOT / "paper/generated_gpu_energy_r7.tex"
DEFAULT_R7_CLOCK_TABLE = ROOT / "paper/generated_gpu_energy_r7_clock_table.tex"
DEFAULT_R7_BOUNDARY_TABLE = ROOT / "paper/generated_gpu_energy_r7_boundary_table.tex"
DEFAULT_R7_FAMILY_TABLE = ROOT / "paper/generated_gpu_energy_r7_family_table.tex"
DEFAULT_CLOCK_FIG = ROOT / "paper/figures/orion_clock_law.png"

R6_SESSION = "r6_t4"
R5_SESSION = "r5_t4"
R4_SESSION = "r4_t4"
R7_SESSION = "r7_t4"

# Round-7 clock-aware law constants (preregistered: gpu_energy_r7_protocol.md)
F_REF_CLOCK_MHZ = 1590.0          # observed maximum in-window SM clock on this board
CLOCK_GAMMA_FIXED = 2.0           # DVFS: dynamic energy per event ~ V^2 ~ f^2
GAMMA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
ALPHA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)

# Datasheet peak (T4): labelled as datasheet in the text
F_PEAK = {"fp16": 65.0e12, "fp32": 8.1e12}
# Round-4 X1 measured pinned host->device bandwidth (512 MiB), bytes/s
B_SLOW_FALLBACK = 12.34e9
# Round-2/3 measured device streaming bandwidth (512 MiB), bytes/s
B_FAST_FALLBACK = 277.2e9

# literature / datasheet constants for the energy-bandwidth boundary panel
E_HBM2_PJ_BIT = 3.9
E_SRAM_PJ_BIT = (0.16, 1.6)
E_DRAM_IO_PJ_BIT = (20.0, 40.0)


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
    return {"n": len(vals), "mean": statistics.mean(vals),
            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "ci_lo": lo, "ci_hi": hi, "min": min(vals), "max": max(vals)}


def _mean(stat):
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


def _window_agg(rs: list[dict], key: str, fn) -> float | None:
    vals = []
    for r in rs:
        v = r.get(key)
        if isinstance(v, list) and v:
            vals.extend([x for x in v if x is not None])
        elif isinstance(v, (int, float)):
            vals.append(v)
    if not vals:
        return None
    return float(fn(vals))


def _clock_mean(rs): return _window_agg(rs, "clock_samples_mhz", statistics.mean)
def _clock_median(rs): return _window_agg(rs, "clock_samples_mhz", statistics.median)
def _clock_min(rs): return _window_agg(rs, "clock_samples_mhz", min)
def _clock_max(rs): return _window_agg(rs, "clock_samples_mhz", max)
def _clock_sd(rs): return _window_agg(rs, "clock_samples_mhz", statistics.pstdev)
def _temp_mean(rs): return _window_agg(rs, "temp_samples_c", statistics.mean)
def _temp_max(rs): return _window_agg(rs, "temp_samples_c", max)
def _pwr_mean(rs): return _window_agg(rs, "power_samples_w", statistics.mean)
def _pwr_max(rs): return _window_agg(rs, "power_samples_w", max)
def _throttle_frac(rs):
    vals = []
    for r in rs:
        v = r.get("throttle_samples")
        if isinstance(v, list):
            vals.extend([x for x in v if x is not None])
    if not vals:
        return None
    return sum(1 for x in vals if x) / len(vals)


def _pct(a, b):
    """relative difference of a vs reference b in percent"""
    if a is None or b is None or b == 0:
        return None
    return (a - b) / b * 100.0


def _median(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return statistics.median(v) if v else None


def _maxabs(vals):
    v = [abs(x) for x in vals if x is not None and math.isfinite(x)]
    return max(v) if v else None


def _p90abs(vals):
    v = [abs(x) for x in vals if x is not None and math.isfinite(x)]
    return float(np.percentile(v, 90)) if v else None


# ---------------------------------------------------------------------------
# machine constants from committed summaries
# ---------------------------------------------------------------------------
def measured_link_constants(r4_summary: dict, r2_summary: dict) -> dict:
    links = {r["kind"]: r for r in (r4_summary.get("links", {}).get("measured", []) or [])
             if r.get("size_mib") == 512}
    h2d = links.get("h2d_pinned", {})
    b_slow = h2d.get("bandwidth_gbs", 0.0) * 1e9 or B_SLOW_FALLBACK
    # measured device streaming bandwidth (L2 vs device) from the Round-2 summary
    b_fast = None
    try:
        p1 = r2_summary.get("p1_stream", {})
        rows = p1.get("rows") if isinstance(p1, dict) else p1
        for r in rows or []:
            # take the largest working set row (device DRAM)
            pass
    except Exception:
        pass
    try:
        stream512 = None
        for r in (r2_summary.get("p1_stream", {}).get("rows") or []):
            if r.get("size_mib") == 512:
                b = _mean(r.get("bandwidth_gbs")) or r.get("bandwidth_gbs")
                if b is not None:
                    stream512 = b
        if stream512:
            b_fast = float(stream512) * 1e9
    except Exception:
        b_fast = None
    return {
        "b_slow_bytes_s": b_slow,
        "b_slow_gbs": b_slow / 1e9,
        "b_slow_source": "R4 X1 h2d_pinned 512 MiB (measured)",
        "b_fast_bytes_s": b_fast or B_FAST_FALLBACK,
        "b_fast_gbs": (b_fast or B_FAST_FALLBACK) / 1e9,
        "b_fast_source": "R2 p1_stream 512 MiB (measured)",
        "e_link_inc_pj_per_bit": h2d.get("energy_inc_pj_per_bit"),
        "e_link_gross_pj_per_bit": h2d.get("energy_gross_pj_per_bit"),
        "f_peak": dict(F_PEAK),
        "f_peak_source": "datasheet Tesla T4 (65 TFLOPS fp16, 8.1 TFLOPS fp32)",
    }


# ---------------------------------------------------------------------------
# unified operating-point table for the Z1 design law
# ---------------------------------------------------------------------------
def _family_of(model_id: str) -> str:
    m = (model_id or "").lower()
    if "qwen" in m:
        return "Qwen2.5"
    if "opt" in m:
        return "OPT"
    if "mistral" in m:
        return "Mistral"
    if "smollm" in m:
        return "SmolLM2"
    if "tinyllama" in m:
        return "TinyLlama"
    if "phi" in m:
        return "Phi"
    return "other"


def build_points(r4_recs, r5_recs, r6_recs, r5_info, r6_info, r4_info,
                 p_idle_by_session: dict, r7_recs=None) -> list[dict]:
    points: list[dict] = []

    def add(**kw):
        kw.setdefault("kv_bytes", 0)
        kw.setdefault("D", 0)
        kw.setdefault("batch", 1)
        kw.setdefault("prompt_len", None)
        pts = dict(kw)
        pts["bytes_comp"] = pts["W_dec"] + pts["kv_bytes"]
        pts["bytes_moved"] = pts["W_dec"] + pts["kv_bytes"] + pts["D"]
        points.append(pts)

    # ---- Round 4: OPT-1.3B fp32/fp16 large prefill & decode ----
    rows = [r for r in r4_recs if r.get("experiment") in ("large_prefill", "large_decode")]
    keys = ("experiment", "model_id", "precision", "policy", "planned_f", "seq_len",
            "batch", "decode_steps")
    for (exp, model, prec, policy, f, S, B, Dsteps), rs in _group(rows, keys).items():
        phase = "prefill" if exp == "large_prefill" else "decode"
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        ndec = wdec // (4 if prec == "fp32" else 2)
        ntok = S * (B or 1) if phase == "prefill" else (B or 1)
        ff = f if (f is not None and D > 0) else 1.0
        fv = round(float(ff), 4)
        off = D > 0
        regime = ("prefill" if phase == "prefill" else "decode") + (
            "_resident" if not off else ("_offload_sync" if policy == "sync_pinned"
                                         else "_offload_overlap"))
        add(src="r4", session=R4_SESSION, model=model, family="OPT", dtype=prec,
            phase=phase, policy=policy, f=fv, batch=B or 1,
            prompt_len=S if phase == "decode" else None, S=S, n_tok=ntok,
            N_dec=ndec, W_dec=wdec, kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime=regime, clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 4: OPT-350M precision rows (resident prefill) ----
    for (mode,), rs in _group([r for r in r4_recs if r.get("experiment") == "precision"],
                              ("mode",)).items():
        if mode not in ("fp32", "fp16"):
            continue
        wdec = rs[0]["decoder_weight_bytes"]
        ndec = rs[0]["decoder_param_count"]
        add(src="r4", session=R4_SESSION, model="facebook/opt-350m", family="OPT",
            dtype=mode, phase="prefill", policy="resident", f=1.0, batch=1,
            prompt_len=None, S=512, n_tok=512, N_dec=ndec, W_dec=wdec, kv_bytes=0, D=0,
            t_comp=_mean(_stats([r.get("t_step_s") for r in rs])), t_transfer=None,
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="prefill_resident",
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 4: OPT-350M precision offload (fp32 / fp16, f=0.5) ----
    for (prec, policy), rs in _group(
            [r for r in r4_recs if r.get("experiment") == "precision_offload"],
            ("precision", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        add(src="r4", session=R4_SESSION, model="facebook/opt-350m", family="OPT",
            dtype=prec, phase="prefill", policy=policy, f=0.5, batch=1,
            prompt_len=None, S=512, n_tok=512, N_dec=wdec // (4 if prec == "fp32" else 2),
            W_dec=wdec, kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="prefill_offload_sync" if policy == "sync_pinned" else "prefill_offload_overlap",
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 4: OPT-350M host-vs-package pinned policies ----
    pmap = {"host_sync_pinned": "sync_pinned", "host_overlap_pinned": "overlap_pinned",
            "resident": "resident"}
    for (policy,), rs in _group(
            [r for r in r4_recs if r.get("experiment") == "host_vs_package"],
            ("policy",)).items():
        if policy not in pmap:
            continue
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        pol = pmap[policy]
        off = D > 0
        add(src="r4", session=R4_SESSION, model="facebook/opt-350m", family="OPT",
            dtype="fp32", phase="prefill", policy=pol, f=0.5 if off else 1.0, batch=1,
            prompt_len=None, S=512, n_tok=512, N_dec=wdec // 4, W_dec=wdec,
            kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="prefill_resident" if not off else (
                "prefill_offload_sync" if pol == "sync_pinned" else "prefill_offload_overlap"),
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))

    # ---- Round 5: scale checkpoints (OPT-2.7B / OPT-6.7B, fp16) ----
    for (tag, phase, policy), rs in _group(
            [r for r in r5_recs if str(r.get("experiment", "")).startswith("scale_")],
            ("scale_tag", "phase", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        ntok = rs[0]["seq_len"] if phase == "prefill" else 1
        add(src="r5", session=R5_SESSION, model=rs[0]["model_id"], family="OPT",
            dtype="fp16", phase=phase, policy=policy, f=0.5 if off else 1.0, batch=1,
            prompt_len=rs[0]["seq_len"] if phase == "decode" else None,
            S=rs[0]["seq_len"], n_tok=ntok, N_dec=wdec // 2, W_dec=wdec, kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime=phase + ("_resident" if not off else (
                "_offload_sync" if policy == "sync_pinned" else "_offload_overlap")),
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 5: OPT-1.3B fp16 resident prefill ----
    rs = [r for r in r5_recs if r.get("experiment") == "gap_fp16_prefill"]
    if rs:
        wdec = 100716544 * 24
        add(src="r5", session=R5_SESSION, model="facebook/opt-1.3b", family="OPT",
            dtype="fp16", phase="prefill", policy="resident", f=1.0, batch=1,
            prompt_len=None, S=512, n_tok=512, N_dec=wdec // 2, W_dec=wdec, kv_bytes=0,
            D=0, t_comp=_mean(_stats([r.get("t_step_s") for r in rs])), t_transfer=None,
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="prefill_resident",
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 5: OPT-1.3B fp32 decode grid ----
    for (policy, f), rs in _group([r for r in r5_recs if r.get("experiment") == "gap_decode"],
                                  ("policy", "planned_f")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        ff = f if (f is not None and off) else 1.0
        add(src="r5", session=R5_SESSION, model="facebook/opt-1.3b", family="OPT",
            dtype="fp32", phase="decode", policy=policy, f=round(float(ff), 4), batch=1,
            prompt_len=rs[0]["seq_len"], S=rs[0]["seq_len"], n_tok=1, N_dec=wdec // 4,
            W_dec=wdec, kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="decode_resident" if not off else (
                "decode_offload_sync" if policy == "sync_pinned" else "decode_offload_overlap"),
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 5: OPT-350M fp32 batch sweep (prefill) ----
    for (B, policy), rs in _group([r for r in r5_recs if r.get("experiment") == "batch_sweep"],
                                  ("batch", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        add(src="r5", session=R5_SESSION, model="facebook/opt-350m", family="OPT",
            dtype="fp32", phase="prefill", policy=policy, f=0.5 if off else 1.0,
            batch=B, prompt_len=None, S=512, n_tok=512 * B, N_dec=wdec // 4, W_dec=wdec,
            kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="prefill_resident" if not off else (
                "prefill_offload_sync" if policy == "sync_pinned" else "prefill_offload_overlap"),
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 5: OPT-350M fp32 KV sweep (decode, batch 1) ----
    for (S, policy), rs in _group([r for r in r5_recs if r.get("experiment") == "kv_sweep"],
                                  ("prompt_len", "policy")).items():
        wdec = 50384896 * 24
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        kv = rs[0].get("kv_bytes_per_step") or 0
        add(src="r5", session=R5_SESSION, model="facebook/opt-350m", family="OPT",
            dtype="fp32", phase="decode", policy=policy, f=0.5 if off else 1.0, batch=1,
            prompt_len=S, S=S, n_tok=1, N_dec=wdec // 4, W_dec=wdec, kv_bytes=kv, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="decode_resident" if not off else "decode_offload_sync",
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))

    # ---- Round 6: Z3a second model family + Z3b repeat (scale_* records) ----
    for (tag, phase, policy), rs in _group(
            [r for r in r6_recs if str(r.get("experiment", "")).startswith("scale_")],
            ("scale_tag", "phase", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        ntok = rs[0]["seq_len"] if phase == "prefill" else 1
        mid = rs[0]["model_id"]
        fam = "Qwen2.5" if "qwen" in mid.lower() else "OPT"
        add(src="r6", session=R6_SESSION, model=mid, family=fam, dtype="fp16",
            phase=phase, policy=policy, f=0.5 if off else 1.0, batch=1,
            prompt_len=rs[0]["seq_len"] if phase == "decode" else None,
            S=rs[0]["seq_len"], n_tok=ntok, N_dec=wdec // 2, W_dec=wdec, kv_bytes=0, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime=phase + ("_resident" if not off else (
                "_offload_sync" if policy == "sync_pinned" else "_offload_overlap")),
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs), tag=tag)
    # ---- Round 6: Z2 batched KV decode grid ----
    for (B, S, policy), rs in _group(
            [r for r in r6_recs if r.get("experiment") == "kv_batch_decode"],
            ("batch", "prompt_len", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = rs[0].get("weight_bytes") or bpl * nl
        D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
        off = D > 0
        kv = rs[0].get("kv_bytes_per_step") or 0
        add(src="r6", session=R6_SESSION, model=rs[0]["model_id"], family="OPT",
            dtype="fp16", phase="decode", policy=policy, f=0.5 if off else 1.0,
            batch=B, prompt_len=S, S=S, n_tok=B, N_dec=wdec // 2, W_dec=wdec,
            kv_bytes=kv, D=D,
            t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
            t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
            t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
            e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
            regime="batched_decode_resident" if not off else "batched_decode_offload",
            clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
            clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
            temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
            throttle_frac=_throttle_frac(rs))
    # ---- Round 7: Z3D third model family + Z2B batched KV boundary ----
    if r7_recs:
        for (tag, phase, policy), rs in _group(
                [r for r in r7_recs if str(r.get("experiment", "")).startswith("scale_")],
                ("scale_tag", "phase", "policy")).items():
            bpl = rs[0]["bytes_per_layer"]
            nl = rs[0]["n_layers"]
            wdec = bpl * nl
            D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
            off = D > 0
            ntok = rs[0]["seq_len"] if phase == "prefill" else 1
            mid = rs[0]["model_id"]
            add(src="r7", session=R7_SESSION, model=mid, family=_family_of(mid),
                dtype="fp16", phase=phase, policy=policy, f=0.5 if off else 1.0,
                batch=1, prompt_len=rs[0]["seq_len"] if phase == "decode" else None,
                S=rs[0]["seq_len"], n_tok=ntok, N_dec=wdec // 2, W_dec=wdec,
                kv_bytes=0, D=D,
                t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
                t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
                t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
                e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
                regime=phase + ("_resident" if not off else (
                    "_offload_sync" if policy == "sync_pinned" else "_offload_overlap")),
                clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
                clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
                clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
                temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
                throttle_frac=_throttle_frac(rs), tag=tag)
        for (B, S, policy), rs in _group(
                [r for r in r7_recs if r.get("experiment") == "kv_batch_decode"],
                ("batch", "prompt_len", "policy")).items():
            bpl = rs[0]["bytes_per_layer"]
            nl = rs[0]["n_layers"]
            wdec = rs[0].get("weight_bytes") or bpl * nl
            D = _mean(_stats([r.get("bytes_transferred") for r in rs])) or 0.0
            off = D > 0
            kv = rs[0].get("kv_bytes_per_step") or 0
            add(src="r7", session=R7_SESSION, model=rs[0]["model_id"], family="OPT",
                dtype="fp16", phase="decode", policy=policy, f=0.5 if off else 1.0,
                batch=B, prompt_len=S, S=S, n_tok=B, N_dec=wdec // 2, W_dec=wdec,
                kv_bytes=kv, D=D,
                t_comp=_mean(_stats([r.get("t_comp_iso_s") for r in rs])),
                t_transfer=_mean(_stats([r.get("t_transfer_iso_s") for r in rs])),
                t_step=_mean(_stats([r.get("t_step_s") for r in rs])),
                e_step=_mean(_stats([r.get("energy_per_step_j") for r in rs])),
                regime="batched_decode_resident" if not off else "batched_decode_offload",
                clock=_mean(_stats([r.get("sm_clock_mhz") for r in rs])),
                clk_mean=_clock_mean(rs), clk_med=_clock_median(rs), clk_min=_clock_min(rs),
                clk_max=_clock_max(rs), clk_sd=_clock_sd(rs), temp_mean=_temp_mean(rs),
                temp_max=_temp_max(rs), pwr_mean=_pwr_mean(rs), pwr_max=_pwr_max(rs),
                throttle_frac=_throttle_frac(rs))

    for p in points:
        p["p_idle_w"] = p_idle_by_session.get(p["session"])
        p["flops"] = 2.0 * p["N_dec"] * p["n_tok"]
        # offloaded fraction from the measured transferred bytes (0 = nothing offloaded)
        p["f"] = (p["D"] / p["W_dec"]) if (p["W_dec"] and p["D"] > 0) else 0.0
        p["r_b"] = (p["t_comp"] / p["t_transfer"]
                    if (p.get("t_transfer") and p["t_transfer"] > 0 and p.get("t_comp"))
                    else None)
    return points


# ---------------------------------------------------------------------------
# Z1 design law: fits and leave-one-out cross-validation
# ---------------------------------------------------------------------------
def _fit_arith(points: list[dict]) -> dict:
    """A_dtype = total FLOPs / total isolated compute time on training points."""
    out = {}
    for dt in ("fp16", "fp32"):
        sel = [p for p in points if p["dtype"] == dt and p["t_comp"]]
        fl = sum(2.0 * p["N_dec"] * p["n_tok"] for p in sel)
        tt = sum(2.0 * p["N_dec"] * p["n_tok"] / _achieved_rate(p) for p in sel)
        out[dt] = (fl / tt) if tt > 0 else None
    return out


def _achieved_rate(p: dict) -> float:
    """isolated compute throughput in FLOP/s (the measured quantity being fitted)"""
    return 2.0 * p["N_dec"] * p["n_tok"] / p["t_comp"]


def _fit_stream(points: list[dict], b_fast: float) -> float | None:
    """psi = total bytes / (B_fast * total isolated compute time) on decode points
    that are stream-bound (measured compute rate below 10% of peak arithmetic)."""
    sel = [p for p in points if p["phase"] == "decode" and p["t_comp"] and p["family"] != "none"]
    if not sel:
        return None
    bytes_sum = sum(p["bytes_comp"] for p in sel)
    t_sum = sum(p["t_comp"] for p in sel)
    return bytes_sum / (b_fast * t_sum) if t_sum > 0 else None


def _predict_t_comp(p: dict, a: dict, psi: float | None, b_fast: float) -> float | None:
    if not p.get("t_comp"):
        return None
    t_arith = 2.0 * p["N_dec"] * p["n_tok"] / a[p["dtype"]] if a.get(p["dtype"]) else None
    t_stream = (p["bytes_comp"] / (psi * b_fast)) if psi else None
    cands = [x for x in (t_arith, t_stream) if x is not None]
    return max(cands) if cands else None


def _fit_energy(points: list[dict]) -> np.ndarray:
    y = np.array([p["e_step"] for p in points], dtype=float)
    x0 = np.array([p["p_idle_w"] * p["t_step"] for p in points], dtype=float)
    cols = []
    for p in points:
        fl = 2.0 * p["N_dec"] * p["n_tok"]
        cols.append([fl if p["dtype"] == "fp16" else 0.0,
                     fl if p["dtype"] == "fp32" else 0.0,
                     p["bytes_moved"]])
    A = np.array(cols, dtype=float)
    coef, *_ = np.linalg.lstsq(A, y - x0, rcond=None)
    return coef


def _predict_energy(p: dict, coef) -> float:
    fl = 2.0 * p["N_dec"] * p["n_tok"]
    return (p["p_idle_w"] * p["t_step"]
            + (coef[0] if p["dtype"] == "fp16" else coef[1]) * fl
            + coef[2] * p["bytes_moved"])


def _model_group(p: dict) -> str:
    """LOMO group: model checkpoint family (R4/R5/R6 sessions of the same checkpoint share it)."""
    mid = (p.get("model") or "").lower()
    return mid


def _regime_group(p: dict) -> str:
    return p.get("regime") or "unknown"


def analyze_law(points: list[dict], consts: dict) -> dict:
    b_fast = consts["b_fast_bytes_s"]
    b_slow = consts["b_slow_bytes_s"]
    out: dict = {"constants": {"b_fast_bytes_s": b_fast, "b_slow_bytes_s": b_slow,
                               "f_peak": F_PEAK}}

    # ---- E1 additive / overlap exposure ----
    sync_err, ovl_err = [], []
    for p in points:
        if p["t_transfer"] is None or p["t_step"] is None:
            continue
        if p["policy"] == "sync_pinned":
            pred = p["t_comp"] + p["t_transfer"]
            sync_err.append((p["t_step"] - pred) / p["t_step"] * 100.0)
        elif p["policy"] == "overlap_pinned":
            pred = max(p["t_comp"], p["t_transfer"])
            ovl_err.append((p["t_step"] - pred) / p["t_step"] * 100.0)
    out["additive_sync"] = {"n": len(sync_err), "median_pct": _median(sync_err),
                            "min_pct": min(sync_err) if sync_err else None,
                            "max_pct": max(sync_err) if sync_err else None}
    out["overlap_bound"] = {"n": len(ovl_err), "median_pct": _median(ovl_err),
                            "min_pct": min(ovl_err) if ovl_err else None,
                            "max_pct": max(ovl_err) if ovl_err else None}

    # ---- E2 compute-time law: in-sample + LOMO + LORO ----
    a_full = _fit_arith(points)
    psi_full = _fit_stream(points, b_fast)
    a_full = {k: v for k, v in a_full.items() if v}
    out["fitted_all"] = {"a_dtype_flops": a_full, "psi": psi_full}
    # prefill-only accuracy of the arithmetic term
    pre = [p for p in points if p["phase"] == "prefill" and p["t_comp"]]
    pre_err_all = [(2.0 * p["N_dec"] * p["n_tok"] / a_full[p["dtype"]] - p["t_comp"]) / p["t_comp"] * 100.0
                   for p in pre]
    out["prefill_tcomp_insample"] = {"n": len(pre_err_all), "median_abs_pct": _median([abs(x) for x in pre_err_all]),
                                     "max_abs_pct": _maxabs(pre_err_all)}
    # LOMO by model
    models = sorted(set(_model_group(p) for p in points))
    lomo_err, lomo_pre = [], []
    for g in models:
        tr = [p for p in points if _model_group(p) != g]
        te = [p for p in points if _model_group(p) == g and p["t_comp"]]
        a = {k: v for k, v in _fit_arith(tr).items() if v}
        psi = _fit_stream(tr, b_fast)
        for p in te:
            if p["dtype"] not in a:
                continue
            pred = _predict_t_comp(p, a, psi, b_fast)
            if pred is None:
                continue
            e = (pred - p["t_comp"]) / p["t_comp"] * 100.0
            lomo_err.append(e)
            if p["phase"] == "prefill":
                lomo_pre.append(e)
    out["tcomp_lomo"] = {"n": len(lomo_err), "median_abs_pct": _median([abs(x) for x in lomo_err]),
                         "p90_abs_pct": _p90abs(lomo_err), "max_abs_pct": _maxabs(lomo_err),
                         "worst_pct": max(lomo_err, key=abs) if lomo_err else None}
    out["tcomp_prefill_lomo"] = {"n": len(lomo_pre), "median_abs_pct": _median([abs(x) for x in lomo_pre]),
                                 "max_abs_pct": _maxabs(lomo_pre)}
    # LORO by regime
    regimes = sorted(set(_regime_group(p) for p in points))
    loro_err, loro_pre = [], []
    for g in regimes:
        tr = [p for p in points if _regime_group(p) != g]
        te = [p for p in points if _regime_group(p) == g and p["t_comp"]]
        a = {k: v for k, v in _fit_arith(tr).items() if v}
        psi = _fit_stream(tr, b_fast)
        for p in te:
            if p["dtype"] not in a:
                continue
            pred = _predict_t_comp(p, a, psi, b_fast)
            if pred is None:
                continue
            e = (pred - p["t_comp"]) / p["t_comp"] * 100.0
            loro_err.append(e)
            if p["phase"] == "prefill":
                loro_pre.append(e)
        out.setdefault("loro_by_regime", {})[g] = {
            "n": len(te),
            "median_abs_pct": _median([abs((_predict_t_comp(p, a, psi, b_fast) - p["t_comp"]) / p["t_comp"] * 100.0)
                                       for p in te if p["dtype"] in a])}
    out["tcomp_loro"] = {"n": len(loro_err), "median_abs_pct": _median([abs(x) for x in loro_err]),
                         "p90_abs_pct": _p90abs(loro_err), "max_abs_pct": _maxabs(loro_err)}
    out["tcomp_prefill_loro"] = {"n": len(loro_pre), "median_abs_pct": _median([abs(x) for x in loro_pre]),
                                 "max_abs_pct": _maxabs(loro_pre)}

    # ---- predicted R_B and sync step from predicted T_comp + T_transfer = D/B_slow ----
    step_lomo, rb_lomo = [], []
    for g in models:
        tr = [p for p in points if _model_group(p) != g]
        te = [p for p in points if _model_group(p) == g and p["t_comp"] and p["D"] > 0]
        a = {k: v for k, v in _fit_arith(tr).items() if v}
        psi = _fit_stream(tr, b_fast)
        for p in te:
            if p["dtype"] not in a:
                continue
            tc = _predict_t_comp(p, a, psi, b_fast)
            if tc is None:
                continue
            ttr = p["D"] / b_slow if p["D"] > 0 else None
            if ttr:
                rbp = tc / ttr
                if p.get("r_b"):
                    rb_lomo.append((rbp - p["r_b"]) / p["r_b"] * 100.0)
            if p["policy"] == "sync_pinned" and p["t_step"]:
                pred = tc + (ttr or 0.0)
                step_lomo.append((pred - p["t_step"]) / p["t_step"] * 100.0)
    out["sync_step_lomo"] = {"n": len(step_lomo), "median_abs_pct": _median([abs(x) for x in step_lomo]),
                             "p90_abs_pct": _p90abs(step_lomo), "max_abs_pct": _maxabs(step_lomo),
                             "median_signed_pct": _median(step_lomo)}
    out["rb_lomo"] = {"n": len(rb_lomo), "median_abs_pct": _median([abs(x) for x in rb_lomo]),
                      "p90_abs_pct": _p90abs(rb_lomo), "max_abs_pct": _maxabs(rb_lomo)}

    # ---- E3 energy law: in-sample, LOMO, LORO ----
    epts = [p for p in points if p.get("e_step") and p.get("p_idle_w")]
    coef = _fit_energy(epts)
    in_err = [(_predict_energy(p, coef) - p["e_step"]) / p["e_step"] * 100.0 for p in epts]
    out["energy_fit"] = {
        "n": len(epts),
        "e_flop_fp16_pj": float(coef[0]) * 1e12,
        "e_flop_fp32_pj": float(coef[1]) * 1e12,
        "e_mem_pj_per_bit": float(coef[2]) * 1e12 / 8.0,
        "insample_median_abs_pct": _median([abs(x) for x in in_err]),
        "insample_max_abs_pct": _maxabs(in_err),
    }
    e_lomo, e_lomo_worst = [], []
    for g in models:
        tr = [p for p in epts if _model_group(p) != g]
        te = [p for p in epts if _model_group(p) == g]
        if len(tr) < 4 or not te:
            continue
        c = _fit_energy(tr)
        for p in te:
            e = (_predict_energy(p, c) - p["e_step"]) / p["e_step"] * 100.0
            e_lomo.append(e)
            e_lomo_worst.append((abs(e), e, g, p["phase"], p["policy"], p["batch"], p["S"]))
    out["energy_lomo"] = {"n": len(e_lomo), "median_abs_pct": _median([abs(x) for x in e_lomo]),
                          "p90_abs_pct": _p90abs(e_lomo), "max_abs_pct": _maxabs(e_lomo),
                          "worst": sorted(e_lomo_worst, reverse=True)[:5]}
    regimes_e = sorted(set(_regime_group(p) for p in epts))
    e_loro = []
    for g in regimes_e:
        tr = [p for p in epts if _regime_group(p) != g]
        te = [p for p in epts if _regime_group(p) == g]
        if len(tr) < 4 or not te:
            continue
        c = _fit_energy(tr)
        for p in te:
            e_loro.append((_predict_energy(p, c) - p["e_step"]) / p["e_step"] * 100.0)
        out.setdefault("energy_loro_by_regime", {})[g] = {
            "n": len(te),
            "median_abs_pct": _median([abs((_predict_energy(p, c) - p["e_step"]) / p["e_step"] * 100.0)
                                       for p in te])}
    out["energy_loro"] = {"n": len(e_loro), "median_abs_pct": _median([abs(x) for x in e_loro]),
                          "p90_abs_pct": _p90abs(e_loro), "max_abs_pct": _maxabs(e_loro)}

    # ---- E4 offload boundary f* = 1 - T_comp B_slow / W ----
    off = [p for p in points if p["D"] > 0 and p["t_transfer"] and p.get("r_b")]
    agree = 0
    rows = []
    by_key: dict = {}
    for p in off:
        # R_B = T_comp / (f W / B_slow) = (T_comp B_slow / W) / f  ->  R_B = 1 at
        # f* = T_comp B_slow / W_dec; R_B >= 1 for f <= f* (compute dominates
        # when little is offloaded)
        fstar = p["t_comp"] * b_slow / p["W_dec"]
        pred_ge1 = p["f"] <= fstar
        meas_ge1 = p["r_b"] >= 1.0
        ok = pred_ge1 == meas_ge1
        agree += int(ok)
        key = (p["src"], p["model"], p["dtype"], p["phase"])
        by_key.setdefault(key, []).append((p["f"], fstar, p["r_b"], ok))
    out["offload_boundary"] = {
        "n": len(off), "agree": agree,
        "agree_pct": (100.0 * agree / len(off)) if off else None,
        "rows": [{"src": k[0], "model": k[1], "dtype": k[2], "phase": k[3],
                  "f_values": [v[0] for v in v],
                  "f_star": _median([v[1] for v in v]),
                  "rb_min": min(v[2] for v in v), "rb_max": max(v[2] for v in v),
                  "all_agree": all(v[3] for v in v)} for k, v in sorted(by_key.items())],
    }
    # predicted vs measured R_B using f* form: R_B_pred = T_comp / (f W / B_slow)
    rb_pf = []
    for p in off:
        ttr = p["f"] * p["W_dec"] / b_slow
        rt = p["t_comp"] / ttr
        rb_pf.append((rt - p["r_b"]) / p["r_b"] * 100.0)
    # the closed form agrees by construction (predicted R_B = T_comp B/(f W)); an
    # equivalent check is R_B >= 1 iff f <= f*, reported above.
    out["rb_from_f_median_abs_pct"] = _median([abs(x) for x in rb_pf])
    out["rb_from_f_max_abs_pct"] = _maxabs(rb_pf)
    return out


# ---------------------------------------------------------------------------
# Z2: batched KV-cache decode grid
# ---------------------------------------------------------------------------
def analyze_z2(recs: list[dict], info: dict) -> dict:
    rows = [r for r in recs if r.get("experiment") == "kv_batch_decode"]
    out: dict = {"rows": [], "checks": {}}
    z2info = info.get("z2", {})
    w_bytes = None
    if rows:
        w_bytes = rows[0].get("weight_bytes")
    out["kv_bytes_per_token"] = z2info.get("kv_bytes_per_token")
    out["transition_tokens"] = z2info.get("weight_to_kv_transition_tokens")
    out["weight_bytes"] = w_bytes
    by = {}
    for (B, S, pol), rs in _group(rows, ("batch", "prompt_len", "policy")).items():
        stat = {
            "batch": B, "prompt_len": S, "policy": pol,
            "n": len(rs), "decode_steps": rs[0].get("decode_steps"),
            "kv_bytes_per_step": rs[0].get("kv_bytes_per_step"),
            "kv_over_weight": ((rs[0].get("kv_bytes_per_step") or 0) / w_bytes) if w_bytes else None,
            "t_step_ms": _stats([(r.get("t_step_s") or 0.0) * 1e3 for r in rs]),
            "energy_per_step_j": _stats([r.get("energy_per_step_j") for r in rs]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in rs]),
            "t_comp_ms": _stats([(r.get("t_comp_iso_s") or 0.0) * 1e3 for r in rs]),
            "t_transfer_ms": _stats([(r.get("t_transfer_iso_s") or 0.0) * 1e3 for r in rs
                                     if r.get("t_transfer_iso_s") is not None]),
            "r_b": _stats([r.get("r_b") for r in rs if r.get("r_b") is not None]),
            "achieved_gbs": _stats([(r.get("achieved_bytes_per_s") or 0.0) / 1e9 for r in rs]),
            "logit_valid_frac": (sum(1 for r in rs if r.get("logit_valid")) / len(rs)),
            "window_mode": rs[0].get("window_mode"),
            "restore_method": rs[0].get("restore_method"),
            "clock_mhz": _mean(_stats([r.get("sm_clock_mhz") for r in rs])),
        }
        out["rows"].append(stat)
        by[(B, S, pol)] = stat
    out["rows"].sort(key=lambda r: (r["policy"], r["prompt_len"], r["batch"]))

    def tv(stat, field):
        v = stat.get(field)
        return (_mean(v) if isinstance(v, dict) else v)

    # Z2-H1: resident step time growth with S (KV share), prediction from KV bytes
    pred_err = []
    grow = []
    for B in sorted(set(k[0] for k in by)):
        ks = sorted([k for k in by if k[0] == B and k[2] == "resident"], key=lambda k: k[1])
        if len(ks) < 2:
            continue
        base = by[ks[0]]
        for k in ks[1:]:
            st = by[k]
            t0 = tv(base, "t_step_ms"); t1 = tv(st, "t_step_ms")
            if not t0 or not t1:
                continue
            grow.append((B, ks[0][1], k[1], t1 / t0))
            # prediction: (W + KV) ratio with the same achieved rate as at the base point
            pred_ratio = (w_bytes + st["kv_bytes_per_step"]) / (w_bytes + base["kv_bytes_per_step"])
            pred_err.append((pred_ratio / (t1 / t0) - 1.0) * 100.0)
    out["checks"]["z2_h1_step_growth_resident"] = grow
    out["checks"]["z2_h1_pred_err_pct"] = {"median_abs_pct": _median([abs(x) for x in pred_err]),
                                            "max_abs_pct": _maxabs(pred_err), "n": len(pred_err),
                                            "values": pred_err}
    # b) max KV/weight ratio and the step-time growth at the largest KV point
    res = [r for r in out["rows"] if r["policy"] == "resident"]
    syn = [r for r in out["rows"] if r["policy"] == "sync_pinned"]
    out["checks"]["max_kv_over_weight"] = max((r["kv_over_weight"] or 0.0) for r in res) if res else None
    out["checks"]["min_t_step_resident_ms"] = min(tv(r, "t_step_ms") for r in res) if res else None
    out["checks"]["max_t_step_resident_ms"] = max(tv(r, "t_step_ms") for r in res) if res else None
    out["checks"]["max_t_step_sync_ms"] = max(tv(r, "t_step_ms") for r in syn) if syn else None
    out["checks"]["min_t_step_sync_ms"] = min(tv(r, "t_step_ms") for r in syn) if syn else None
    # Z2-H2: R_B range; boundary condition for R_B = 1
    rb_syn = [tv(r, "r_b") for r in syn if tv(r, "r_b") is not None]
    out["checks"]["rb_sync_min"] = min(rb_syn) if rb_syn else None
    out["checks"]["rb_sync_max"] = max(rb_syn) if rb_syn else None
    out["checks"]["rb_crosses_one"] = bool(rb_syn and max(rb_syn) >= 1.0)
    # boundary condition in the law: with measured achieved rate at the largest point
    if res and syn:
        big = max(res, key=lambda r: (r["kv_over_weight"] or 0.0))
        big_s = max(syn, key=lambda r: (r["kv_over_weight"] or 0.0))
        b_eff = (tv(big, "achieved_gbs") or 0.0) * 1e9
        t_xfer_big = tv(big_s, "t_transfer_ms")
        if t_xfer_big:
            # R_B = (W+KV)/(B_eff * T_transfer) -> R_B=1 needs W+KV = B_eff*T_transfer
            need_bytes = b_eff * (t_xfer_big / 1e3)
            out["checks"]["rb_one_needs_total_bytes_gb"] = need_bytes / 1e9
            out["checks"]["rb_one_needs_kv_over_weight"] = need_bytes / w_bytes - 1.0 if w_bytes else None
            out["checks"]["achieved_gbs_max_kv_point"] = b_eff / 1e9
            out["checks"]["t_transfer_max_kv_point_ms"] = t_xfer_big
    # Z2-H3: energy per token across B and S
    etok = {(r["batch"], r["prompt_len"], r["policy"]): tv(r, "energy_per_token_j") for r in out["rows"]}
    out["checks"]["energy_per_token_table"] = [
        {"batch": k[0], "prompt_len": k[1], "policy": k[2], "energy_per_token_j": v}
        for k, v in sorted(etok.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1]))]
    vals = [(k, v) for k, v in etok.items() if k[2] == "resident" and v is not None]
    if vals:
        kmin = min(vals, key=lambda kv: kv[1])
        kmax = max(vals, key=lambda kv: kv[1])
        out["checks"]["etok_resident_min"] = {"batch": kmin[0][0], "prompt_len": kmin[0][1], "value": kmin[1]}
        out["checks"]["etok_resident_max"] = {"batch": kmax[0][0], "prompt_len": kmax[0][1], "value": kmax[1]}
    # logit validity
    out["checks"]["logit_valid_frac"] = (sum(1 for r in rows if r.get("logit_valid")) / len(rows)) if rows else None
    out["checks"]["layouts"] = {f"{r['batch']}x{r['prompt_len']}": r["window_mode"] for r in out["rows"]}
    out["checks"]["failed_points"] = [
        {"batch": p.get("batch"), "seq_len": p.get("seq_len"),
         "error": (p.get("error") or "")[:160]}
        for p in (z2info.get("points") or []) if not p.get("ok")]
    return out


# ---------------------------------------------------------------------------
# Z3a second model family and Z3b session reproducibility
# ---------------------------------------------------------------------------
def analyze_scale_rows(recs: list[dict], info: dict, tag_prefix: str) -> dict:
    rows = [r for r in recs if str(r.get("experiment", "")).startswith("scale_")]
    out: dict = {"rows": []}
    for (tag, phase, policy), rs in _group(rows, ("scale_tag", "phase", "policy")).items():
        bpl = rs[0]["bytes_per_layer"]
        nl = rs[0]["n_layers"]
        wdec = bpl * nl
        params = rs[0]["params"]
        stat = {
            "tag": tag, "phase": phase, "policy": policy,
            "model_id": rs[0]["model_id"], "params": params,
            "n_layers": nl, "bytes_per_layer": bpl, "decoder_bytes": wdec,
            "n": len(rs),
            "t_step_ms": _stats([(r.get("t_step_s") or 0.0) * 1e3 for r in rs]),
            "t_comp_ms": _stats([(r.get("t_comp_iso_s") or 0.0) * 1e3 for r in rs]),
            "t_transfer_ms": _stats([(r.get("t_transfer_iso_s") or 0.0) * 1e3 for r in rs
                                     if r.get("t_transfer_iso_s") is not None]),
            "energy_per_step_j": _stats([r.get("energy_per_step_j") for r in rs]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in rs]),
            "r_b": _stats([r.get("r_b") for r in rs if r.get("r_b") is not None]),
            "r_c": rs[0].get("r_c"),
            "bytes_transferred": rs[0].get("bytes_transferred"),
            "logit_valid_frac": sum(1 for r in rs if r.get("logit_valid")) / len(rs),
            "clock_mhz": _mean(_stats([r.get("sm_clock_mhz") for r in rs])),
        }
        out["rows"].append(stat)
    out["rows"].sort(key=lambda r: (r["tag"], r["phase"], r["policy"]))
    return out


def analyze_z3a(recs, info, consts) -> dict:
    z = analyze_scale_rows(recs, info, "z3a")
    z3a_info = info.get("z3a", {})
    out = dict(z)
    out["model_info"] = {}
    for tag, mi in z3a_info.items():
        out["model_info"][tag] = {k: mi.get(k) for k in
                                  ("loaded", "model_id", "n_params", "n_layers", "hidden_size",
                                   "n_heads", "n_kv_heads", "head_dim", "placement", "error",
                                   "revision_sha")}
    checks = {}
    zrows = [r for r in z["rows"] if r["tag"] in set(z3a_info.keys())]
    z["rows"] = zrows
    res_pre = next((r for r in zrows if r["phase"] == "prefill" and r["policy"] == "resident"), None)
    if res_pre:
        t = _mean(res_pre["t_comp_ms"]) / 1e3
        fl = 2.0 * (res_pre["decoder_bytes"] // 2) * 512
        tflops = fl / t / 1e12
        checks["prefill_tflops"] = tflops
        checks["prefill_efficiency_kappa"] = tflops / (F_PEAK["fp16"] / 1e12)
        checks["prefill_t_comp_ms"] = _mean(res_pre["t_comp_ms"])
        checks["prefill_t_step_ms"] = _mean(res_pre["t_step_ms"])
        checks["prefill_energy_j"] = _mean(res_pre["energy_per_step_j"])
        checks["prefill_j_per_token"] = _mean(res_pre["energy_per_token_j"])
        # X6-style projection error with the datasheet peak
        t_proj = fl / F_PEAK["fp16"]
        checks["prefill_proj_err_pct"] = (t_proj - t) / t * 100.0
    for r in zrows:
        if r["policy"] == "sync_pinned" and r["bytes_transferred"]:
            ttr_meas = _mean(r["t_transfer_ms"]) / 1e3
            ttr_pred = r["bytes_transferred"] / consts["b_slow_bytes_s"]
            checks.setdefault("transfer_err_pct", {})[r["phase"]] = (
                (ttr_pred - ttr_meas) / ttr_meas * 100.0 if ttr_meas else None)
            checks.setdefault("t_transfer_pred_ms", {})[r["phase"]] = ttr_pred * 1e3
            checks.setdefault("t_transfer_meas_ms", {})[r["phase"]] = ttr_meas * 1e3
    # residency direction
    t_res_pre = next((_mean(r["t_step_ms"]) for r in zrows if r["phase"] == "prefill" and r["policy"] == "resident"), None)
    t_sync_pre = next((_mean(r["t_step_ms"]) for r in zrows if r["phase"] == "prefill" and r["policy"] == "sync_pinned"), None)
    checks["residency_direction_prefill"] = bool(t_sync_pre and t_res_pre and t_sync_pre > t_res_pre)
    checks["sync_over_resident_prefill"] = (t_sync_pre / t_res_pre) if (t_sync_pre and t_res_pre) else None
    t_res_dec = next((_mean(r["t_step_ms"]) for r in zrows if r["phase"] == "decode" and r["policy"] == "resident"), None)
    t_sync_dec = next((_mean(r["t_step_ms"]) for r in zrows if r["phase"] == "decode" and r["policy"] == "sync_pinned"), None)
    checks["residency_direction_decode"] = bool(t_sync_dec and t_res_dec and t_sync_dec > t_res_dec)
    checks["sync_over_resident_decode"] = (t_sync_dec / t_res_dec) if (t_sync_dec and t_res_dec) else None
    checks["logit_valid_frac_min"] = min((r["logit_valid_frac"] for r in zrows), default=None)
    # KV bytes per token from the model config (GQA)
    mi = next(iter(out["model_info"].values()), {})
    if mi.get("n_kv_heads") and mi.get("head_dim") and mi.get("n_layers"):
        checks["kv_bytes_per_token"] = 2 * int(mi["n_layers"]) * int(mi["n_kv_heads"]) * int(mi["head_dim"]) * 2
        checks["kv_heads"] = mi["n_kv_heads"]; checks["n_heads"] = mi["n_heads"]
        checks["head_dim"] = mi["head_dim"]
    out["checks"] = checks
    return out


def analyze_z3b(recs, info, r5_recs, r5_info, r6_idle_summary: dict | None = None) -> dict:
    z = analyze_scale_rows(recs, info, "z3b")
    out = dict(z)
    zidle = info.get("z3_idle", {})
    blocks = zidle.get("idle_blocks") or []
    by_dev = {}
    for b in blocks:
        by_dev.setdefault(str(b["device_index"]), []).append(b["power_mean_w"])
    out["idle"] = {
        "n_blocks": len(blocks),
        "by_board_w": {k: statistics.mean(v) for k, v in by_dev.items()},
        "mean_w": statistics.mean([w for v in by_dev.values() for w in v]) if by_dev else None,
        "blocks": blocks,
    }
    # Round-5 reference values from the committed R5 summary
    r5 = analyze_scale_rows(r5_recs, r5_info, "r5")
    r5_index = {(r["tag"], r["phase"], r["policy"]): r for r in r5["rows"]}
    p_idle_r5 = None
    try:
        p_idle_r5 = statistics.mean([w for w in r5_idle_means(r5_info)])
    except Exception:
        p_idle_r5 = None
    out["idle"]["r5_idle_w"] = p_idle_r5
    pairs = []
    for r in z["rows"]:
        ref = r5_index.get((r["tag"], r["phase"], r["policy"]))
        if not ref:
            continue
        for field in ("t_step_ms", "t_comp_ms", "t_transfer_ms", "energy_per_step_j", "energy_per_token_j", "r_b"):
            a = _mean(r.get(field))
            b = _mean(ref.get(field))
            if a is None or b is None:
                continue
            pairs.append({"tag": r["tag"], "phase": r["phase"], "policy": r["policy"],
                          "model_id": r["model_id"], "field": field,
                          "r6": a, "r5": b, "rel_diff_pct": (a - b) / b * 100.0 if b else None})
    out["pairs"] = pairs
    out["session_spread_pct"] = {
        "max_abs_rel_diff_pct": _maxabs([p["rel_diff_pct"] for p in pairs]),
        "median_abs_rel_diff_pct": _median([abs(p["rel_diff_pct"]) for p in pairs]),
    }
    pre = [p for p in pairs if p["phase"] == "prefill"]
    dec = [p for p in pairs if p["phase"] == "decode"]
    out["checks"] = {
        "logit_valid_frac_min": min((r["logit_valid_frac"] for r in z["rows"]), default=None),
        # prefill anchors are comparable across sessions (no KV cache involved)
        "t_step_spread_pct": _median([abs(p["rel_diff_pct"]) for p in pre if p["field"] == "t_step_ms"]),
        "t_step_max_spread_pct": _maxabs([p["rel_diff_pct"] for p in pre if p["field"] == "t_step_ms"]),
        "energy_spread_pct": _median([abs(p["rel_diff_pct"]) for p in pre if p["field"] == "energy_per_step_j"]),
        "energy_max_spread_pct": _maxabs([p["rel_diff_pct"] for p in pre if p["field"] == "energy_per_step_j"]),
        # decode anchors include the cached-vs-uncached path change (Round-5
        # decode steps ran without a KV cache): reported separately, not as spread
        "t_step_spread_pct_decode": _median([abs(p["rel_diff_pct"]) for p in dec if p["field"] == "t_step_ms"]),
        "t_step_max_spread_pct_decode": _maxabs([p["rel_diff_pct"] for p in dec if p["field"] == "t_step_ms"]),
        "n_pairs_prefill": len(pre), "n_pairs_decode": len(dec),
    }
    return out


def r5_idle_means(info: dict) -> list[float]:
    """per-board idle power from a run_info's idle_baseline 'before' records"""
    vals = []
    for e in (info.get("idle_baseline") or []):
        if e.get("where") == "before" and e.get("power_mean_w") is not None:
            vals.append(e["power_mean_w"])
    return vals


# ---------------------------------------------------------------------------
# crossover law (Round-5 law re-evaluated with the Round-6 idle power)
# ---------------------------------------------------------------------------
def analyze_crossover_r6(r6_idle: dict, r4_recs: list[dict], r4_info: dict) -> dict:
    import analyze_gpu_energy_r5 as r5a
    rows = [r for r in (r6_idle.get("blocks") or [])]
    p_idle = ("statistics")
    by_board = r6_idle.get("by_board_w") or {}
    idle_dict = {"checks": {"p_idle_mean_w": r6_idle.get("mean_w"),
                            "p_idle_by_board_w": by_board}}
    return r5a.analyze_crossover(idle_dict, r4_recs, r4_info)


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def _fmt(x, digits=2):
    if x is None:
        return "--"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "--"
    return f"{x:.{digits}f}"


def _fmt_signed(x, digits=1):
    if x is None:
        return "--"
    return f"{x:+.{digits}f}"


def _header(name: str, colspec: str, caption: str, size: str = "\\footnotesize") -> list[str]:
    return [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{name}}}",
        "\\setlength{\\tabcolsep}{2pt}",
        size,
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
    ]


def _footer() -> list[str]:
    return ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]


def latex_macros(summary: dict) -> str:
    law = summary["z1"]
    z2c = summary["z2"]["checks"]
    z3a = summary["z3a"]["checks"]
    z3b = summary["z3b"]
    lines = ["% Auto-generated by code/experiments/analyze_gpu_energy_r6.py",
             "% Round-6 measured results (do not edit by hand)."]

    def M(name, val):
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    # ---- Z1 law ----
    add = law["additive_sync"]; ovl = law["overlap_bound"]
    M("GpuRSixLawAddN", add["n"])
    M("GpuRSixLawAddMedPct", _fmt_signed(add["median_pct"], 1))
    M("GpuRSixLawAddMinPct", _fmt_signed(add["min_pct"], 1))
    M("GpuRSixLawAddMaxPct", _fmt_signed(add["max_pct"], 1))
    M("GpuRSixLawOvlN", ovl["n"])
    M("GpuRSixLawOvlMedPct", _fmt_signed(ovl["median_pct"], 1))
    M("GpuRSixLawOvlMinPct", _fmt_signed(ovl["min_pct"], 1))
    M("GpuRSixLawOvlMaxPct", _fmt_signed(ovl["max_pct"], 1))
    fa = law["fitted_all"]
    M("GpuRSixLawAFpSixteen", _fmt(fa["a_dtype_flops"].get("fp16", 0) / 1e12, 1))
    M("GpuRSixLawAFpThreeTwo", _fmt(fa["a_dtype_flops"].get("fp32", 0) / 1e12, 1))
    M("GpuRSixLawPsi", _fmt(fa.get("psi"), 2))
    M("GpuRSixLawPreInsMedPct", _fmt(law["prefill_tcomp_insample"]["median_abs_pct"], 1))
    M("GpuRSixLawPreInsMaxPct", _fmt(law["prefill_tcomp_insample"]["max_abs_pct"], 1))
    M("GpuRSixLawPreLomoMedPct", _fmt(law["tcomp_prefill_lomo"]["median_abs_pct"], 1))
    M("GpuRSixLawPreLomoMaxPct", _fmt(law["tcomp_prefill_lomo"]["max_abs_pct"], 1))
    M("GpuRSixLawPreLoroMedPct", _fmt(law["tcomp_prefill_loro"]["median_abs_pct"], 1))
    M("GpuRSixLawPreLoroMaxPct", _fmt(law["tcomp_prefill_loro"]["max_abs_pct"], 1))
    M("GpuRSixLawTcompLomoMedPct", _fmt(law["tcomp_lomo"]["median_abs_pct"], 1))
    M("GpuRSixLawTcompLomoPninPct", _fmt(law["tcomp_lomo"]["p90_abs_pct"], 1))
    M("GpuRSixLawTcompLomoMaxPct", _fmt(law["tcomp_lomo"]["max_abs_pct"], 1))
    M("GpuRSixLawTcompLoroMedPct", _fmt(law["tcomp_loro"]["median_abs_pct"], 1))
    M("GpuRSixLawTcompLoroMaxPct", _fmt(law["tcomp_loro"]["max_abs_pct"], 1))
    M("GpuRSixLawStepLomoMedPct", _fmt(law["sync_step_lomo"]["median_abs_pct"], 1))
    M("GpuRSixLawStepLomoPninPct", _fmt(law["sync_step_lomo"]["p90_abs_pct"], 1))
    M("GpuRSixLawStepLomoMaxPct", _fmt(law["sync_step_lomo"]["max_abs_pct"], 1))
    M("GpuRSixLawStepLomoBiasPct", _fmt_signed(law["sync_step_lomo"]["median_signed_pct"], 1))
    M("GpuRSixLawRbLomoMedPct", _fmt(law["rb_lomo"]["median_abs_pct"], 1))
    M("GpuRSixLawRbLomoMaxPct", _fmt(law["rb_lomo"]["max_abs_pct"], 1))
    ef = law["energy_fit"]
    M("GpuRSixLawEFlopFpSixteen", _fmt(ef["e_flop_fp16_pj"], 2))
    M("GpuRSixLawEFlopFpThreeTwo", _fmt(ef["e_flop_fp32_pj"], 1))
    M("GpuRSixLawEMemPjBit", _fmt(ef["e_mem_pj_per_bit"], 1))
    M("GpuRSixLawEnN", ef["n"])
    M("GpuRSixLawEnInMedPct", _fmt(ef["insample_median_abs_pct"], 1))
    M("GpuRSixLawEnLomoMedPct", _fmt(law["energy_lomo"]["median_abs_pct"], 1))
    M("GpuRSixLawEnLomoPninPct", _fmt(law["energy_lomo"]["p90_abs_pct"], 1))
    M("GpuRSixLawEnLomoMaxPct", _fmt(law["energy_lomo"]["max_abs_pct"], 1))
    M("GpuRSixLawEnLoroMedPct", _fmt(law["energy_loro"]["median_abs_pct"], 1))
    M("GpuRSixLawEnLoroMaxPct", _fmt(law["energy_loro"]["max_abs_pct"], 1))
    ob = law["offload_boundary"]
    M("GpuRSixLawBoundN", ob["n"])
    M("GpuRSixLawBoundAgree", ob["agree"])
    M("GpuRSixLawBoundAccPct", _fmt(ob["agree_pct"], 1))
    M("GpuRSixLawRbFromFMedPct", _fmt(law["rb_from_f_median_abs_pct"], 1))
    # ---- Z2 ----
    M("GpuRSixKvTransitionTokens", f"{int(round(summary['z2']['transition_tokens'])):,}".replace(",", "{,}"))
    M("GpuRSixKvPerTokenB", summary["z2"].get("kv_bytes_per_token") or "--")
    M("GpuRSixKvWeightBytesGB", _fmt((summary["z2"].get("weight_bytes") or 0) / 1e9, 2))
    M("GpuRSixKvMaxKvOverWeight", _fmt(z2c.get("max_kv_over_weight"), 2))
    M("GpuRSixKvResMinMs", _fmt(z2c.get("min_t_step_resident_ms"), 1))
    M("GpuRSixKvResMaxMs", _fmt(z2c.get("max_t_step_resident_ms"), 1))
    M("GpuRSixKvSyncMinMs", _fmt(z2c.get("min_t_step_sync_ms"), 1))
    M("GpuRSixKvSyncMaxMs", _fmt(z2c.get("max_t_step_sync_ms"), 1))
    M("GpuRSixKvPredMedPct", _fmt(z2c.get("z2_h1_pred_err_pct", {}).get("median_abs_pct"), 1))
    M("GpuRSixKvPredMaxPct", _fmt(z2c.get("z2_h1_pred_err_pct", {}).get("max_abs_pct"), 1))
    M("GpuRSixKvRbSyncMin", _fmt(z2c.get("rb_sync_min"), 2))
    M("GpuRSixKvRbSyncMax", _fmt(z2c.get("rb_sync_max"), 2))
    M("GpuRSixKvRbOneKvOverWeight", _fmt(z2c.get("rb_one_needs_kv_over_weight"), 1))
    M("GpuRSixKvRbOneNeedBytesGB", _fmt(z2c.get("rb_one_needs_total_bytes_gb"), 1))
    M("GpuRSixKvRbOneNeedTransferS", _fmt((z2c.get("t_transfer_max_kv_point_ms") or 0) / 1e3, 2))
    M("GpuRSixKvAchMaxGBs", _fmt(z2c.get("achieved_gbs_max_kv_point"), 1))
    er = z2c.get("etok_resident_min") or {}
    ex = z2c.get("etok_resident_max") or {}
    M("GpuRSixKvEtokMin", _fmt(er.get("value"), 2))
    M("GpuRSixKvEtokMinB", er.get("batch", "--"))
    M("GpuRSixKvEtokMinS", er.get("prompt_len", "--"))
    M("GpuRSixKvEtokMax", _fmt(ex.get("value"), 2))
    M("GpuRSixKvEtokMaxB", ex.get("batch", "--"))
    M("GpuRSixKvEtokMaxS", ex.get("prompt_len", "--"))
    M("GpuRSixKvLogitValidPct", _fmt((z2c.get("logit_valid_frac") or 0) * 100, 0))
    # ---- Z3a ----
    mi = next(iter(summary["z3a"]["model_info"].values()), {})
    M("GpuRSixQwenName", str(mi.get("model_id") or "--").split("/")[-1])
    M("GpuRSixQwenParamsB", _fmt((mi.get("n_params") or 0) / 1e9, 2))
    M("GpuRSixQwenLayers", mi.get("n_layers") or "--")
    M("GpuRSixQwenHeads", mi.get("n_heads") or "--")
    M("GpuRSixQwenKvHeads", mi.get("n_kv_heads") or "--")
    M("GpuRSixQwenHeadDim", mi.get("head_dim") or "--")
    M("GpuRSixQwenPrefillMs", _fmt(z3a.get("prefill_t_comp_ms"), 1))
    M("GpuRSixQwenTflops", _fmt(z3a.get("prefill_tflops"), 1))
    M("GpuRSixQwenKappa", _fmt(z3a.get("prefill_efficiency_kappa"), 3))
    M("GpuRSixQwenPrefillErrPct", _fmt_signed(z3a.get("prefill_proj_err_pct"), 1))
    M("GpuRSixQwenPrefillJTok", _fmt(z3a.get("prefill_j_per_token"), 3))
    M("GpuRSixQwenDecodeMs", _fmt(next((_mean(r["t_step_ms"]) for r in summary["z3a"]["rows"]
                                          if r["phase"] == "decode" and r["policy"] == "resident"), None), 1))
    M("GpuRSixQwenDecodeJ", _fmt(next((_mean(r["energy_per_step_j"]) for r in summary["z3a"]["rows"]
                                        if r["phase"] == "decode" and r["policy"] == "resident"), None), 2))
    M("GpuRSixQwenKvTokenB", z3a.get("kv_bytes_per_token") or "--")
    M("GpuRSixQwenKvRatio", _fmt((196608.0 / z3a["kv_bytes_per_token"]) if z3a.get("kv_bytes_per_token") else None, 1))
    ttr = z3a.get("transfer_err_pct") or {}
    M("GpuRSixQwenTransferErrPre", _fmt_signed(ttr.get("prefill"), 1))
    M("GpuRSixQwenTransferErrDec", _fmt_signed(ttr.get("decode"), 1))
    M("GpuRSixQwenSyncOverResPre", _fmt(z3a.get("sync_over_resident_prefill"), 2))
    M("GpuRSixQwenSyncOverResDec", _fmt(z3a.get("sync_over_resident_decode"), 2))
    M("GpuRSixQwenLogitValidPct", _fmt((z3a.get("logit_valid_frac_min") or 0) * 100, 0))
    # prefill compute efficiency of the OPT checkpoints in the same session (kappa)
    _kp = []
    for r in summary["z3b"]["rows"]:
        if r["tag"].startswith("opt") and r["phase"] == "prefill" and r["policy"] == "resident":
            tc = _mean(r["t_comp_ms"])
            if tc and r.get("decoder_bytes"):
                ndec = r["decoder_bytes"] / 2.0
                _kp.append(2.0 * ndec * 512.0 / (tc / 1e3) / 65.0e12)
    if _kp:
        M("GpuRSixKappaOPTMin", _fmt(min(_kp), 3))
        M("GpuRSixKappaOPTMax", _fmt(max(_kp), 3))
    fp = z2c.get("failed_points") or []
    M("GpuRSixKvFailedN", len(fp))
    if fp:
        M("GpuRSixKvFailedBS", ", ".join(f"{p['batch']}\\times{p['seq_len']}" for p in fp))
        M("GpuRSixKvFailedErr", "CUDA out of memory" if any("OutOfMemory" in (p.get("error") or "") for p in fp) else "failed")
    # ---- Z3b ----
    M("GpuRSixRepIdleW", _fmt(z3b["idle"].get("mean_w"), 1))
    M("GpuRSixRepIdleRFiveW", _fmt(z3b["idle"].get("r5_idle_w"), 1))
    M("GpuRSixRepIdleDiffPct", _fmt_signed(_pct(z3b["idle"].get("mean_w"), z3b["idle"].get("r5_idle_w")), 1))
    M("GpuRSixRepStepMedPct", _fmt(z3b["checks"].get("t_step_spread_pct"), 1))
    M("GpuRSixRepStepMaxPct", _fmt(z3b["checks"].get("t_step_max_spread_pct"), 1))
    M("GpuRSixRepEnMedPct", _fmt(z3b["checks"].get("energy_spread_pct"), 1))
    M("GpuRSixRepEnMaxPct", _fmt(z3b["checks"].get("energy_max_spread_pct"), 1))
    M("GpuRSixRepLogitValidPct", _fmt((z3b["checks"].get("logit_valid_frac_min") or 0) * 100, 0))
    M("GpuRSixRepDecStepMedPct", _fmt(z3b["checks"].get("t_step_spread_pct_decode"), 1))
    M("GpuRSixRepDecStepMaxPct", _fmt(z3b["checks"].get("t_step_max_spread_pct_decode"), 1))
    # ---- Z3C (corrected-cache re-measurement of Round-5 decode blocks) ----
    z3c = summary.get("z3c", {})
    c3 = z3c.get("checks", {})
    M("GpuRSixCorrKvResFirstMs", _fmt(c3.get("resident_first_ms"), 1))
    M("GpuRSixCorrKvResLastMs", _fmt(c3.get("resident_last_ms"), 1))
    M("GpuRSixCorrKvResRatio", _fmt(c3.get("resident_ratio"), 2))
    M("GpuRSixCorrKvResERatio", _fmt(c3.get("resident_energy_ratio"), 2))
    M("GpuRSixCorrKvSyncFirstMs", _fmt(c3.get("sync_pinned_first_ms"), 1))
    M("GpuRSixCorrKvSyncLastMs", _fmt(c3.get("sync_pinned_last_ms"), 1))
    M("GpuRSixCorrKvSyncRatio", _fmt(c3.get("sync_pinned_ratio"), 2))
    kvr = [r for r in z3c.get("kv_sweep", []) if r["policy"] == "resident"]
    if kvr:
        M("GpuRSixCorrKvFirstS", kvr[0]["seq_len"])
        M("GpuRSixCorrKvLastS", kvr[-1]["seq_len"])
        M("GpuRSixCorrKvFirstKVMb", _fmt((kvr[0].get("kv_bytes") or 0) / 1e6, 0))
        M("GpuRSixCorrKvLastKVMb", _fmt((kvr[-1].get("kv_bytes") or 0) / 1e6, 0))
    gd = z3c.get("gap_decode") or {}
    M("GpuRSixCorrGapOffMinRatio", _fmt(gd.get("off_ratio_min"), 1))
    M("GpuRSixCorrGapOffMaxRatio", _fmt(gd.get("off_ratio_max"), 1))
    sp = gd.get("overlap_speedup") or {}
    M("GpuRSixCorrGapOvlSpeedup", _fmt(sp.get(0.25), 2))
    M("GpuRSixCorrGapOvlSpeedupHalf", _fmt(sp.get(0.5), 2))
    M("GpuRSixCorrGapRbMin", _fmt(gd.get("rb_min"), 3))
    M("GpuRSixCorrGapRbMax", _fmt(gd.get("rb_max"), 3))
    M("GpuRSixCorrGapResMs", _fmt(gd.get("resident_ms"), 1))
    M("GpuRSixCorrLogitValidPct", _fmt((gd.get("logit_valid_frac") or 0) * 100, 0))
    # anchor macros for 6.7B and 2.7B
    for tag, nm in (("opt2p7b", "TwoSeven"), ("opt6p7b", "SixSeven")):
        for phase, pn in (("prefill", "Pre"), ("decode", "Dec")):
            for pol, pln in (("resident", "Res"), ("sync_pinned", "Sync")):
                r = next((x for x in summary["z3b"]["rows"] if x["tag"] == tag and x["phase"] == phase
                          and x["policy"] == pol), None)
                if r:
                    M(f"GpuRSixRep{nm}{pn}{pln}Ms", _fmt(_mean(r["t_step_ms"]), 1))
                    M(f"GpuRSixRep{nm}{pn}{pln}J", _fmt(_mean(r["energy_per_step_j"]), 2))
                    pr = next((p for p in summary["z3b"]["pairs"] if p["tag"] == tag and p["phase"] == phase
                               and p["policy"] == pol and p["field"] == "t_step_ms"), None)
                    if pr:
                        M(f"GpuRSixRep{nm}{pn}{pln}DiffPct", _fmt_signed(pr["rel_diff_pct"], 1))
                    if pol == "sync_pinned":
                        M(f"GpuRSixRep{nm}{pn}Rb", _fmt(_mean(r["r_b"]), 3))
    # ---- crossover with R6 idle ----
    cr6 = summary.get("crossover_r6", {})
    ch = cr6.get("checks", {})
    d1 = ch.get("dual_vs_resident", {})
    d2 = ch.get("dual_vs_host_sync", {})
    if d1:
        M("GpuRSixCrossSStar", _fmt(d1.get("crossover_speedup_s_star"), 2))
        M("GpuRSixCrossMeasSpeedup", _fmt(d1.get("measured_speedup"), 2))
        M("GpuRSixCrossPredErrPct", _fmt_signed(d1.get("pred_err_pct"), 1))
    if d2:
        M("GpuRSixCrossHostSStar", _fmt(d2.get("crossover_speedup_s_star"), 2))
        M("GpuRSixCrossHostPredErrPct", _fmt_signed(d2.get("pred_err_pct"), 1))
    return "\n".join(lines) + "\n"


def table_law(summary: dict) -> str:
    law = summary["z1"]
    add = law["additive_sync"]; ovl = law["overlap_bound"]
    rows = [
        ("Additive sync bound $T_{\\mathrm{comp}}+T_{\\mathrm{transfer}}$ vs $T_{\\mathrm{step}}$ (exposure, measured $T_{\\mathrm{comp}}$)",
         f"{add['n']}", "measured inputs",
         f"{_fmt_signed(add['median_pct'],1)}\\% (range {_fmt_signed(add['min_pct'],1)} to {_fmt_signed(add['max_pct'],1)}\\%)", "--"),
        ("Overlap lower bound $\\max(T_{\\mathrm{comp}},T_{\\mathrm{transfer}})$ vs $T_{\\mathrm{step}}$",
         f"{ovl['n']}", "measured inputs",
         f"{_fmt_signed(ovl['median_pct'],1)}\\% (range {_fmt_signed(ovl['min_pct'],1)} to {_fmt_signed(ovl['max_pct'],1)}\\%)", "--"),
        ("Prefill $T_{\\mathrm{comp}}=2N_{\\mathrm{dec}}n_{\\mathrm{tok}}/A_{\\mathrm{dtype}}$",
         f"{law['tcomp_prefill_lomo']['n']}",
         f"{_fmt(law['prefill_tcomp_insample']['median_abs_pct'],1)}\\% / {_fmt(law['prefill_tcomp_insample']['max_abs_pct'],1)}\\%",
         f"{_fmt(law['tcomp_prefill_lomo']['median_abs_pct'],1)}\\% / {_fmt(law['tcomp_prefill_lomo']['max_abs_pct'],1)}\\%",
         f"{_fmt(law['tcomp_prefill_loro']['median_abs_pct'],1)}\\% / {_fmt(law['tcomp_prefill_loro']['max_abs_pct'],1)}\\%"),
        ("$T_{\\mathrm{comp}}=\\max(\\mathrm{arith},\\,\\mathrm{stream})$ all phases",
         f"{law['tcomp_lomo']['n']}", "--",
         f"{_fmt(law['tcomp_lomo']['median_abs_pct'],1)}\\% / p90 {_fmt(law['tcomp_lomo']['p90_abs_pct'],1)}\\% / max {_fmt(law['tcomp_lomo']['max_abs_pct'],1)}\\%",
         f"{_fmt(law['tcomp_loro']['median_abs_pct'],1)}\\% / max {_fmt(law['tcomp_loro']['max_abs_pct'],1)}\\%"),
        ("Sync step $T_{\\mathrm{step}}=T_{\\mathrm{comp}}+D/B_{\\mathrm{slow}}$ (predicted $T_{\\mathrm{comp}}$)",
         f"{law['sync_step_lomo']['n']}", "--",
         f"{_fmt(law['sync_step_lomo']['median_abs_pct'],1)}\\% / p90 {_fmt(law['sync_step_lomo']['p90_abs_pct'],1)}\\% / max {_fmt(law['sync_step_lomo']['max_abs_pct'],1)}\\%", "--"),
        ("$R_B=T_{\\mathrm{comp}}/(D/B_{\\mathrm{slow}})$ (predicted $T_{\\mathrm{comp}}$)",
         f"{law['rb_lomo']['n']}", "--",
         f"{_fmt(law['rb_lomo']['median_abs_pct'],1)}\\% / max {_fmt(law['rb_lomo']['max_abs_pct'],1)}\\%", "--"),
        ("Energy $E=P_{\\mathrm{idle}}T+e_{\\mathrm{flop}}2Nn_{\\mathrm{tok}}+e_{\\mathrm{mem}}B$",
         f"{law['energy_fit']['n']}",
         f"{_fmt(law['energy_fit']['insample_median_abs_pct'],1)}\\% / {_fmt(law['energy_fit']['insample_max_abs_pct'],1)}\\%",
         f"{_fmt(law['energy_lomo']['median_abs_pct'],1)}\\% / p90 {_fmt(law['energy_lomo']['p90_abs_pct'],1)}\\% / max {_fmt(law['energy_lomo']['max_abs_pct'],1)}\\%",
         f"{_fmt(law['energy_loro']['median_abs_pct'],1)}\\% / max {_fmt(law['energy_loro']['max_abs_pct'],1)}\\%"),
    ]
    lines = _header("tab:gpu_energy_r6_law",
                    ">{\\raggedright\\arraybackslash}p{3.55cm}cccc",
                    "\\textbf{Unified cross-architecture design law (Z1): in-sample, leave-one-model-out (LOMO) and leave-one-regime-out (LORO) prediction errors.} Median / maximum absolute relative error over all measured operating points of Rounds~4--6 (OPT-350M/1.3B/2.7B/6.7B, Qwen2.5-1.5B, T4 boards, fp32/fp16, resident/offloaded, prefill/decode, batch and context grids). Constants fitted on training folds only: achieved arithmetic throughput $A_{\\mathrm{fp16}}=" +
                    _fmt(law["fitted_all"]["a_dtype_flops"].get("fp16", 0) / 1e12, 1) + "$ TFLOPS, $A_{\\mathrm{fp32}}=" +
                    _fmt(law["fitted_all"]["a_dtype_flops"].get("fp32", 0) / 1e12, 1) + "$ TFLOPS (datasheet peak 65 and 8.1 TFLOPS), streaming fraction $\\psi=" +
                    _fmt(law["fitted_all"].get("psi"), 2) + "$ of the measured device bandwidth; $e_{\\mathrm{flop}}=" +
                    _fmt(law["energy_fit"]["e_flop_fp16_pj"], 2) + "$ pJ (fp16) and $" +
                    _fmt(law["energy_fit"]["e_flop_fp32_pj"], 1) + "$ pJ (fp32) per FLOP and $e_{\\mathrm{mem}}=" +
                    _fmt(law["energy_fit"]["e_mem_pj_per_bit"], 1) + "$ pJ/bit; measured per-session idle power. $D/B_{\\mathrm{slow}}$ uses the measured pinned host link (" +
                    _fmt(summary["z1"]["constants"]["b_slow_bytes_s"] / 1e9, 2) + " GB~s$^{-1}$).")
    lines += ["Prediction & $n$ & In-sample & LOMO & LORO \\\\", "\\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def table_kv_batch(summary: dict) -> str:
    z2 = summary["z2"]
    lines = _header("tab:gpu_energy_r6_kv_batch",
                    "ccccccccccc",
                    "\\textbf{Batched KV-cache decode grid (Z2): OPT-1.3B fp16 on one T4, $B\\times S$ from 128 to 32{,}768 tokens.} Mean per-step time, energy per step and per token, isolated compute time $T_{\\mathrm{comp}}$, $R_B=T_{\\mathrm{comp}}/T_{\\mathrm{transfer}}$ (sync $f=0.5$, 12 of 24 layers host-pinned), KV bytes per step and its ratio to decoder weights, achieved bytes per second and logit validity. $n=10$ windows per point. The predicted weight-to-KV transition $(B\\cdot S)^*=W_{\\mathrm{dec}}/k_{KV}$ is " +
                    f"{int(round(summary['z2']['transition_tokens'])):,}".replace(",", "{,}") +
                    " tokens ($W_{\\mathrm{dec}}=" + _fmt((summary["z2"].get("weight_bytes") or 0) / 1e9, 2) +
                    "$ GB, $k_{KV}=" + str(summary["z2"].get("kv_bytes_per_token")) + "$ B/token).")
    lines += ["$B$ & $S$ & policy & KV (MB) & KV/$W$ & $T_{\\mathrm{step}}$ (ms) & $E$/step (J) & $E$/token (J) & $R_B$ & GB~s$^{-1}$ & logit \\\\",
              "\\midrule"]
    for r in z2["rows"]:
        pol = "res" if r["policy"] == "resident" else "sync"
        lines.append(f"{r['batch']} & {r['prompt_len']} & {pol} & {_fmt((r['kv_bytes_per_step'] or 0)/1e6, 1)} & "
                     f"{_fmt(r['kv_over_weight'], 2)} & {_fmt(_mean(r['t_step_ms']), 1)} & "
                     f"{_fmt(_mean(r['energy_per_step_j']), 2)} & {_fmt(_mean(r['energy_per_token_j']), 2)} & "
                     f"{_fmt(_mean(r['r_b']), 2)} & {_fmt(_mean(r['achieved_gbs']), 1)} & "
                     f"{_fmt(r['logit_valid_frac'], 2)} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def table_family(summary: dict) -> str:
    rows = []
    for r in summary["z3a"]["rows"]:
        rows.append(r)
    # include OPT-2.7B/6.7B from Z3b as the OPT reference rows
    for r in summary["z3b"]["rows"]:
        rows.append(r)
    lines = _header("tab:gpu_energy_r6_family",
                    "lccccccc",
                    "\\textbf{Second model family (Z3a) beside the OPT checkpoints repeated in the same session (Z3b).} Qwen2.5-1.5B (GQA, SwiGLU, RMSNorm, RoPE) and OPT-2.7B/6.7B (MHA, ReLU, LayerNorm, learned positions), fp16 on one T4, $T=512$ prefill and adaptive-window decode. Prefill arithmetic throughput $2N_{\\mathrm{dec}}T/T_{\\mathrm{comp}}$ against the datasheet 65 TFLOPS; sync $f=0.5$ uses 12 of the checkpoint's layers host-pinned. $\\kappa$ is the fraction of datasheet peak achieved.")
    lines += ["Model & phase & policy & $T_{\\mathrm{comp}}$ (ms) & $T_{\\mathrm{step}}$ (ms) & $E$/step (J) & $R_B$ & logit \\\\", "\\midrule"]
    for r in rows:
        pol_tex = r["policy"].replace("_", "\\_")
        lines.append(f"{r['model_id'].split('/')[-1]} & {r['phase']} & {pol_tex} & "
                     f"{_fmt(_mean(r['t_comp_ms']), 1)} & {_fmt(_mean(r['t_step_ms']), 1)} & "
                     f"{_fmt(_mean(r['energy_per_step_j']), 2)} & {_fmt(_mean(r['r_b']), 2)} & "
                     f"{_fmt(r['logit_valid_frac'], 2)} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def table_repeat(summary: dict) -> str:
    z3b = summary["z3b"]
    lines = _header("tab:gpu_energy_r6_repeat",
                    "lccc",
                    "\\textbf{Second-session reproducibility (Z3b): Round-5 session vs Round-6 session.} Same tensor grids, same probe code path, fresh Kaggle Tesla T4 $\\times$2 runtime. Per-board idle power (3 blocks of 10 s after a 20 s settle) and every OPT-2.7B/OPT-6.7B anchor (resident and sync $f=0.5$, prefill and decode) with its relative difference $(R6-R5)/R5$.")
    lines += ["Anchor & R6 & R5 & diff (\\%) \\\\", "\\midrule"]
    lines.append(f"Idle power (W, board mean) & {_fmt(z3b['idle'].get('mean_w'), 1)} & {_fmt(z3b['idle'].get('r5_idle_w'), 1)} & "
                 f"{_fmt_signed(_pct(z3b['idle'].get('mean_w'), z3b['idle'].get('r5_idle_w')), 1)} \\\\")
    for p in z3b["pairs"]:
        if p["field"] not in ("t_step_ms", "energy_per_step_j"):
            continue
        unit = "ms" if p["field"] == "t_step_ms" else "J"
        pol_tex = p["policy"].replace("_", "\\_")
        lines.append(f"{p['model_id'].split('/')[-1]} {p['phase']} {pol_tex} ({unit}) & "
                     f"{_fmt(p['r6'], 2)} & {_fmt(p['r5'], 2)} & {_fmt_signed(p['rel_diff_pct'], 1)} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# figure (main display item): the integrated measured design law
# ---------------------------------------------------------------------------
def make_figure(summary: dict, points: list[dict], consts: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    plt.rcParams.update({"font.size": 7.2, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), dpi=300)
    ax = axes[0, 0]

    # ---------------- Panel a: predicted vs measured step energy (LOMO constants)
    epts = [p for p in points if p.get("e_step") and p.get("p_idle_w")]
    coef = _fit_energy(epts)  # in-sample fitted constants for display; LOMO error annotated
    xs, ys, cols, marks = [], [], [], []
    for p in epts:
        xs.append(_predict_energy(p, coef))
        ys.append(p["e_step"])
        if p["src"] == "r6" and p["phase"] == "decode" and p["batch"] > 1:
            cols.append("#d62728"); marks.append("^")
        elif p["phase"] == "prefill":
            cols.append("#1f77b4"); marks.append("o")
        else:
            cols.append("#2ca02c"); marks.append("s")
    for x, y, c, m in zip(xs, ys, cols, marks):
        ax.scatter(x, y, s=9, c=c, marker=m, alpha=0.75, linewidths=0)
    lo = min(min(xs), min(ys)) * 0.6
    hi = max(max(xs), max(ys)) * 1.6
    ax.plot([lo, hi], [lo, hi], "k-", lw=0.6)
    ax.plot([lo, hi], [lo * 1.3, hi * 1.3], "k:", lw=0.5)
    ax.plot([lo, hi], [lo / 1.3, hi / 1.3], "k:", lw=0.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted step energy $E_{\\mathrm{pred}}$ (J)")
    ax.set_ylabel("Measured step energy $E$ (J)")
    _n_models = len({_model_group(p) for p in points if p.get("e_step")})
    ax.set_title(f"a  Energy law across {_n_models} checkpoints", loc="left", fontsize=7.5, fontweight="bold")
    ef = summary["z1"]["energy_fit"]
    el = summary["z1"]["energy_lomo"]
    ax.text(0.03, 0.97,
            "$E=P_{\\mathrm{idle}}T + e_{\\mathrm{flop}}\\mathrm{FLOPs} + e_{\\mathrm{mem}}B$\n"
            f"in-sample median {_fmt(ef['insample_median_abs_pct'], 1)}%\n"
            f"LOMO median {_fmt(el['median_abs_pct'], 1)}%, p90 {_fmt(el['p90_abs_pct'], 1)}%\n"
            f"n={ef['n']} measured points",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.6)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#1f77b4", markersize=3.5, label="prefill"),
               Line2D([0], [0], marker="s", color="none", markerfacecolor="#2ca02c", markersize=3.5, label="decode"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor="#d62728", markersize=3.5, label="batched decode (Z2)")]
    ax.legend(handles=handles, loc="lower right", fontsize=5.4, frameon=False)

    # ---------------- Panel b: offload boundary R_B vs f with f*
    ax = axes[0, 1]
    b_slow = consts["b_slow_bytes_s"]
    for p in points:
        if p["D"] <= 0 or not p.get("r_b") or not p.get("t_comp"):
            continue
        ax.scatter(p["f"], p["r_b"], s=8, c="#1f77b4" if p["phase"] == "prefill" else "#2ca02c",
                   marker="o" if p["phase"] == "prefill" else "s", alpha=0.7, linewidths=0)
    ax.axhline(1.0, color="k", lw=0.7)
    ob_rows = summary["z1"]["offload_boundary"]["rows"]
    if ob_rows:
        ax.scatter([r["f_star"] for r in ob_rows], [1.0] * len(ob_rows), marker="|",
                   c="#d62728", s=40, zorder=4, linewidths=1.0,
                   label="$f^*$ per checkpoint/phase")
        ax.legend(loc="lower right", fontsize=5.2, frameon=False)
    ax.set_yscale("log")
    ax.set_xlabel("Offloaded weight fraction $f$")
    ax.set_ylabel("Overlap ratio $R_B=T_{\\mathrm{comp}}/T_{\\mathrm{transfer}}$")
    ax.set_title("b  Offload boundary $f^*$ where $R_B=1$", loc="left", fontsize=7.5, fontweight="bold")
    ob = summary["z1"]["offload_boundary"]
    ax.text(0.03, 0.97,
            f"$f^*=T_{{\\mathrm{{comp}}}}B_{{\\mathrm{{slow}}}}/W$\n"
            f"classification {ob['agree']}/{ob['n']} agree ({_fmt(ob['agree_pct'], 1)}%)\n"
            f"$B_{{\\mathrm{{slow}}}}$ measured {_fmt(consts['b_slow_bytes_s']/1e9, 1)} GB s$^{{-1}}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.6)
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.02, 60)

    # ---------------- Panel c: batched KV-cache decode transition (Z2)
    ax = axes[1, 0]
    z2 = summary["z2"]
    res = [r for r in z2["rows"] if r["policy"] == "resident"]
    syn = [r for r in z2["rows"] if r["policy"] == "sync_pinned"]
    xs_r = [r["batch"] * r["prompt_len"] for r in res]
    ys_r = [_mean(r["t_step_ms"]) for r in res]
    ax.scatter(xs_r, ys_r, s=12, c="#2ca02c", marker="s", label="$T_{\\mathrm{step}}$ resident", linewidths=0)
    xs_s = [r["batch"] * r["prompt_len"] for r in syn]
    ys_s = [_mean(r["t_step_ms"]) for r in syn]
    ax.scatter(xs_s, ys_s, s=12, c="#ff7f0e", marker="^", label="$T_{\\mathrm{step}}$ sync $f=0.5$", linewidths=0)
    # predicted line: measured achieved rate at the smallest point times (W+KV)
    if res and z2.get("weight_bytes"):
        w = z2["weight_bytes"]
        base = min(res, key=lambda r: r["batch"] * r["prompt_len"])
        kvt = z2.get("kv_bytes_per_token") or 1
        rate = (_mean(base["achieved_gbs"]) or 0.0) * 1e9
        if rate > 0:
            xline = np.logspace(2, 4.7, 60)
            yline = (w + kvt * xline) / rate * 1e3
            ax.plot(xline, yline, color="#2ca02c", lw=0.8, ls="--",
                    label=f"predicted $(W+k_{{KV}}BS)/B_{{\\mathrm{{eff}}}}$")
    tr = z2.get("transition_tokens")
    if tr:
        ax.axvline(tr, color="k", lw=0.6, ls=":")
        ymax = max(ys_r + ys_s) if (ys_r or ys_s) else 10
        ax.text(tr * 1.12, ymax * 0.72, "$(BS)^*$", fontsize=5.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Tokens in the batch $B\\cdot S$")
    ax.set_ylabel("Decode step time (ms)")
    ax.set_title("c  Weight- to KV-dominated decode transition", loc="left", fontsize=7.5, fontweight="bold")
    zc = z2["checks"]
    ax.text(0.03, 0.97,
            f"OPT-1.3B fp16, $B\\leq16$, $S\\leq2048$\n"
            f"KV/$W$ up to {_fmt(zc.get('max_kv_over_weight'), 1)}; $(BS)^*$={int(round(tr)) if tr else '--'}\n"
            f"bytes-ratio check median {_fmt(zc.get('z2_h1_pred_err_pct', {}).get('median_abs_pct'), 1)}%\n"
            f"$R_B$ {_fmt(zc.get('rb_sync_min'), 2)}--{_fmt(zc.get('rb_sync_max'), 2)} (does not reach 1)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.6)
    ax.legend(loc="lower right", fontsize=5.2, frameon=False)

    # ---------------- Panel d: energy-bandwidth boundary + s*
    ax = axes[1, 1]
    bw = summary.get("boundary_r6", {})
    rows = bw.get("rows", [])
    off_meas = {"d2d_same": (4, 4), "d2d_peer": (4, 4), "h2d_pinned": (4, 4), "d2h_pinned": (4, -8)}
    for r in rows:
        if r.get("class") == "measured":
            ax.scatter(r["bandwidth_gbs"], r["pj_per_bit"], s=14, c="#1f77b4", marker="o", zorder=3)
            off = (4, 4)
            if r.get("short") == "GPU→host":
                off = (4, -8)
            elif r.get("short") == "Host pinned":
                off = (-10, 8)
            elif r.get("short") == "PCIe P2P":
                off = (5, 2)
            ax.annotate(r.get("short", ""), (r["bandwidth_gbs"], r["pj_per_bit"]),
                        textcoords="offset points", xytext=off, fontsize=4.8)
        elif r.get("class") == "literature":
            ax.scatter(r["bandwidth_gbs"], r["pj_per_bit"], s=14, c="#d62728", marker="D", zorder=3)
            off = (4, -7) if r.get("short") != "HBM2 (lit.)" else (4, 4)
            ax.annotate(r.get("short", ""), (r["bandwidth_gbs"], r["pj_per_bit"]),
                        textcoords="offset points", xytext=off, fontsize=4.8)
    ax.set_xlim(6, 8e3); ax.set_ylim(0.5, 3e3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Bandwidth (GB s$^{-1}$)")
    ax.set_ylabel("Energy per bit (pJ bit$^{-1}$)")
    ax.set_title("d  Energy--bandwidth boundary and $s^*$", loc="left", fontsize=7.5, fontweight="bold")
    d1 = summary.get("crossover_r6", {}).get("checks", {}).get("dual_vs_resident", {})
    if d1:
        ax.text(0.03, 0.03,
                "two-package idle-floor law\n"
                f"$s^*$={_fmt(d1.get('crossover_speedup_s_star'), 2)} vs measured {_fmt(d1.get('measured_speedup'), 2)}\n"
                f"energy-ratio error {_fmt_signed(d1.get('pred_err_pct'), 1)}%\n"
                f"$P_{{\\mathrm{{idle}}}}$ {_fmt(summary['z3b']['idle'].get('mean_w'), 1)} W (R6)",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=5.6)
    from matplotlib.lines import Line2D as L2
    h2 = [L2([0], [0], marker="o", color="none", markerfacecolor="#1f77b4", markersize=3.5, label="measured link"),
          L2([0], [0], marker="D", color="none", markerfacecolor="#d62728", markersize=3.5, label="literature per-bit energy")]
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.0, 0.72), fontsize=5.0, frameon=False)

    for a in axes.flat:
        a.tick_params(labelsize=6)
    fig.tight_layout(pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def boundary_rows(r4_summary, r2_summary, r5_summary, r6_summary, tiers) -> dict:
    """Energy-bandwidth boundary rows: measured / literature / datasheet (labelled)."""
    rows = []
    links = {r["kind"]: r for r in (r4_summary.get("links", {}).get("measured", []) or [])
             if r.get("size_mib") == 512}
    for kind, short, cls in (("d2d_same", "GDDR6 on-board", "measured"),
                             ("d2d_peer", "PCIe P2P", "measured"),
                             ("h2d_pinned", "Host pinned", "measured"),
                             ("d2h_pinned", "GPU→host", "measured")):
        r = links.get(kind)
        if r:
            rows.append({"short": short, "bandwidth_gbs": r["bandwidth_gbs"],
                         "pj_per_bit": r["energy_gross_pj_per_bit"], "class": cls})
    # Round-5 boundary rows (measured columns)
    try:
        r5b = (r5_summary.get("boundary", {}) or {}).get("rows", [])
        for r in r5b:
            if r.get("class") == "measured" or str(r.get("kind", "")).startswith("measured"):
                pass
    except Exception:
        pass
    # literature constants
    rows.append({"short": "HBM2 (lit.)", "bandwidth_gbs": 900.0, "pj_per_bit": E_HBM2_PJ_BIT,
                 "class": "literature"})
    rows.append({"short": "DRAM I/O (lit.)", "bandwidth_gbs": 51.2, "pj_per_bit": 30.0,
                 "class": "literature"})
    rows.append({"short": "SRAM (lit.)", "bandwidth_gbs": 4000.0, "pj_per_bit": 0.9,
                 "class": "literature"})
    # datasheet bandwidths (placed at the literature/measured per-bit anchor of their class is NOT done:
    # datasheet points carry no per-bit energy; they are plotted at the HBM2 reference only as
    # horizontal ticks would be misleading, so they are listed in the SI boundary table instead)
    rows.append({"short": "HBM3e H200 (ds)", "bandwidth_gbs": 4800.0, "pj_per_bit": E_HBM2_PJ_BIT,
                 "class": "datasheet"})
    rows.append({"short": "HBM3 H100 (ds)", "bandwidth_gbs": 3350.0, "pj_per_bit": E_HBM2_PJ_BIT,
                 "class": "datasheet"})
    rows.append({"short": "PCIe Gen5 (ds)", "bandwidth_gbs": 63.0, "pj_per_bit": 60.0,
                 "class": "datasheet"})
    return {"rows": rows,
            "note": "measured links from R4 X1 512 MiB; literature HBM2 3.9 pJ/bit (O'Connor 2017), "
                    "DRAM I/O 20-40 pJ/bit (plotted at the 30 pJ/bit midpoint) and SRAM 0.16-1.6 pJ/bit (Horowitz 2014); datasheet bandwidths "
                    "NVIDIA H100/H200 and PCIe Gen5; datasheet points carry no measured per-bit energy and are "
                    "drawn at the HBM2 reference only as bandwidth anchors (labelled datasheet)."}


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------
def analyze_z3c(recs: list[dict], info: dict) -> dict:
    """Corrected-cache re-measurement of the Round-5 decode blocks (Z3C):
    Y3 gap grid (OPT-1.3B fp32 decode), Y4a batch sweep (prefill),
    Y4b KV-cache sweep (OPT-350M fp32 decode, batch 1)."""
    out: dict = {"rows": [], "checks": {}}
    gap = [r for r in recs if r.get("experiment") == "gap_decode"]
    if gap:
        res = [r for r in gap if r.get("planned_f") == 1.0]
        off = [r for r in gap if (r.get("bytes_transferred") or 0) > 0]
        res_t = _mean(_stats([r.get("t_step_s") for r in res]))
        off_by = {}
        for r in off:
            key = (r.get("policy"), r.get("planned_f"))
            off_by.setdefault(key, []).append(r)
        off_t = [ _mean(_stats([x.get("t_step_s") for x in v])) for v in off_by.values() if v]
        ovl = {k: _mean(_stats([x.get("t_step_s") for x in v])) for k, v in off_by.items()
               if k[0] in ("overlap_pinned",)}
        syn = {k[1]: _mean(_stats([x.get("t_step_s") for x in v])) for k, v in off_by.items()
               if k[0] == "sync_pinned"}
        sp = {}
        for fv, ts in syn.items():
            if fv in (0.25, 0.5) and fv in ovl:
                pass
        # overlap speed-up at the same f (sync / overlap)
        sp = {}
        for k, v in off_by.items():
            if k[0] == "overlap_pinned":
                sv = syn.get(k[1])
                if sv:
                    sp[k[1]] = sv / _mean(_stats([x.get("t_step_s") for x in v]))
        rbs = [r.get("r_b") for r in off if r.get("r_b") not in (None, 0)]
        out["gap_decode"] = {
            "n": len(gap), "n_resident": len(res), "resident_ms": (res_t * 1e3 if res_t else None),
            "off_ratio_min": (min(off_t) / res_t) if (off_t and res_t) else None,
            "off_ratio_max": (max(off_t) / res_t) if (off_t and res_t) else None,
            "overlap_speedup": sp,
            "rb_min": min(rbs) if rbs else None, "rb_max": max(rbs) if rbs else None,
            "logit_valid_frac": (sum(1 for r in gap if r.get("logit_valid")) / len(gap)) if gap else None,
        }
    kv = [r for r in recs if r.get("experiment") == "kv_sweep"]
    if kv:
        rows = []
        for (S, pol), rs in _group(kv, ("prompt_len", "policy")).items():
            rows.append({"seq_len": S, "policy": pol,
                         "t_step_ms": (_mean(_stats([r.get("t_step_s") for r in rs])) or 0) * 1e3,
                         "energy_j": _mean(_stats([r.get("energy_per_step_j") for r in rs])),
                         "kv_bytes": rs[0].get("kv_bytes_per_step"),
                         "t_comp_ms": (_mean(_stats([r.get("t_comp_iso_s") for r in rs])) or 0) * 1e3,
                         "logit_valid_frac": sum(1 for r in rs if r.get("logit_valid")) / len(rs)})
        rows.sort(key=lambda r: (r["policy"], r["seq_len"]))
        out["kv_sweep"] = rows
        for pol in ("resident", "sync_pinned"):
            rr = [r for r in rows if r["policy"] == pol]
            if rr:
                t0, t1 = rr[0]["t_step_ms"], rr[-1]["t_step_ms"]
                e0, e1 = rr[0]["energy_j"], rr[-1]["energy_j"]
                out["checks"][f"{pol}_first_ms"] = t0
                out["checks"][f"{pol}_last_ms"] = t1
                out["checks"][f"{pol}_ratio"] = (t1 / t0) if t0 else None
                out["checks"][f"{pol}_energy_ratio"] = (e1 / e0) if e0 else None
    return out


# ---------------------------------------------------------------------------
# Round-7 W1: clock-aware reformulation of the design law
# ---------------------------------------------------------------------------
def _theta(p: dict) -> float:
    c = p.get("clk_mean")
    if not c:
        return 1.0
    return float(c) / F_REF_CLOCK_MHZ


def _ranks(vals: list[float]) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    ranks[order] = np.arange(len(vals), dtype=float)
    # average ties
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman(x: list[float], y: list[float]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    ra = _ranks(a)
    rb = _ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else None


def _energy_fit_gamma(points: list[dict], gamma: float) -> np.ndarray:
    """Least-squares coefficients of
    E_step = P_idle*T_step + e_flop(dtype)*2N n_tok + e_mem*bytes*theta^gamma
    on the given (training) points; gamma is the clock exponent (0 = Round-6)."""
    y = np.array([p["e_step"] for p in points], dtype=float)
    x0 = np.array([p["p_idle_w"] * p["t_step"] for p in points], dtype=float)
    cols = []
    for p in points:
        fl = 2.0 * p["N_dec"] * p["n_tok"]
        cols.append([fl if p["dtype"] == "fp16" else 0.0,
                     fl if p["dtype"] == "fp32" else 0.0,
                     p["bytes_moved"] * (_theta(p) ** gamma)])
    A = np.array(cols, dtype=float)
    coef, *_ = np.linalg.lstsq(A, y - x0, rcond=None)
    return coef


def _energy_pred_gamma(p: dict, coef, gamma: float) -> float:
    fl = 2.0 * p["N_dec"] * p["n_tok"]
    return (p["p_idle_w"] * p["t_step"]
            + (coef[0] if p["dtype"] == "fp16" else coef[1]) * fl
            + coef[2] * p["bytes_moved"] * (_theta(p) ** gamma))


def _err_summary(errs: list[float]) -> dict:
    return {"n": len(errs),
            "median_abs_pct": _median([abs(x) for x in errs]),
            "p90_abs_pct": _p90abs(errs),
            "max_abs_pct": _maxabs(errs),
            "median_signed_pct": _median(errs)}


def _energy_metrics(pts: list[dict], gamma: float, gamma_fit: bool = False) -> dict:
    """In-sample, LOMO (leave-one-model-out) and LORO (leave-one-regime-out)
    relative energy errors for the clock-aware energy model."""
    models = sorted(set(_model_group(p) for p in pts))
    regimes = sorted(set(_regime_group(p) for p in pts))
    coef = _energy_fit_gamma(pts, gamma)
    in_err = [(_energy_pred_gamma(p, coef, gamma) - p["e_step"]) / p["e_step"] * 100.0
              for p in pts]
    out = {
        "gamma": gamma,
        "coef": {"e_flop_fp16_pj": float(coef[0]) * 1e12,
                 "e_flop_fp32_pj": float(coef[1]) * 1e12,
                 "e_mem_ref_pj_per_bit": float(coef[2]) * 1e12 / 8.0},
        "insample": _err_summary(in_err),
    }
    lomo, worst, gsel, pairs = [], [], {}, []
    for g in models:
        tr = [p for p in pts if _model_group(p) != g]
        te = [p for p in pts if _model_group(p) == g]
        if len(tr) < 4 or not te:
            continue
        if gamma_fit:
            best = None
            for gg in GAMMA_GRID:
                cc = _energy_fit_gamma(tr, gg)
                sse = sum(((_energy_pred_gamma(p, cc, gg) - p["e_step"]) / p["e_step"]) ** 2
                          for p in tr)
                if best is None or sse < best[0]:
                    best = (sse, gg, cc)
            _, gg, cc = best
            gsel[g] = gg
        else:
            gg = gamma
            cc = _energy_fit_gamma(tr, gg)
        for p in te:
            pr = _energy_pred_gamma(p, cc, gg)
            e = (pr - p["e_step"]) / p["e_step"] * 100.0
            lomo.append(e)
            pairs.append({"model": p["model"], "phase": p["phase"], "policy": p["policy"],
                          "batch": p["batch"], "S": p["S"], "measured_j": p["e_step"],
                          "pred_j": pr, "err_pct": e})
            worst.append({"abs": abs(e), "signed": e, "model": p["model"],
                          "phase": p["phase"], "policy": p["policy"],
                          "batch": p["batch"], "S": p["S"],
                          "clock_mean_mhz": p.get("clk_mean"), "theta": _theta(p)})
    out["lomo"] = _err_summary(lomo)
    out["lomo_worst"] = sorted(worst, key=lambda w: -w["abs"])[:5]
    out["lomo_pairs"] = pairs
    if gamma_fit:
        out["gamma_by_fold"] = gsel
        out["gamma_median"] = _median(list(gsel.values())) if gsel else None
    loro, loro_by, gsel_l = [], {}, {}
    for g in regimes:
        tr = [p for p in pts if _regime_group(p) != g]
        te = [p for p in pts if _regime_group(p) == g]
        if len(tr) < 4 or not te:
            continue
        if gamma_fit:
            best = None
            for gg in GAMMA_GRID:
                cc = _energy_fit_gamma(tr, gg)
                sse = sum(((_energy_pred_gamma(p, cc, gg) - p["e_step"]) / p["e_step"]) ** 2
                          for p in tr)
                if best is None or sse < best[0]:
                    best = (sse, gg, cc)
            _, gg, cc = best
            gsel_l[g] = gg
        else:
            gg = gamma
            cc = _energy_fit_gamma(tr, gg)
        e = [(_energy_pred_gamma(p, cc, gg) - p["e_step"]) / p["e_step"] * 100.0
             for p in te]
        loro.extend(e)
        loro_by[g] = {"n": len(e), "median_abs_pct": _median([abs(x) for x in e]),
                      "max_abs_pct": _maxabs(e), "gamma": gg}
    if gamma_fit:
        out["gamma_by_regime_fold"] = gsel_l
    out["loro"] = _err_summary(loro)
    out["loro_by_regime"] = loro_by
    return out


def _tcomp_eval(pts: list[dict], b_fast: float, mode: str) -> dict:
    """T_comp = max(2N n_tok/(A theta^alpha), bytes/(psi B_fast theta^beta)).
    mode: 'base' (alpha=0, beta=0), 'alpha1', 'beta1', 'alpha_fit'."""
    models = sorted(set(_model_group(p) for p in pts))
    regimes = sorted(set(_regime_group(p) for p in pts))

    def fit(tr):
        a = {}
        for dt in ("fp16", "fp32"):
            sel = [p for p in tr if p["dtype"] == dt and p.get("t_comp")]
            if not sel:
                continue
            alpha = 1.0 if mode == "alpha1" else 0.0
            if mode == "alpha_fit":
                best = None
                for al in ALPHA_GRID:
                    fl = np.array([2.0 * p["N_dec"] * p["n_tok"] for p in sel])
                    th = np.array([_theta(p) ** al for p in sel])
                    rate = fl / np.array([p["t_comp"] for p in sel])
                    A = float(np.sum(th * rate) / np.sum(th * th))
                    sse = float(np.sum(((fl / (A * th) - np.array([p["t_comp"] for p in sel]))
                                        / np.array([p["t_comp"] for p in sel])) ** 2))
                    if best is None or sse < best[0]:
                        best = (sse, al, A)
                a[dt] = (best[1], best[2])
            elif alpha == 1.0:
                fl = np.array([2.0 * p["N_dec"] * p["n_tok"] for p in sel])
                th = np.array([_theta(p) for p in sel])
                rate = fl / np.array([p["t_comp"] for p in sel])
                a[dt] = (1.0, float(np.sum(th * rate) / np.sum(th * th)))
            else:
                fl = sum(2.0 * p["N_dec"] * p["n_tok"] for p in sel)
                tt = sum(p["t_comp"] for p in sel)
                a[dt] = (0.0, fl / tt)
        dec = [p for p in tr if p["phase"] == "decode" and p.get("t_comp")]
        beta = 1.0 if mode == "beta1" else 0.0
        if beta == 1.0:
            psi = sum(p["bytes_comp"] / _theta(p) for p in dec) / (
                b_fast * sum(p["t_comp"] for p in dec)) if dec else None
        else:
            psi = sum(p["bytes_comp"] for p in dec) / (
                b_fast * sum(p["t_comp"] for p in dec)) if dec else None
        return a, psi

    def pred(p, a, psi):
        if p["dtype"] not in a:
            return None
        alpha, A = a[p["dtype"]]
        ta = p["flops"] / (A * (_theta(p) ** alpha))
        beta = 1.0 if mode == "beta1" else 0.0
        ts = p["bytes_comp"] / (psi * b_fast * (_theta(p) ** beta)) if psi else None
        cands = [x for x in (ta, ts) if x is not None]
        return max(cands)

    a_all, psi_all = fit(pts)
    ins = [((pred(p, a_all, psi_all) - p["t_comp"]) / p["t_comp"] * 100.0)
           for p in pts if p.get("t_comp") and pred(p, a_all, psi_all) is not None]
    lomo, loro = [], []
    for g in models:
        tr = [p for p in pts if _model_group(p) != g]
        te = [p for p in pts if _model_group(p) == g and p.get("t_comp")]
        a, psi = fit(tr)
        for p in te:
            pr = pred(p, a, psi)
            if pr is not None:
                lomo.append((pr - p["t_comp"]) / p["t_comp"] * 100.0)
    for g in regimes:
        tr = [p for p in pts if _regime_group(p) != g]
        te = [p for p in pts if _regime_group(p) == g and p.get("t_comp")]
        a, psi = fit(tr)
        for p in te:
            pr = pred(p, a, psi)
            if pr is not None:
                loro.append((pr - p["t_comp"]) / p["t_comp"] * 100.0)
    return {"mode": mode,
            "alpha": {k: v[0] for k, v in a_all.items()},
            "A_flops": {k: v[1] for k, v in a_all.items()},
            "psi": psi_all,
            "insample": _err_summary(ins),
            "lomo": _err_summary(lomo),
            "loro": _err_summary(loro)}


def analyze_clock(points: list[dict], consts: dict) -> dict:
    """Round-7 W1: the clock-aware energy law on the committed Round-4--6
    operating-point table (same 90 points as the Round-6 Z1 law)."""
    b_fast = consts["b_fast_bytes_s"]
    epts = [p for p in points if p.get("e_step") and p.get("p_idle_w")]
    out: dict = {"f_ref_mhz": F_REF_CLOCK_MHZ}

    # ---- clock-state description (in-window series vs post-window snapshot) ----
    clk = [p.get("clk_mean") for p in epts if p.get("clk_mean")]
    snap = [p.get("clock") for p in epts if p.get("clock")]
    thetas = [_theta(p) for p in epts]
    temp = [p.get("temp_mean") for p in epts if p.get("temp_mean") is not None]
    pwr = [p.get("pwr_mean") for p in epts if p.get("pwr_mean") is not None]
    thr = [p.get("throttle_frac") for p in epts if p.get("throttle_frac") is not None]
    out["clock_state"] = {
        "n_points": len(epts),
        "window_clock_min_mhz": min(clk) if clk else None,
        "window_clock_median_mhz": _median(clk),
        "window_clock_max_mhz": max(clk) if clk else None,
        "snapshot_clock_min_mhz": min(snap) if snap else None,
        "snapshot_clock_max_mhz": max(snap) if snap else None,
        "theta_min": min(thetas) if thetas else None,
        "theta_max": max(thetas) if thetas else None,
        "spearman_snapshot_vs_window_mean": _spearman(
            [p.get("clock") for p in epts], [p.get("clk_mean") for p in epts]),
        "temp_mean_min_c": min(temp) if temp else None,
        "temp_mean_max_c": max(temp) if temp else None,
        "power_mean_min_w": min(pwr) if pwr else None,
        "power_mean_max_w": max(pwr) if pwr else None,
        "throttle_frac_mean": (statistics.mean(thr) if thr else None),
        "spearman_theta_vs_throttle_frac": _spearman(
            [_theta(p) for p in epts], [p.get("throttle_frac") for p in epts]),
    }

    # ---- W1 energy: Round-6 (gamma=0), clock-aware gamma=2, gamma fitted ----
    out["energy_r6"] = _energy_metrics(epts, 0.0)
    out["energy_clock_g2"] = _energy_metrics(epts, CLOCK_GAMMA_FIXED)
    out["energy_clock_gfit"] = _energy_metrics(epts, 0.0, gamma_fit=True)
    out["gamma_sensitivity"] = {
        f"{g:.1f}": {"lomo": _energy_metrics(epts, g)["lomo"],
                     "loro": _energy_metrics(epts, g)["loro"]}
        for g in GAMMA_GRID
    }

    # ---- W1 throughput: is the sustained throughput clock-scaled? ----
    out["tcomp"] = {m: _tcomp_eval([p for p in points if p.get("t_comp")],
                                   b_fast, m) for m in ("base", "alpha1", "beta1", "alpha_fit")}

    # ---- temperature and measured-power checks ----
    coef6 = _energy_fit_gamma(epts, 0.0)
    coefc = _energy_fit_gamma(epts, CLOCK_GAMMA_FIXED)
    res6 = [(_energy_pred_gamma(p, coef6, 0.0) - p["e_step"]) / p["e_step"] * 100.0
            for p in epts]
    resc = [(_energy_pred_gamma(p, coefc, CLOCK_GAMMA_FIXED) - p["e_step"]) / p["e_step"] * 100.0
            for p in epts]
    out["temperature"] = {
        "spearman_resid_r6_vs_temp": _spearman(
            [(p.get("temp_mean") if p.get("temp_mean") is not None else 0.0) for p in epts], res6),
        "spearman_resid_clock_vs_temp": _spearman(
            [(p.get("temp_mean") if p.get("temp_mean") is not None else 0.0) for p in epts], resc),
    }
    pd_pred, pd_meas, p_rel = [], [], []
    for p in epts:
        if p.get("pwr_mean") is None:
            continue
        e_dyn_meas = (p["pwr_mean"] - p["p_idle_w"]) * p["t_step"]
        e_dyn_pred = (_energy_pred_gamma(p, coefc, CLOCK_GAMMA_FIXED)
                      - p["p_idle_w"] * p["t_step"])
        if e_dyn_meas > 0:
            pd_pred.append(e_dyn_pred)
            pd_meas.append(e_dyn_meas)
            p_rel.append((e_dyn_pred - e_dyn_meas) / e_dyn_meas * 100.0)
    out["power_check"] = {
        "n": len(p_rel),
        "dyn_med_abs_pct": _median([abs(x) for x in p_rel]) if p_rel else None,
        "dyn_p90_abs_pct": _p90abs(p_rel) if p_rel else None,
        "dyn_max_abs_pct": _maxabs(p_rel) if p_rel else None,
        "pearson_pred_vs_meas": (float(np.corrcoef(pd_pred, pd_meas)[0, 1])
                                 if len(pd_pred) > 2 else None),
    }
    # window-series use counts (how many points carry each series)
    out["series_coverage"] = {
        "clk_mean": sum(1 for p in epts if p.get("clk_mean") is not None),
        "temp_mean": sum(1 for p in epts if p.get("temp_mean") is not None),
        "pwr_mean": sum(1 for p in epts if p.get("pwr_mean") is not None),
        "throttle_frac": sum(1 for p in epts if p.get("throttle_frac") is not None),
    }
    return out


# ---------------------------------------------------------------------------
# Round-7 W2: batched KV-cache decode boundary grid (OPT-1.3B fp16, one T4)
# ---------------------------------------------------------------------------
def analyze_z2b(recs: list[dict], info: dict) -> dict:
    rows = [r for r in recs if r.get("experiment") == "kv_batch_decode"]
    zinfo = info.get("z2b", {}) or {}
    w_bytes = rows[0].get("weight_bytes") if rows else None
    out: dict = {"kv_bytes_per_token": zinfo.get("kv_bytes_per_token"),
                 "transition_tokens": zinfo.get("weight_to_kv_transition_tokens"),
                 "weight_bytes": w_bytes, "rows": [], "points": zinfo.get("points", []),
                 "grid": zinfo.get("grid"), "checks": {}}
    by = {}
    for (B, S, pol), rs in _group(rows, ("batch", "prompt_len", "policy")).items():
        st = {
            "batch": B, "prompt_len": S, "policy": pol, "n": len(rs),
            "decode_steps": rs[0].get("decode_steps"),
            "kv_bytes_per_step": rs[0].get("kv_bytes_per_step"),
            "kv_over_weight": ((rs[0].get("kv_bytes_per_step") or 0) / w_bytes) if w_bytes else None,
            "t_step_ms": _stats([(r.get("t_step_s") or 0.0) * 1e3 for r in rs]),
            "t_comp_ms": _stats([(r.get("t_comp_iso_s") or 0.0) * 1e3 for r in rs]),
            "t_transfer_ms": _stats([(r.get("t_transfer_iso_s") or 0.0) * 1e3 for r in rs
                                     if r.get("t_transfer_iso_s") is not None]),
            "r_b": _stats([r.get("r_b") for r in rs if r.get("r_b") is not None]),
            "energy_per_step_j": _stats([r.get("energy_per_step_j") for r in rs]),
            "energy_per_token_j": _stats([r.get("energy_per_token_j") for r in rs]),
            "achieved_gbs": _stats([(r.get("achieved_bytes_per_s") or 0.0) / 1e9 for r in rs]),
            "logit_valid_frac": sum(1 for r in rs if r.get("logit_valid")) / len(rs),
            "logit_max_abs_diff": max((r.get("logit_max_abs_diff") or 0.0) for r in rs),
            "restore_check_max_abs_diff": max(
                (r.get("restore_check_max_abs_diff") or 0.0) for r in rs),
            "clock_mean_mhz": _mean(_stats([r.get("sm_clock_mhz") for r in rs])),
            "window_mean_clock_mhz": _clock_mean(rs),
            "window_power_w": _pwr_mean(rs),
        }
        out["rows"].append(st)
        by[(B, S, pol)] = st
    out["rows"].sort(key=lambda r: (r["prompt_len"], r["batch"], r["policy"]))
    ok_pts = [p for p in out["points"] if p.get("ok")]
    fail_pts = [p for p in out["points"] if not p.get("ok")]
    max_ok = max((p["batch"] * p["seq_len"] for p in ok_pts), default=None)
    min_fail = min((p["batch"] * p["seq_len"] for p in fail_pts), default=None)
    rb_vals = [v for st in out["rows"] for v in (
        [st["r_b"]["mean"]] if isinstance(st["r_b"], dict) and st["r_b"].get("mean") is not None
        else [])]
    out["checks"] = {
        "n_points_attempted": len(out["points"]),
        "n_points_ok": len(ok_pts),
        "n_points_failed": len(fail_pts),
        "max_feasible_tokens": max_ok,
        "min_oom_tokens": min_fail,
        "max_feasible_BS": ", ".join(f"{p['batch']}x{p['seq_len']}" for p in ok_pts
                                     if p["batch"] * p["seq_len"] == max_ok),
        "failed_BS": ", ".join(f"{p['batch']}x{p['seq_len']}" for p in fail_pts),
        "failed_errors": [p.get("error", "")[:200] for p in fail_pts],
        "rb_max": max(rb_vals) if rb_vals else None,
        "rb_reached_one": bool(rb_vals and max(rb_vals) >= 1.0),
        "logit_valid_frac_min": min((st["logit_valid_frac"] for st in out["rows"]), default=None),
        "logit_max_abs_diff_max": max((st["logit_max_abs_diff"] for st in out["rows"]), default=None),
        "restore_check_max": max((st["restore_check_max_abs_diff"] for st in out["rows"]), default=None),
        "kv_over_weight_max": max((st["kv_over_weight"] for st in out["rows"]
                                   if st["kv_over_weight"] is not None), default=None),
        "chunked_prefill_check": zinfo.get("chunked_prefill_check"),
        "chunked_prefill_max_abs_diff": (zinfo.get("chunked_prefill_check") or {}).get(
            "max_abs_logit_diff"),
        "chunked_prefill_check_ok": (zinfo.get("chunked_prefill_check") or {}).get("ok"),
    }
    return out


# ---------------------------------------------------------------------------
# Round-7 W3: third model family, out-of-sample test of the design law
# ---------------------------------------------------------------------------
def analyze_z3d(recs: list[dict], info: dict, points: list[dict], consts: dict) -> dict:
    """Round-7 W3: third model family with the complete six-point layout
    (SmolLM2-1.7B) plus the larger resident anchor (Mistral-7B-v0.3, whose
    host-pinned offload could not be allocated on the 14.56 GiB board); the
    out-of-sample test fits the law on the OPT and Qwen2.5 points only."""
    z = analyze_scale_rows(recs, info, "z3d")
    z3d_info = info.get("z3d", {}) or {}
    out = dict(z)
    out["model_info"] = {tag: {k: mi.get(k) for k in
                               ("loaded", "model_id", "n_params", "n_layers", "hidden_size",
                                "n_heads", "n_kv_heads", "head_dim", "placement", "error",
                                "revision_sha", "load_errors", "single_board_load_errors",
                                "offload_error")}
                         for tag, mi in z3d_info.items()}
    zrows = [r for r in z["rows"] if r["tag"] in set(z3d_info.keys())]
    out["rows"] = zrows
    tag_model: dict = {}
    tag_counts: dict = {}
    for r in zrows:
        tag_model.setdefault(r["tag"], r["model_id"])
        tag_counts[r["tag"]] = tag_counts.get(r["tag"], 0) + 1
    tags = sorted(tag_counts)
    if not tags:
        out.update({"family": None, "primary_tag": None, "families": {},
                    "checks": {}, "out_of_sample": {}, "out_of_sample_by_tag": {}})
        return out
    primary_tag = max(tags, key=lambda k: tag_counts[k])
    out["primary_tag"] = primary_tag
    out["primary_family"] = _family_of(tag_model[primary_tag])
    out["family"] = out["primary_family"]

    fam_info: dict = {}
    for tag in tags:
        rws = [r for r in zrows if r["tag"] == tag]
        mi = out["model_info"].get(tag, {}) or {}
        mid = tag_model[tag]
        ch: dict = {"family": _family_of(mid), "model_id": mid,
                    "conditions": [f"{r['phase']}:{r['policy']}" for r in rws],
                    "logit_valid_frac_min": min(r["logit_valid_frac"] for r in rws),
                    "offload_error": mi.get("offload_error") or None,
                    "placement": mi.get("placement"),
                    "n_params": mi.get("n_params"), "n_layers": mi.get("n_layers")}
        pre = next((r for r in rws if r["phase"] == "prefill" and r["policy"] == "resident"), None)
        if pre:
            t = _mean(pre["t_comp_ms"]) / 1e3
            fl = 2.0 * (pre["decoder_bytes"] // 2) * 512
            tflops = fl / t / 1e12
            ch.update({"prefill_tflops": tflops,
                       "prefill_efficiency_kappa": tflops / (F_PEAK["fp16"] / 1e12),
                       "prefill_t_comp_ms": _mean(pre["t_comp_ms"]),
                       "prefill_t_step_ms": _mean(pre["t_step_ms"]),
                       "prefill_energy_j": _mean(pre["energy_per_step_j"]),
                       "prefill_j_per_token": _mean(pre["energy_per_token_j"]),
                       "prefill_proj_err_pct": (fl / F_PEAK["fp16"] - t) / t * 100.0})
        dec = next((r for r in rws if r["phase"] == "decode" and r["policy"] == "resident"), None)
        if dec:
            ch.update({"decode_t_step_ms": _mean(dec["t_step_ms"]),
                       "decode_t_comp_ms": _mean(dec["t_comp_ms"]),
                       "decode_energy_j": _mean(dec["energy_per_step_j"])})
        terr = {}
        for r in rws:
            if r["policy"] == "sync_pinned" and r["bytes_transferred"]:
                ttr_meas = _mean(r["t_transfer_ms"]) / 1e3
                ttr_pred = r["bytes_transferred"] / consts["b_slow_bytes_s"]
                terr[r["phase"]] = (ttr_pred - ttr_meas) / ttr_meas * 100.0 if ttr_meas else None
                ch.setdefault("t_transfer_pred_ms", {})[r["phase"]] = ttr_pred * 1e3
                ch.setdefault("t_transfer_meas_ms", {})[r["phase"]] = ttr_meas * 1e3
        if terr:
            ch["transfer_err_pct"] = terr
        for phase in ("prefill", "decode"):
            a = next((_mean(r["t_step_ms"]) for r in rws
                      if r["phase"] == phase and r["policy"] == "resident"), None)
            b = next((_mean(r["t_step_ms"]) for r in rws
                      if r["phase"] == phase and r["policy"] == "sync_pinned"), None)
            c = next((_mean(r["t_step_ms"]) for r in rws
                      if r["phase"] == phase and r["policy"] == "overlap_pinned"), None)
            if a and b:
                ch[f"residency_direction_{phase}"] = bool(b > a)
                ch[f"sync_over_resident_{phase}"] = b / a
            if a and c:
                ch[f"overlap_over_resident_{phase}"] = c / a
        if mi.get("n_kv_heads") and mi.get("head_dim") and mi.get("n_layers"):
            kv_tok = 2 * int(mi["n_layers"]) * int(mi["n_kv_heads"]) * int(mi["head_dim"]) * 2
            ch["kv_bytes_per_token"] = kv_tok
            ch["kv_heads"] = mi["n_kv_heads"]
            ch["n_heads"] = mi["n_heads"]
            ch["head_dim"] = mi["head_dim"]
            if pre:
                ch["transition_tokens"] = pre["decoder_bytes"] / kv_tok
                ch["kv_reduction_vs_opt"] = 196608.0 / kv_tok
                ch["decoder_bytes"] = pre["decoder_bytes"]
        fam_info[tag] = ch
    out["families"] = fam_info
    out["checks"] = fam_info[primary_tag]

    # ---- out-of-sample test: fit on OPT + Qwen2.5 points only, predict each
    # new family without refitting ----
    base = [p for p in points if p["family"] in ("OPT", "Qwen2.5") and p.get("t_comp")]
    b_fast = consts["b_fast_bytes_s"]
    oos_by: dict = {}
    for tag in tags:
        fam = _family_of(tag_model[tag])
        third = [p for p in points if p["family"] == fam and p.get("t_comp")]
        oos: dict = {"n_third": len(third), "family": fam, "tag": tag}
        if base and third:
            sel = [p for p in base if p["dtype"] == "fp16" and p.get("t_comp")]
            A16 = sum(2.0 * p["N_dec"] * p["n_tok"] for p in sel) / sum(p["t_comp"] for p in sel)
            dec = [p for p in base if p["phase"] == "decode" and p.get("t_comp")]
            psi = sum(p["bytes_comp"] for p in dec) / (b_fast * sum(p["t_comp"] for p in dec))
            train_e = [p for p in base if p.get("e_step") and p.get("p_idle_w")]
            c0 = _energy_fit_gamma(train_e, 0.0)
            c2 = _energy_fit_gamma(train_e, CLOCK_GAMMA_FIXED)
            tc_err, e_err_0, e_err_2, rb_err = [], [], [], []
            for p in third:
                tcp = max(p["flops"] / A16, p["bytes_comp"] / (psi * b_fast))
                tc_err.append((tcp - p["t_comp"]) / p["t_comp"] * 100.0)
                if p.get("e_step") and p.get("p_idle_w"):
                    e_err_0.append((_energy_pred_gamma(p, c0, 0.0) - p["e_step"]) / p["e_step"] * 100.0)
                    e_err_2.append((_energy_pred_gamma(p, c2, CLOCK_GAMMA_FIXED) - p["e_step"])
                                   / p["e_step"] * 100.0)
                if p.get("t_transfer") and p.get("t_comp") and p["D"] > 0 and p.get("r_b"):
                    rbp = tcp / (p["D"] / consts["b_slow_bytes_s"])
                    rb_err.append((rbp - p["r_b"]) / p["r_b"] * 100.0)
            oos.update({
                "A_fp16_oos_tflops": A16 / 1e12, "psi_oos": psi,
                "tcomp_err": _err_summary(tc_err),
                "energy_r6_err": _err_summary(e_err_0),
                "energy_clock_err": _err_summary(e_err_2),
                "rb_err": _err_summary(rb_err),
                "e_mem_pj_bit_r6": float(c0[2]) * 1e12 / 8.0,
                "e_mem_pj_bit_clock": float(c2[2]) * 1e12 / 8.0,
            })
        oos_by[tag] = oos
    out["out_of_sample_by_tag"] = oos_by
    out["out_of_sample"] = oos_by.get(primary_tag, {})
    return out



def analyze(r6_recs, r6_info, r5_recs, r5_info, r4_recs, r4_info, r4_summary,
            r5_summary, r2_summary, tiers, r7_recs=None, r7_info=None) -> dict:
    """r6_recs/r6_info: the corrected session (r6b_t4; prefixes auto-detected by
    the record key 'session').  The first Round-6 session (uncached decode path)
    is passed separately through ``r6_first_session`` below when available."""
    consts = measured_link_constants(r4_summary, r2_summary)
    idle_by_session = {}
    # measured per-session idle power
    r5_idle = r5_summary.get("idle", {}).get("checks", {}).get("p_idle_mean_w")
    idle_by_session[R5_SESSION] = r5_idle
    r4_idle = r4_summary.get("provenance", {}).get("idle_power_w_by_board")
    if r4_idle:
        idle_by_session[R4_SESSION] = statistics.mean([v for v in r4_idle.values() if v])
    # R6 idle from z3_idle records
    blocks = (r6_info.get("z3_idle") or {}).get("idle_blocks") or []
    if blocks:
        idle_by_session[R6_SESSION] = statistics.mean([b["power_mean_w"] for b in blocks if b.get("power_mean_w")])

    z2 = analyze_z2(r6_recs, r6_info)
    z3a = analyze_z3a(r6_recs, r6_info, consts)
    z3b = analyze_z3b(r6_recs, r6_info, r5_recs, r5_info)
    if r5_idle is not None:
        z3b["idle"]["r5_idle_w"] = r5_idle
        z3b["idle"]["r5_idle_source"] = "Round-5 summary p_idle_mean_w (post-settle idle blocks)"
    z3c = analyze_z3c(r6_recs, r6_info)
    if idle_by_session.get(R6_SESSION) is None and z3b["idle"].get("mean_w"):
        idle_by_session[R6_SESSION] = z3b["idle"]["mean_w"]
    # corrected evidence assembly (Round-6 audit: the first Round-6 session and
    # the Round-5/Round-4 decode blocks ran without a KV cache; their decode
    # records stay archived but are excluded here):
    z3c_recs = [r for r in r6_recs if r.get("experiment") in ("gap_decode", "batch_sweep", "kv_sweep")]
    r5_eff = [r for r in r5_recs if r.get("experiment") in ("scale_prefill", "gap_fp16_prefill")] + z3c_recs
    r4_eff = [r for r in r4_recs if r.get("experiment") != "large_decode"]
    r6_eff = r6_recs
    points = build_points(r4_eff, r5_eff, r6_eff, r5_info, r6_info, r4_info, idle_by_session)
    law = analyze_law(points, consts)
    cross_r6 = analyze_crossover_r6(z3b["idle"], r4_recs, r4_info)
    cross_r5 = r5_summary.get("crossover", {})
    boundary_r6 = boundary_rows(r4_summary, r2_summary, r5_summary, None, tiers)

    # ---- Round 7: clock-aware law on the same 90 points; then the extended
    # point table (third family + KV boundary points) ----
    clock_r6 = analyze_clock(points, consts)
    r7_block = None
    points_all = points
    if r7_recs is not None:
        r7_info = r7_info or {}
        idle_r7 = [e["power_mean_w"] for e in (r7_info.get("idle_baseline") or [])
                   if e.get("where") == "before" and e.get("power_mean_w") is not None]
        if idle_r7:
            idle_by_session[R7_SESSION] = statistics.mean(idle_r7)
        points_all = build_points(r4_eff, r5_eff, r6_eff, r5_info, r6_info, r4_info,
                                  idle_by_session, r7_recs=r7_recs)
        z2b = analyze_z2b(r7_recs, r7_info)
        z3d = analyze_z3d(r7_recs, r7_info, points_all, consts)
        r7_block = {
            "provenance": {
                "source": "code/results/gpu_energy_r7/records_r7_z2b.jsonl + records_r7_z3d.jsonl",
                "session": r7_info.get("session"),
                "started_utc": r7_info.get("started_utc"),
                "finished_utc": r7_info.get("finished_utc"),
                "script_sha256": r7_info.get("script_sha256"),
                "script_sha256_by_session": r7_info.get("script_sha256_by_session"),
                "protocol": r7_info.get("protocol"),
                "device": r7_info.get("device_name"),
                "driver": r7_info.get("nvml_driver_version"),
                "gpu_count": r7_info.get("gpu_count"),
                "power_limit_w": r7_info.get("power_limit_w"),
                "n_records": r7_info.get("n_records"),
                "records_by_experiment": r7_info.get("records_by_experiment"),
                "kernels": r7_info.get("kernels"),
                "idle_w": idle_by_session.get(R7_SESSION),
                "idle_source": "idle_baseline 'before' blocks (3 s, both boards, kernel start, both kernels)",
            },
            "z5_clock": clock_r6,
            "z5_clock_ext": analyze_clock(points_all, consts),
            "z1_ext": analyze_law(points_all, consts),
            "n_points_law_ext": len(points_all),
            "n_points_r7": len(points_all) - len(points),
            "z2b": z2b,
            "z3d": z3d,
        }

    # measured streaming energy summary from the committed R2/R3 summaries (gross pJ/bit)
    summary = {
        "provenance": {
            "source": "code/results/gpu_energy_r6/records_r6b_t4.jsonl (corrected cache path); records_r6_t4.jsonl archived (uncached decode path)",
            "session": r6_info.get("session"),
            "started_utc": r6_info.get("started_utc"),
            "finished_utc": r6_info.get("finished_utc"),
            "script_sha256": r6_info.get("script_sha256"),
            "protocol": r6_info.get("protocol"),
            "device": r6_info.get("device_name"),
            "driver": r6_info.get("nvml_driver_version"),
            "gpu_count": r6_info.get("gpu_count"),
            "power_limit_w": r6_info.get("power_limit_w"),
            "n_records": r6_info.get("n_records"),
            "records_by_experiment": r6_info.get("records_by_experiment"),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "constants": consts,
        "idle_by_session_w": idle_by_session,
        "z1": law,
        "z2": z2,
        "z3a": z3a,
        "z3b": z3b,
        "z3c": z3c,
        "excluded_uncached_decode": {
            "rule": "decode steps recorded without an effective KV cache (transformers 5.20.2 accepts and ignores cache=; past_key_values is the argument). Decode records of the first Round-6 session, Round-5 decode blocks and Round-4 large_decode are archived and excluded from the design-law evidence; their prefill records are unaffected.",
            "r4_large_decode_records": len([r for r in r4_recs if r.get("experiment") == "large_decode"]),
            "r5_decode_records": len([r for r in r5_recs if r.get("experiment") in ("scale_decode", "gap_decode", "kv_sweep")]),
        },
        "crossover_r6": cross_r6,
        "crossover_r5": {"checks": cross_r5.get("checks")},
        "boundary_r6": boundary_r6,
        "n_points_law": len(points),
        "clock_r6": clock_r6,
    }
    if r7_block is not None:
        summary["r7"] = r7_block
    return summary, points, points_all


# ---------------------------------------------------------------------------
# Round-7 output writers: macros, SI tables, clock-aware figure
# ---------------------------------------------------------------------------
def _pct_val(v):
    return _fmt(v, 1)


def latex_macros_r7(summary: dict) -> str:
    r7 = summary.get("r7") or {}
    clk = r7.get("z5_clock") or summary.get("clock_r6") or {}
    cs = clk.get("clock_state") or {}
    e6 = clk.get("energy_r6") or {}
    ec = clk.get("energy_clock_g2") or {}
    eg = clk.get("energy_clock_gfit") or {}
    tc = clk.get("tcomp") or {}
    lines = ["% Auto-generated by code/experiments/analyze_gpu_energy_r7.py",
             "% Round-7 measured results (do not edit by hand)."]

    def M(name, val):
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    # ---- W1 clock state ----
    M("GpuRSevenClkWindowMin", _fmt(cs.get("window_clock_min_mhz"), 0))
    M("GpuRSevenClkWindowMed", _fmt(cs.get("window_clock_median_mhz"), 0))
    M("GpuRSevenClkWindowMax", _fmt(cs.get("window_clock_max_mhz"), 0))
    M("GpuRSevenClkSnapMin", _fmt(cs.get("snapshot_clock_min_mhz"), 0))
    M("GpuRSevenClkSnapMax", _fmt(cs.get("snapshot_clock_max_mhz"), 0))
    M("GpuRSevenThetaMin", _fmt(cs.get("theta_min"), 2))
    M("GpuRSevenThetaMax", _fmt(cs.get("theta_max"), 2))
    M("GpuRSevenSnapRho", _fmt_signed(cs.get("spearman_snapshot_vs_window_mean"), 2))
    M("GpuRSevenThrottleFrac", _fmt(cs.get("throttle_frac_mean"), 2))
    M("GpuRSevenThrottleRho", _fmt_signed(cs.get("spearman_theta_vs_throttle_frac"), 2))
    M("GpuRSevenTempMin", _fmt(cs.get("temp_mean_min_c"), 0))
    M("GpuRSevenTempMax", _fmt(cs.get("temp_mean_max_c"), 0))
    M("GpuRSevenPwrMin", _fmt(cs.get("power_mean_min_w"), 1))
    M("GpuRSevenPwrMax", _fmt(cs.get("power_mean_max_w"), 1))
    M("GpuRSevenClockN", cs.get("n_points", "--"))
    # ---- W1 energy: R6 reference and clock-aware ----
    M("GpuRSevenRSixEnLomoMed", _fmt_val(e6, "lomo", "median_abs_pct"))
    M("GpuRSevenRSixEnLomoPnin", _fmt_val(e6, "lomo", "p90_abs_pct"))
    M("GpuRSevenRSixEnLomoMax", _fmt_val(e6, "lomo", "max_abs_pct"))
    M("GpuRSevenRSixEnLoroMed", _fmt_val(e6, "loro", "median_abs_pct"))
    M("GpuRSevenRSixEnLoroPnin", _fmt_val(e6, "loro", "p90_abs_pct"))
    M("GpuRSevenRSixEnLoroMax", _fmt_val(e6, "loro", "max_abs_pct"))
    M("GpuRSevenRSixEMem", _fmt(((e6.get("coef") or {}).get("e_mem_ref_pj_per_bit")), 1))
    M("GpuRSevenClkEnLomoMed", _fmt_val(ec, "lomo", "median_abs_pct"))
    M("GpuRSevenClkEnLomoPnin", _fmt_val(ec, "lomo", "p90_abs_pct"))
    M("GpuRSevenClkEnLomoMax", _fmt_val(ec, "lomo", "max_abs_pct"))
    M("GpuRSevenClkEnLoroMed", _fmt_val(ec, "loro", "median_abs_pct"))
    M("GpuRSevenClkEnLoroPnin", _fmt_val(ec, "loro", "p90_abs_pct"))
    M("GpuRSevenClkEnLoroMax", _fmt_val(ec, "loro", "max_abs_pct"))
    M("GpuRSevenClkEnInMed", _fmt_val(ec, "insample", "median_abs_pct"))
    M("GpuRSevenClkEnInPnin", _fmt_val(ec, "insample", "p90_abs_pct"))
    M("GpuRSevenClkEnInMax", _fmt_val(ec, "insample", "max_abs_pct"))
    M("GpuRSevenClkEMemRef", _fmt(((ec.get("coef") or {}).get("e_mem_ref_pj_per_bit")), 1))
    M("GpuRSevenClkEFlopSixteen", _fmt(((ec.get("coef") or {}).get("e_flop_fp16_pj")), 2))
    M("GpuRSevenClkEFlopThreeTwo", _fmt(((ec.get("coef") or {}).get("e_flop_fp32_pj")), 1))
    M("GpuRSevenGFitEnLomoMed", _fmt_val(eg, "lomo", "median_abs_pct"))
    M("GpuRSevenGFitEnLomoPnin", _fmt_val(eg, "lomo", "p90_abs_pct"))
    M("GpuRSevenGFitEnLomoMax", _fmt_val(eg, "lomo", "max_abs_pct"))
    M("GpuRSevenGFitEnLoroMed", _fmt_val(eg, "loro", "median_abs_pct"))
    M("GpuRSevenGFitEnLoroPnin", _fmt_val(eg, "loro", "p90_abs_pct"))
    M("GpuRSevenGFitEnLoroMax", _fmt_val(eg, "loro", "max_abs_pct"))
    M("GpuRSevenGFitMedian", _fmt(eg.get("gamma_median"), 1))
    gf = eg.get("gamma_by_fold") or {}
    M("GpuRSevenGFitFolds", ", ".join(f"{k.split('/')[-1]}:{v:g}" for k, v in sorted(gf.items())) or "--")
    gsens = clk.get("gamma_sensitivity") or {}
    _w = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five"}
    for g in GAMMA_GRID:
        key = "".join(_w[ch] if ch.isdigit() else "P" for ch in f"{g:.1f}")
        gs = gsens.get(f"{g:.1f}") or {}
        M(f"GpuRSevenSensG{key}LomoPnin", _fmt_val(gs, "lomo", "p90_abs_pct"))
        M(f"GpuRSevenSensG{key}LomoMax", _fmt_val(gs, "lomo", "max_abs_pct"))
    # ---- W1 throughput tests ----
    for mode, tag in (("base", "Base"), ("alpha1", "AlphaOne"), ("beta1", "BetaOne"), ("alpha_fit", "AlphaFit")):
        t = tc.get(mode) or {}
        M(f"GpuRSevenTcomp{tag}LomoMed", _fmt_val(t, "lomo", "median_abs_pct"))
        M(f"GpuRSevenTcomp{tag}LomoPnin", _fmt_val(t, "lomo", "p90_abs_pct"))
        M(f"GpuRSevenTcomp{tag}LomoMax", _fmt_val(t, "lomo", "max_abs_pct"))
        M(f"GpuRSevenTcomp{tag}LoroMed", _fmt_val(t, "loro", "median_abs_pct"))
        M(f"GpuRSevenTcomp{tag}LoroMax", _fmt_val(t, "loro", "max_abs_pct"))
    taf = tc.get("alpha_fit") or {}
    M("GpuRSevenAlphaFitSixteen", _fmt((taf.get("alpha") or {}).get("fp16"), 1))
    M("GpuRSevenAlphaFitThreeTwo", _fmt((taf.get("alpha") or {}).get("fp32"), 1))
    M("GpuRSevenTcompBaseAFpSixteen", _fmt(((tc.get("base") or {}).get("A_flops") or {}).get("fp16", 0) / 1e12, 1))
    M("GpuRSevenTcompBaseAFpThreeTwo", _fmt(((tc.get("base") or {}).get("A_flops") or {}).get("fp32", 0) / 1e12, 1))
    # ---- temperature / power checks ----
    M("GpuRSevenTempRhoRSix", _fmt_signed(((clk.get("temperature") or {}).get("spearman_resid_r6_vs_temp")), 2))
    M("GpuRSevenTempRhoClk", _fmt_signed(((clk.get("temperature") or {}).get("spearman_resid_clock_vs_temp")), 2))
    pc = clk.get("power_check") or {}
    M("GpuRSevenPwrErrMed", _fmt(pc.get("dyn_med_abs_pct"), 1))
    M("GpuRSevenPwrErrPnin", _fmt(pc.get("dyn_p90_abs_pct"), 1))
    M("GpuRSevenPwrErrMax", _fmt(pc.get("dyn_max_abs_pct"), 1))
    M("GpuRSevenPwrCorr", _fmt(pc.get("pearson_pred_vs_meas"), 3))
    # ---- W2 boundary grid ----
    z2b = r7.get("z2b") or {}
    bc = z2b.get("checks") or {}
    M("GpuRSevenBMaxTokens", f"{int(bc['max_feasible_tokens']):,}".replace(",", "{,}") if bc.get("max_feasible_tokens") else "--")
    M("GpuRSevenBMaxBS", bc.get("max_feasible_BS", "--"))
    M("GpuRSevenBMinoomTokens", f"{int(bc['min_oom_tokens']):,}".replace(",", "{,}") if bc.get("min_oom_tokens") else "--")
    M("GpuRSevenBMinoomBS", bc.get("failed_BS", "--"))
    M("GpuRSevenBRbMax", _fmt(bc.get("rb_max"), 2))
    M("GpuRSevenBRbReached", "yes" if bc.get("rb_reached_one") else "no")
    M("GpuRSevenBLogitPct", _fmt((bc.get("logit_valid_frac_min") or 0) * 100, 0))
    M("GpuRSevenBRestoreMax", _fmt(bc.get("restore_check_max"), 5))
    M("GpuRSevenBKvOverWeightMax", _fmt(bc.get("kv_over_weight_max"), 2))
    M("GpuRSevenBNok", bc.get("n_points_ok", "--"))
    _okpts = [q for q in (z2b.get("points") or []) if q.get("ok")]
    _pk = max((q.get("peak_allocated_bytes_prefill") or 0) for q in _okpts) if _okpts else 0
    M("GpuRSevenBPeakGB", _fmt(_pk / 1e9 if _pk else None, 2))
    _syncrows = [r for r in (z2b.get("rows") or []) if r.get("policy") == "sync_pinned"
                 and isinstance(r.get("r_b"), dict) and r["r_b"].get("mean") is not None]
    _best = max(_syncrows, key=lambda r: r["r_b"]["mean"]) if _syncrows else None
    M("GpuRSevenBTcompMs", _fmt(_best and _mean(_best.get("t_comp_ms")), 1))
    M("GpuRSevenBTxferMs", _fmt(_best and _mean(_best.get("t_transfer_ms")), 1))
    _resrows = [r for r in (z2b.get("rows") or []) if r.get("policy") == "resident"]
    _etok = None
    if _resrows:
        _r0 = max(_resrows, key=lambda r: (r.get("batch", 0) * r.get("prompt_len", 0)))
        _etok = _mean(_r0.get("energy_per_token_j"))
    M("GpuRSevenBEtokRes", _fmt(_etok, 2))
    _cd = bc.get("chunked_prefill_max_abs_diff")
    if _cd is None:
        M("GpuRSevenChunkDiff", "--")
    elif _cd == 0:
        M("GpuRSevenChunkDiff", "0")
    else:
        _m, _e = f"{_cd:.1e}".split("e")
        M("GpuRSevenChunkDiff", f"{_m}\\times10^{{{int(_e)}}}")
    M("GpuRSevenBNfail", bc.get("n_points_failed", "--"))
    # ---- W3 third family (primary: complete six-point layout) ----
    z3d = r7.get("z3d") or {}
    f3 = z3d.get("checks") or {}
    _ptag = z3d.get("primary_tag")
    mi3 = (z3d.get("model_info") or {}).get(_ptag, {}) or {}
    M("GpuRSevenFamilyName", str(mi3.get("model_id") or "--").split("/")[-1])
    M("GpuRSevenFamilyParamsB", _fmt((mi3.get("n_params") or 0) / 1e9, 2))
    M("GpuRSevenFamilyLayers", mi3.get("n_layers") or "--")
    M("GpuRSevenFamilyHeads", mi3.get("n_heads") or "--")
    M("GpuRSevenFamilyKvHeads", mi3.get("n_kv_heads") or "--")
    M("GpuRSevenFamilyHeadDim", mi3.get("head_dim") or "--")
    M("GpuRSevenFamilyPlacement", str(mi3.get("placement") or "--").replace("_", "\\_"))
    M("GpuRSevenFamilyTflops", _fmt(f3.get("prefill_tflops"), 1))
    M("GpuRSevenFamilyKappa", _fmt(f3.get("prefill_efficiency_kappa"), 3))
    M("GpuRSevenFamilyPrefillMs", _fmt(f3.get("prefill_t_comp_ms"), 1))
    M("GpuRSevenFamilyKvTokenB", f3.get("kv_bytes_per_token") or "--")
    M("GpuRSevenFamilyKvRatio", _fmt(f3.get("kv_reduction_vs_opt"), 1))
    M("GpuRSevenFamilyTransitionTokens", f"{int(round(f3['transition_tokens'])):,}".replace(",", "{,}") if f3.get("transition_tokens") else "--")
    ttr3 = f3.get("transfer_err_pct") or {}
    M("GpuRSevenFamilyTransferErrPre", _fmt_signed(ttr3.get("prefill"), 1))
    M("GpuRSevenFamilyTransferErrDec", _fmt_signed(ttr3.get("decode"), 1))
    M("GpuRSevenFamilySyncOverResPre", _fmt(f3.get("sync_over_resident_prefill"), 2))
    M("GpuRSevenFamilySyncOverResDec", _fmt(f3.get("sync_over_resident_decode"), 2))
    M("GpuRSevenFamilyLogitPct", _fmt((f3.get("logit_valid_frac_min") or 0) * 100, 0))
    oos = z3d.get("out_of_sample") or {}
    M("GpuRSevenOosAFpSixteen", _fmt(oos.get("A_fp16_oos_tflops"), 1))
    M("GpuRSevenOosTcompMed", _fmt_val(oos.get("tcomp_err"), None, "median_abs_pct"))
    M("GpuRSevenOosTcompMax", _fmt_val(oos.get("tcomp_err"), None, "max_abs_pct"))
    M("GpuRSevenOosEnSixMed", _fmt_val(oos.get("energy_r6_err"), None, "median_abs_pct"))
    M("GpuRSevenOosEnSixMax", _fmt_val(oos.get("energy_r6_err"), None, "max_abs_pct"))
    M("GpuRSevenOosEnClkMed", _fmt_val(oos.get("energy_clock_err"), None, "median_abs_pct"))
    M("GpuRSevenOosEnClkMax", _fmt_val(oos.get("energy_clock_err"), None, "max_abs_pct"))
    M("GpuRSevenOosRbMax", _fmt_val(oos.get("rb_err"), None, "max_abs_pct"))
    M("GpuRSevenOosN", oos.get("n_third", "--"))
    # ---- W3 larger resident anchor (Mistral-7B-v0.3; host-pinned offload OOM) ----
    _mfams = z3d.get("families") or {}
    _mtag = next((k for k, v in _mfams.items() if v.get("family") == "Mistral"), None)
    mf = _mfams.get(_mtag) or {}
    mmi = (z3d.get("model_info") or {}).get(_mtag, {}) or {}
    moos = (z3d.get("out_of_sample_by_tag") or {}).get(_mtag) or {}
    M("GpuRSevenMistralName", str(mmi.get("model_id") or "--").split("/")[-1])
    M("GpuRSevenMistralParamsB", _fmt((mmi.get("n_params") or 0) / 1e9, 2))
    M("GpuRSevenMistralLayers", mmi.get("n_layers") or "--")
    M("GpuRSevenMistralTflops", _fmt(mf.get("prefill_tflops"), 1))
    M("GpuRSevenMistralKappa", _fmt(mf.get("prefill_efficiency_kappa"), 3))
    M("GpuRSevenMistralPrefillMs", _fmt(mf.get("prefill_t_comp_ms"), 1))
    M("GpuRSevenMistralDecodeMs", _fmt(mf.get("decode_t_step_ms"), 1))
    M("GpuRSevenMistralDecodeJ", _fmt(mf.get("decode_energy_j"), 2))
    M("GpuRSevenMistralKvTokenB", mf.get("kv_bytes_per_token") or "--")
    M("GpuRSevenMistralKvRatio", _fmt(mf.get("kv_reduction_vs_opt"), 1))
    M("GpuRSevenMistralKvHeads", mf.get("kv_heads") or "--")
    M("GpuRSevenMistralHeads", mf.get("n_heads") or "--")
    M("GpuRSevenMistralHeadDim", mf.get("head_dim") or "--")
    M("GpuRSevenMistralTransitionTokens", f"{int(round(mf['transition_tokens'])):,}".replace(",", "{,}") if mf.get("transition_tokens") else "--")
    M("GpuRSevenMistralLogitPct", _fmt((mf.get("logit_valid_frac_min") or 0) * 100, 0))
    M("GpuRSevenMistralOosEnClkMed", _fmt_val(moos.get("energy_clock_err"), None, "median_abs_pct"))
    M("GpuRSevenMistralOosEnClkMax", _fmt_val(moos.get("energy_clock_err"), None, "max_abs_pct"))
    M("GpuRSevenMistralOosEnSixMax", _fmt_val(moos.get("energy_r6_err"), None, "max_abs_pct"))
    M("GpuRSevenMistralOosTcompMed", _fmt_val(moos.get("tcomp_err"), None, "median_abs_pct"))
    # ---- extended law (all points incl. R7) ----
    ext = r7.get("z1_ext") or {}
    M("GpuRSevenExtLawN", ((ext.get("energy_fit") or {}).get("n", "--")))
    M("GpuRSevenExtEnLomoMed", _fmt_val(ext, "energy_lomo", "median_abs_pct"))
    M("GpuRSevenExtEnLomoPnin", _fmt_val(ext, "energy_lomo", "p90_abs_pct"))
    M("GpuRSevenExtEnLomoMax", _fmt_val(ext, "energy_lomo", "max_abs_pct"))
    return "\n".join(lines) + "\n"


def _fmt_val(d: dict | None, sub: str | None, key: str):
    if not d:
        return "--"
    if sub:
        d = (d.get(sub) or {})
    return _fmt(d.get(key) if isinstance(d, dict) else None, 1)


def table_clock(summary: dict) -> str:
    r7 = summary.get("r7") or {}
    clk = r7.get("z5_clock") or summary.get("clock_r6") or {}
    lines = _header("tab:gpu_energy_r7_clock",
                    "lcccccc",
                    "\\textbf{Clock-aware dynamic-energy law (W1).} Dynamic energy per moved byte "
                    "scaled by $\\theta^{\\gamma}$ ($\\theta$: in-window mean SM clock over 1590~MHz). "
                    "Absolute relative error (\\%) over the same 90 measured operating points of Rounds~4--6: "
                    "in-sample, leave-one-model-out (LOMO) and leave-one-regime-out (LORO). "
                    "Constants refitted on each training fold only.",
                    size="\\scriptsize")
    lines += ["Model & $\\gamma$ & LOMO med & LOMO p90 & LOMO max & LORO med & LORO max \\\\", "\\midrule"]
    e6 = clk.get("energy_r6") or {}
    ec = clk.get("energy_clock_g2") or {}
    eg = clk.get("energy_clock_gfit") or {}
    for name, d, gam in (("Round-6 (med " + _fmt((e6.get("insample") or {}).get("median_abs_pct"), 1) + ")", e6, "0"),
                         ("Clock, $\\gamma=2$", ec, "2"),
                         ("Clock, $\\gamma$ fitted", eg, _fmt(eg.get("gamma_median"), 1))):
        ins = d.get("insample") or {}; lo = d.get("lomo") or {}; lr = d.get("loro") or {}
        lines.append(f"{name} & {gam} & "
                     f"{_fmt(lo.get('median_abs_pct'), 1)} & {_fmt(lo.get('p90_abs_pct'), 1)} & {_fmt(lo.get('max_abs_pct'), 1)} & "
                     f"{_fmt(lr.get('median_abs_pct'), 1)} & {_fmt(lr.get('max_abs_pct'), 1)} \\\\")
    lines.append("\\midrule")
    c6 = e6.get("coef") or {}; cc = ec.get("coef") or {}
    lines.append(f"\\multicolumn{{7}}{{p{{0.97\\linewidth}}}}{{Fitted: Round-6 $e_{{\\mathrm{{mem}}}}$={_fmt(c6.get('e_mem_ref_pj_per_bit'), 1)}~pJ/bit; clock-aware $e_{{\\mathrm{{mem}}}}(\\theta=1)$={_fmt(cc.get('e_mem_ref_pj_per_bit'), 1)}~pJ/bit; "
                 f"$e_{{\\mathrm{{flop}}}}$ fp16 {_fmt(c6.get('e_flop_fp16_pj'), 2)} vs {_fmt(cc.get('e_flop_fp16_pj'), 2)}~pJ, fp32 {_fmt(c6.get('e_flop_fp32_pj'), 1)} vs {_fmt(cc.get('e_flop_fp32_pj'), 1)}~pJ.}} \\\\")
    lines.append("\\midrule")
    tc = clk.get("tcomp") or {}
    lines.append("\\multicolumn{7}{p{0.97\\linewidth}}{\\textbf{Clock scaling of throughput (W1-H1):} clock exponent $\\alpha$ on the arithmetic term and $\\beta$ on the stream term.} \\\\")
    for mode, label in (("base", "Round-6 ($\\alpha=\\beta=0$)"),
                        ("alpha1", "arithmetic ($\\alpha=1$)"),
                        ("beta1", "stream ($\\beta=1$)"),
                        ("alpha_fit", "$\\alpha$ fitted")):
        t = tc.get(mode) or {}
        lines.append(f"{label} & -- & {_fmt_val(t, 'lomo', 'median_abs_pct')} & {_fmt_val(t, 'lomo', 'p90_abs_pct')} & {_fmt_val(t, 'lomo', 'max_abs_pct')} & {_fmt_val(t, 'loro', 'median_abs_pct')} & {_fmt_val(t, 'loro', 'max_abs_pct')} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def table_boundary_r7(summary: dict) -> str:
    r7 = summary.get("r7") or {}
    z2b = r7.get("z2b") or {}
    bc = z2b.get("checks") or {}
    lines = _header("tab:gpu_energy_r7_boundary",
                    "lccccccccc",
                    "\\textbf{Reachable batched KV-cache boundary on one 16~GB T4 (W2).} "
                    "OPT-1.3B fp16, corrected cached-decode path; candidates above the Round-6 maximum $B\\cdot S=16{,}384$. "
                    "Top: every attempted point with its outcome (CUDA OOM recorded verbatim). "
                    "Bottom: measured resident and synchronous ($f=0.5$) step time, compute time $T_{\\mathrm{comp}}$, isolated transfer $T_{\\mathrm{transfer}}$, overlap ratio $R_B$, KV-to-weight byte ratio, achieved bytes/s and logit check. "
                    "The measured overlap boundary $R_B=1$ is reached inside the board: " + ("yes" if bc.get("rb_reached_one") else "no") + ".")
    lines += ["$B$ & $S$ & $B\\cdot S$ & outcome & peak alloc. (GB) & window & \\\\", "\\midrule"]
    for p in z2b.get("points", []):
        ok = p.get("ok")
        pk = p.get("peak_allocated_bytes_prefill")
        outcome = "ok" if ok else ("CUDA OOM" if "OutOfMemory" in (p.get("error") or "") else "failed")
        lines.append(f"{p.get('batch')} & {p.get('seq_len')} & {p.get('batch', 0) * p.get('seq_len', 0)} & {outcome} & "
                     f"{_fmt(pk / 1e9 if pk else None, 2)} & {p.get('window_mode') or '--'} & \\\\")
    lines.append("\\midrule")
    lines += ["$B$ & $S$ & policy & $t_{\\mathrm{step}}$ (ms) & $T_{\\mathrm{comp}}$ (ms) & $T_{\\mathrm{transfer}}$ (ms) & $R_B$ & KV/W & GB/s & logit \\\\", "\\midrule"]
    for r in z2b.get("rows", []):
        ttr = _mean(r.get("t_transfer_ms"))
        _pol = r['policy'].replace('_', '\\_')
        lines.append(f"{r['batch']} & {r['prompt_len']} & {_pol} & "
                     f"{_fmt(_mean(r.get('t_step_ms')), 1)} & {_fmt(_mean(r.get('t_comp_ms')), 1)} & "
                     f"{_fmt(ttr, 1)} & {_fmt(_mean(r.get('r_b')), 2)} & {_fmt(r.get('kv_over_weight'), 2)} & "
                     f"{_fmt(_mean(r.get('achieved_gbs')), 1)} & {'yes' if r.get('logit_valid_frac') == 1.0 else _fmt(r.get('logit_valid_frac'), 2)} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def table_family3(summary: dict) -> str:
    r7 = summary.get("r7") or {}
    z3d = r7.get("z3d") or {}
    f3 = z3d.get("checks") or {}
    oos = z3d.get("out_of_sample") or {}
    ptag = z3d.get("primary_tag")
    mi = (z3d.get("model_info") or {}).get(ptag, {}) or {}
    nm = str(mi.get("model_id") or "--").split("/")[-1]
    _nm_esc = nm.replace('_', '\\_')
    lines = _header("tab:gpu_energy_r7_family",
                    "lccccccc",
                    "\\textbf{Third model family, out-of-sample test of the design law (W3).} "
                    f"{_nm_esc} fp16 ({_fmt((mi.get('n_params') or 0) / 1e9, 2)}~B parameters, "
                    f"{mi.get('n_layers', '--')} layers, {mi.get('n_kv_heads', '--')} KV heads of {mi.get('head_dim', '--')}). "
                    "Top: measured operating points (mean over windows). Definition constants are fitted on the "
                    "OPT and Qwen2.5 points only (not refitted on this family). Bottom: out-of-sample absolute "
                    "relative errors (\\%); $E_{R6}$ uses $\\gamma=0$, $E_{\\mathrm{clk}}$ uses $\\gamma=2$.",
                    size="\\scriptsize")
    lines += ["phase & policy & $t_{\\mathrm{step}}$ (ms) & $T_{\\mathrm{comp}}$ (ms) & $T_{\\mathrm{transfer}}$ (ms) & $E_{\\mathrm{step}}$ (J) & $R_B$ & logit \\\\", "\\midrule"]
    for r in z3d.get("rows", []):
        if r.get("tag") != ptag:
            continue
        _pol = r['policy'].replace('_', '\\_')
        lines.append(f"{r['phase']} & {_pol} & {_fmt(_mean(r.get('t_step_ms')), 1)} & "
                     f"{_fmt(_mean(r.get('t_comp_ms')), 1)} & {_fmt(_mean(r.get('t_transfer_ms')), 1)} & "
                     f"{_fmt(_mean(r.get('energy_per_step_j')), 2)} & {_fmt(_mean(r.get('r_b')), 2)} & "
                     f"{'yes' if r.get('logit_valid_frac') == 1.0 else _fmt(r.get('logit_valid_frac'), 2)} \\\\")
    lines.append("\\midrule")
    tt = int(round(f3["transition_tokens"])) if f3.get("transition_tokens") else None
    tt_s = f"{tt:,}".replace(",", "{,}") if tt else "--"
    kvrel = f3.get("kv_reduction_vs_opt")
    kvrel_s = ("same as OPT-1.3B" if kvrel is not None and abs(kvrel - 1.0) < 0.05
               else f"{_fmt(kvrel, 1)}$\\times$ smaller than OPT")
    lines.append(f"\\multicolumn{{8}}{{p{{0.97\\linewidth}}}}{{Full precision: {_fmt(f3.get('prefill_tflops'), 1)}~TFLOPS ($\\kappa={_fmt(f3.get('prefill_efficiency_kappa'), 3)}$); "
                 f"KV cache {f3.get('kv_bytes_per_token', '--')}~B/token ({kvrel_s}); "
                 f"$(B\\cdot S)^*={tt_s}$ tokens; transfer prediction error {_fmt_signed((f3.get('transfer_err_pct') or {}).get('prefill'), 1)}\\% (prefill) / {_fmt_signed((f3.get('transfer_err_pct') or {}).get('decode'), 1)}\\% (decode).}} \\\\")
    te = oos.get("tcomp_err") or {}; e0 = oos.get("energy_r6_err") or {}; e2 = oos.get("energy_clock_err") or {}; rb = oos.get("rb_err") or {}
    lines.append(f"\\multicolumn{{8}}{{p{{0.97\\linewidth}}}}{{Out-of-sample absolute errors (\\%): "
                 f"$T_{{\\mathrm{{comp}}}}$ med {_fmt(te.get('median_abs_pct'), 1)} / max {_fmt(te.get('max_abs_pct'), 1)}; "
                 f"$E_{{R6}}$ med {_fmt(e0.get('median_abs_pct'), 1)} / max {_fmt(e0.get('max_abs_pct'), 1)}; "
                 f"$E_{{\\mathrm{{clk}}}}$ med {_fmt(e2.get('median_abs_pct'), 1)} / max {_fmt(e2.get('max_abs_pct'), 1)}; "
                 f"$R_B$ max {_fmt(rb.get('max_abs_pct'), 1)}.}} \\\\")
    _mfams = z3d.get("families") or {}
    for _tag, _mf in _mfams.items():
        if _tag == ptag:
            continue
        _mmi = (z3d.get("model_info") or {}).get(_tag, {}) or {}
        _mo = (z3d.get("out_of_sample_by_tag") or {}).get(_tag) or {}
        _mtt = f"{int(round(_mf['transition_tokens'])):,}".replace(",", "{,}") if _mf.get("transition_tokens") else "--"
        _mnm = str(_mmi.get("model_id", "--")).split("/")[-1].replace("_", "\\_")
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{p{{0.97\\linewidth}}}}{{Second new family, resident anchor only: {_mnm} fp16 "
                     f"({_fmt((_mmi.get('n_params') or 0) / 1e9, 2)}~B, {_mmi.get('n_layers', '--')} layers, {_mf.get('kv_heads', '--')} KV heads of {_mf.get('head_dim', '--')}; the host-pinned offload could not be allocated on the 14.56~GiB board, CUDA OOM recorded). "
                     f"Resident prefill {_fmt(_mf.get('prefill_t_comp_ms'), 1)}~ms at {_fmt(_mf.get('prefill_tflops'), 1)}~TFLOPS ($\\kappa={_fmt(_mf.get('prefill_efficiency_kappa'), 3)}$), resident decode {_fmt(_mf.get('decode_t_step_ms'), 1)}~ms ({_fmt(_mf.get('decode_energy_j'), 2)}~J per token).}} \\\\")
        lines.append(f"\\multicolumn{{8}}{{p{{0.97\\linewidth}}}}{{KV {_mf.get('kv_bytes_per_token', '--')}~B/token ({_fmt(_mf.get('kv_reduction_vs_opt'), 1)}$\\times$ smaller than OPT), $(B\\cdot S)^*={_mtt}$ tokens; "
                     f"out of sample: $T_{{\\mathrm{{comp}}}}$ med {_fmt_val(_mo.get('tcomp_err'), None, 'median_abs_pct')}\\%, $E_{{\\mathrm{{clk}}}}$ med {_fmt_val(_mo.get('energy_clock_err'), None, 'median_abs_pct')}\\% (max {_fmt_val(_mo.get('energy_clock_err'), None, 'max_abs_pct')}\\%) against $E_{{R6}}$ max {_fmt_val(_mo.get('energy_r6_err'), None, 'max_abs_pct')}\\%; logits exact.}} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


def make_clock_figure(summary: dict, path: Path) -> None:
    """Two-panel figure: (a) LOMO energy error curves, Round-6 vs clock-aware;
    (b) dynamic energy per bit against the in-window SM clock fraction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r7 = summary.get("r7") or {}
    clk = r7.get("z5_clock") or summary.get("clock_r6") or {}
    e6 = clk.get("energy_r6") or {}
    ec = clk.get("energy_clock_g2") or {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)
    ax = axes[0]
    for d, label, color in ((e6, "Round-6 law ($\\gamma=0$)", "#7f7f7f"),
                            (ec, "clock-aware ($\\gamma=2$)", "#1f77b4")):
        pairs = d.get("lomo_pairs") or []
        errs = sorted(abs(p["err_pct"]) for p in pairs)
        if errs:
            x = [(i + 1) / len(errs) * 100.0 for i in range(len(errs))]
            ax.plot(x, errs, color=color, lw=1.4,
                    label=f"{label}: med {_median(errs):.1f}%, p90 {_p90abs(errs):.1f}%, max {max(errs):.1f}%")
    ax.axhline(30.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("percentile of points (%)", fontsize=7)
    ax.set_ylabel("LOMO relative energy error (%)", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(1, 300)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.2, frameon=False, loc="upper left")
    ax.set_title("a  clock-aware dynamic energy law (LOMO)", fontsize=7.5, loc="left")

    ax = axes[1]
    xs, ys, cols = [], [], []
    coef = (ec.get("coef") or {})
    for p in (summary.get("_points_for_fig") or []):
        pass
    # scatter measured dynamic energy per byte against theta using the
    # committed point properties stored in the clock block
    pts = summary.get("_clock_points") or []
    for q in pts:
        xs.append(q["theta"]); ys.append(q["dyn_pj_per_bit"])
        cols.append(q.get("pwr_mean") or 0.0)
    if xs:
        sc = ax.scatter(xs, ys, c=cols, cmap="viridis", s=14, edgecolors="none")
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label("window-mean board power (W)", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        em = (ec.get("coef") or {}).get("e_mem_ref_pj_per_bit")
        fl = (ec.get("coef") or {}).get("e_flop_fp16_pj")
        if em:
            th = np.linspace(min(xs), max(xs), 50)
            ax.plot(th, em * th ** 2, color="#d62728", lw=1.1,
                    label=f"$e_{{\\mathrm{{mem}}}}\\theta^2$ ({em:.0f} pJ/bit at $\\theta=1$)")
            ax.legend(fontsize=5.4, frameon=False, loc="upper left")
    ax.set_xlabel("in-window SM clock fraction $\\theta=\\mathrm{clk}/1590$ MHz", fontsize=7)
    ax.set_ylabel("measured dynamic energy per byte (pJ/bit)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title("b  energy per byte follows $\\theta^2$", fontsize=7.5, loc="left")

    fig.tight_layout(pad=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def load_r7_inputs(r7_dir: Path):
    """Load the two Round-7 sessions (r7_z2b boundary grid, r7_z3d third family).

    Failed attempts (run_info_*_attempt*.json, zero records) are archived but
    are not analysis input.  Returns (records, merged_info) or (None, None)."""
    r7_recs, r7_info = None, None
    rec_files = sorted(r7_dir.glob("records_r7_*.jsonl"))
    info_files = [q for q in sorted(r7_dir.glob("run_info_r7_*.json"))
                  if "attempt" not in q.name]
    if rec_files and info_files:
        r7_recs = []
        for q in rec_files:
            r7_recs.extend(load_jsonl(q))
        per = {}
        for q in info_files:
            i = json.loads(q.read_text(encoding="utf-8"))
            for key in ("z2b", "z3d"):
                if key in i:
                    per[key] = i
        if per:
            base = per.get("z2b") or next(iter(per.values()))
            counts: dict = {}
            for i in per.values():
                for k, v in (i.get("records_by_experiment") or {}).items():
                    counts[k] = counts.get(k, 0) + v
            merged = {
                "session": "+".join(i.get("session", "") for i in per.values()),
                "started_utc": min(i["started_utc"] for i in per.values()),
                "finished_utc": max(i["finished_utc"] for i in per.values()),
                "script_sha256": base.get("script_sha256"),
                "script_sha256_by_session": {i.get("session"): i.get("script_sha256")
                                             for i in per.values()},
                "protocol": base.get("protocol"),
                "device_name": base.get("device_name"),
                "nvml_driver_version": base.get("nvml_driver_version"),
                "gpu_count": base.get("gpu_count"),
                "power_limit_w": base.get("power_limit_w"),
                "n_records": sum(i.get("n_records", 0) for i in per.values()),
                "records_by_experiment": counts,
                "idle_baseline": [e for i in per.values()
                                  for e in (i.get("idle_baseline") or [])],
                "kernels": {k: {"session": i.get("session"),
                                "started_utc": i.get("started_utc"),
                                "finished_utc": i.get("finished_utc"),
                                "n_records": i.get("n_records"),
                                "records_by_experiment": i.get("records_by_experiment"),
                                "script_sha256": i.get("script_sha256")}
                            for k, i in per.items()},
            }
            for key in ("z2b", "z3d"):
                if key in per:
                    merged[key] = per[key][key]
            r7_info = merged
    return r7_recs, r7_info


def main_r7() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6-dir", type=Path, default=R6_RESULTS)
    ap.add_argument("--r7-dir", type=Path, default=R7_RESULTS)
    ap.add_argument("--summary", type=Path, default=R7_RESULTS / "summary.json")
    ap.add_argument("--tex", type=Path, default=DEFAULT_R7_SMOKE)
    ap.add_argument("--clock-table", type=Path, default=DEFAULT_R7_CLOCK_TABLE)
    ap.add_argument("--boundary-table", type=Path, default=DEFAULT_R7_BOUNDARY_TABLE)
    ap.add_argument("--family-table", type=Path, default=DEFAULT_R7_FAMILY_TABLE)
    ap.add_argument("--figure", type=Path, default=DEFAULT_CLOCK_FIG)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    r6b_path = args.r6_dir / "records_r6b_t4.jsonl"
    r6b_info_path = args.r6_dir / "run_info_r6b_t4.json"
    if r6b_path.exists() and r6b_info_path.exists():
        r6_recs = load_jsonl(r6b_path)
        r6_info = json.loads(r6b_info_path.read_text(encoding="utf-8"))
    else:
        r6_recs = load_jsonl(args.r6_dir / "records_r6_t4.jsonl")
        r6_info = json.loads((args.r6_dir / "run_info_r6_t4.json").read_text(encoding="utf-8"))
    r5_recs = load_jsonl(R5_RESULTS / "records_r5_t4.jsonl")
    r5_info = json.loads((R5_RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    r4_recs = load_jsonl(R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r5_summary = json.loads((R5_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads(R2_SUMMARY.read_text(encoding="utf-8"))
    tiers = json.loads(TIERS.read_text(encoding="utf-8")) if TIERS.exists() else {}

    r7_recs, r7_info = load_r7_inputs(args.r7_dir)

    summary, points, points_all = analyze(r6_recs, r6_info, r5_recs, r5_info, r4_recs, r4_info,
                                          r4_summary, r5_summary, r2_summary, tiers,
                                          r7_recs=r7_recs, r7_info=r7_info)
    # scatter data for the clock figure (measured dynamic energy per byte vs theta)
    cp = []
    for p in points:
        if p.get("e_step") and p.get("p_idle_w") and p.get("clk_mean") and p.get("bytes_moved"):
            dyn = p["e_step"] - p["p_idle_w"] * p["t_step"]
            cp.append({"theta": p["clk_mean"] / F_REF_CLOCK_MHZ,
                       "dyn_pj_per_bit": dyn / (p["bytes_moved"] * 8.0) * 1e12,
                       "pwr_mean": p.get("pwr_mean")})
    summary["_clock_points"] = cp
    r7 = summary.get("r7") or {}
    if r7 and not args.no_figure:
        make_clock_figure(summary, args.figure)
    summary.pop("_clock_points", None)
    summary.setdefault("provenance", {})["round7_analysis"] = {
        "protocol": "paper/submission/gpu_energy_r7_protocol.md",
        "clock_points": len(cp),
        "has_r7_records": bool(r7_recs),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    args.tex.write_text(latex_macros_r7(summary), encoding="utf-8")
    args.clock_table.write_text(table_clock(summary), encoding="utf-8")
    if r7:
        args.boundary_table.write_text(table_boundary_r7(summary), encoding="utf-8")
        args.family_table.write_text(table_family3(summary), encoding="utf-8")
    print("wrote", args.summary)
    print("wrote", args.tex)
    return 0



def main() -> int:
    return main_r7()


def _main_r6_legacy() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6-dir", type=Path, default=R6_RESULTS)
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    ap.add_argument("--law-table", type=Path, default=DEFAULT_LAW_TABLE)
    ap.add_argument("--boundary-table", type=Path, default=DEFAULT_BOUNDARY_TABLE)
    ap.add_argument("--kv-table", type=Path, default=DEFAULT_KV_TABLE)
    ap.add_argument("--family-table", type=Path, default=DEFAULT_FAMILY_TABLE)
    ap.add_argument("--repeat-table", type=Path, default=DEFAULT_REPEAT_TABLE)
    ap.add_argument("--figure", type=Path, default=DEFAULT_FIG)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    r6b_path = args.r6_dir / "records_r6b_t4.jsonl"
    r6b_info_path = args.r6_dir / "run_info_r6b_t4.json"
    if r6b_path.exists() and r6b_info_path.exists():
        r6_recs = load_jsonl(r6b_path)
        r6_info = json.loads(r6b_info_path.read_text(encoding="utf-8"))
    else:
        r6_recs = load_jsonl(args.r6_dir / "records_r6_t4.jsonl")
        r6_info = json.loads((args.r6_dir / "run_info_r6_t4.json").read_text(encoding="utf-8"))
    r5_recs = load_jsonl(R5_RESULTS / "records_r5_t4.jsonl")
    r5_info = json.loads((R5_RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    r4_recs = load_jsonl(R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r5_summary = json.loads((R5_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads(R2_SUMMARY.read_text(encoding="utf-8"))
    tiers = json.loads(TIERS.read_text(encoding="utf-8")) if TIERS.exists() else {}

    summary, points = analyze(r6_recs, r6_info, r5_recs, r5_info, r4_recs, r4_info,
                              r4_summary, r5_summary, r2_summary, tiers)
    first_path = args.r6_dir / "records_r6_t4.jsonl"
    first_info_path = args.r6_dir / "run_info_r6_t4.json"
    if first_path.exists() and first_info_path.exists() and r6_info.get("session") != "r6_t4":
        fi = json.loads(first_info_path.read_text(encoding="utf-8"))
        summary["provenance"]["first_uncached_session"] = {
            "session": fi.get("session"), "started_utc": fi.get("started_utc"),
            "finished_utc": fi.get("finished_utc"), "n_records": fi.get("n_records"),
            "records_by_experiment": fi.get("records_by_experiment"),
            "script_sha256": fi.get("script_sha256"),
            "decode_path": "uncached (cache kwarg ignored by transformers 5.20.2)",
        }
    (args.r6_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                              encoding="utf-8")
    args.tex.write_text(latex_macros(summary), encoding="utf-8")
    args.law_table.write_text(table_law(summary), encoding="utf-8")
    args.boundary_table.write_text(table_boundary_only(summary), encoding="utf-8")
    args.kv_table.write_text(table_kv_batch(summary), encoding="utf-8")
    args.family_table.write_text(table_family(summary), encoding="utf-8")
    args.repeat_table.write_text(table_repeat(summary), encoding="utf-8")
    if not args.no_figure:
        make_figure(summary, points, summary["constants"], args.figure)
    print("wrote", args.r6_dir / "summary.json")
    print("wrote", args.tex)
    return 0


def table_boundary_only(summary: dict) -> str:
    law = summary["z1"]
    lines = _header("tab:gpu_energy_r6_boundary",
                    "lllccccc",
                    "\\textbf{Offload boundary $f^*=T_{\\mathrm{comp}}B_{\\mathrm{slow}}/W_{\\mathrm{dec}}$ (Z1): predicted and measured side of $R_B=1$.} Each row groups the measured offloaded points of one checkpoint, precision and phase (Rounds~4--6) with the measured offloaded fraction $f=D/W_{\\mathrm{dec}}$. $f^*$ is computed per point from its measured isolated compute time, the measured pinned link bandwidth and the decoder weight bytes (median listed). Agreement: measured $R_B\\geq1$ iff $f\\leq f^*$.")
    lines += ["Checkpoint & dtype & phase & $n$ & $f$ tested & $f^*$ & measured $R_B$ range & agree \\\\", "\\midrule"]
    for r in law["offload_boundary"]["rows"]:
        fvals = ",".join(f"{v:.2f}" for v in sorted(set(r["f_values"])))
        lines.append(f"{r['model'].split('/')[-1]} & {r['dtype']} & {r['phase']} & {len(r['f_values'])} & {fvals} & "
                     f"{_fmt(r['f_star'], 2)} & {_fmt(r['rb_min'], 2)}--{_fmt(r['rb_max'], 2)} & "
                     f"{'yes' if r['all_agree'] else 'no'} \\\\")
    lines.append(f"\\midrule\n\\multicolumn{{8}}{{l}}{{All points: {law['offload_boundary']['agree']}/{law['offload_boundary']['n']} agree ({_fmt(law['offload_boundary']['agree_pct'],1)}\\%)}} \\\\")
    lines += _footer()
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
