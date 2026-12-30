#!/usr/bin/env python3
"""Diagnostic robustness of the two headline statistical claims, from committed records only.

This script measures nothing. It re-analyses committed JSON/JSONL records to
report how sensitive two summary statements of the manuscript are to the
finite sample of measured operating points:

1. Residency direction on the accelerator probes (Table 2): every
   capacity-limited point against the fully resident point. Exact two-sided
   and one-sided sign tests, the Clopper-Pearson 95% interval for the success
   proportion, leave-one-point-out and leave-one-device-out sensitivity.
2. Design-law error tails (Fig. 1 / Supplementary Table 23): per-point
   leave-one-model-out (LOMO) absolute energy error and R_B error over the 90
   and 59 measured operating points of sessions 4-6. The per-point errors are
   recomputed with the fitting functions of ``analyze_gpu_energy_r6`` and
   checked against the committed summary before any resampling. Percentile
   bootstrap 95% intervals (10,000 resamples of the fixed point set, seeded)
   quantify how much the median and P90 depend on which measured points are
   in the sample; they are NOT confidence intervals over a hardware
   population, and the point values remain the ones reported in the text.
   The worst points are decomposed into the idle term P_idle*T_step and the
   fitted dynamic term so that the tail is explained, not hidden.

Outputs:
    code/results/diagnostics/robustness_diagnostics.json
    paper/generated_robustness_diagnostics.tex         (LaTeX macros)
    paper/generated_robustness_diagnostics_table.tex   (Supplementary Table 31)

Usage:
    python code/experiments/robustness_diagnostics.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
EXPERIMENTS = Path(__file__).resolve().parent
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import analyze_gpu_energy_r6 as r6  # noqa: E402

ACCEL_FILES = (
    "accel_tesla-t4.json",
    "accel_a100.json",
    "accel_tpu-xla.json",
)
PROBE_DIR = CODE_ROOT / "results" / "colab_probe"
DEFAULT_JSON = CODE_ROOT / "results" / "diagnostics" / "robustness_diagnostics.json"
DEFAULT_TEX = REPO_ROOT / "paper" / "generated_robustness_diagnostics.tex"
DEFAULT_TABLE = REPO_ROOT / "paper" / "generated_robustness_diagnostics_table.tex"

SEED = 20261231
RESAMPLES = 10000
ALPHA = 0.05


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _pct(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}"


def _sci(x: float) -> str:
    """Format a small p value as LaTeX math source, e.g. 6.1\\times10^{-5}."""
    if x == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    mant = x / 10 ** exp
    if exp in (-1, 0, 1):
        return f"{x:.3g}"
    return f"{mant:.1f}\\times10^{{{exp}}}"


# ---------------------------------------------------------------------------
# 1. Residency direction: exact sign test and sensitivity
# ---------------------------------------------------------------------------

def clopper_pearson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Exact Clopper-Pearson interval for a binomial proportion."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def sign_test_from_points(devices: dict[str, list[dict]]) -> dict:
    """Exact sign test: capacity-limited point slower than the resident point."""
    per_device = {}
    total_k = total_n = 0
    points = []
    for device, pts in devices.items():
        resident = float(np.mean([p["t_total_s"] for p in pts if p["r_c"] >= 1.0]))
        cap = [p for p in pts if p["r_c"] < 0.5]
        ok = [bool(p["t_total_s"] > resident) for p in cap]
        k, n = sum(ok), len(ok)
        lo, hi = clopper_pearson(k, n)
        per_device[device] = {
            "n": n, "successes": k,
            "p_two_sided": float(stats.binomtest(k, n, 0.5).pvalue),
            "p_one_sided_greater": float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue),
            "ci95": [lo, hi],
            "ratios_over_resident": [float(p["t_total_s"] / resident) for p in cap],
        }
        total_k += k
        total_n += n
        points.extend({"device": device, "r_c": float(p["r_c"]),
                       "ratio": float(p["t_total_s"] / resident)} for p in cap)
    p_two = float(stats.binomtest(total_k, total_n, 0.5).pvalue)
    p_one = float(stats.binomtest(total_k, total_n, 0.5, alternative="greater").pvalue)
    lo, hi = clopper_pearson(total_k, total_n)
    # Leave-one-point-out: k-1 of n-1 when the dropped point is a success.
    loo = []
    for i, pt in enumerate(points):
        rest = points[:i] + points[i + 1:]
        k2 = sum(1 for q in rest if q["ratio"] > 1.0)
        loo.append(float(stats.binomtest(k2, len(rest), 0.5).pvalue))
    per_device_p = [d["p_two_sided"] for d in per_device.values()]
    return {
        "n": total_n, "successes": total_k,
        "p_two_sided": p_two, "p_one_sided_greater": p_one,
        "ci95": [lo, hi],
        "leave_one_point_out_p_min": min(loo),
        "leave_one_point_out_p_max": max(loo),
        "per_device": per_device,
        "leave_one_device_out_n": sorted({d["n"] for d in per_device.values()}),
        "leave_one_device_out_p": max(per_device_p),
        "min_ratio": min(p["ratio"] for p in points),
        "max_ratio": max(p["ratio"] for p in points),
    }


def load_accel_devices(probe_dir: Path = PROBE_DIR) -> dict[str, list[dict]]:
    devices = {}
    for name in ACCEL_FILES:
        data = json.loads((probe_dir / name).read_text(encoding="utf-8"))
        devices[data["device"]] = data["points"]
    return devices


# ---------------------------------------------------------------------------
# 2. Design-law error tails: per-point LOMO errors + bootstrap
# ---------------------------------------------------------------------------

def _build_points() -> tuple[dict, list[dict]]:
    r6_dir = r6.R6_RESULTS
    r6_recs = r6.load_jsonl(r6_dir / "records_r6b_t4.jsonl")
    r6_info = json.loads((r6_dir / "run_info_r6b_t4.json").read_text(encoding="utf-8"))
    r5_recs = r6.load_jsonl(r6.R5_RESULTS / "records_r5_t4.jsonl")
    r5_info = json.loads((r6.R5_RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    r4_recs = r6.load_jsonl(r6.R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((r6.R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((r6.R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r5_summary = json.loads((r6.R5_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads(r6.R2_SUMMARY.read_text(encoding="utf-8"))
    tiers = json.loads(r6.TIERS.read_text(encoding="utf-8")) if r6.TIERS.exists() else {}
    return r6.analyze(r6_recs, r6_info, r5_recs, r5_info, r4_recs, r4_info,
                      r4_summary, r5_summary, r2_summary, tiers)


def _bootstrap_stat_ci(values: np.ndarray, stat_fn, seed_rng) -> dict:
    draws = seed_rng.choice(values, size=(RESAMPLES, values.size), replace=True)
    stats_draw = stat_fn(draws, axis=1)
    lo, hi = np.quantile(stats_draw, [ALPHA / 2, 1 - ALPHA / 2])
    return {"lo": float(lo), "hi": float(hi)}


def law_error_tails(summary: dict, points: list[dict]) -> dict:
    consts = summary["constants"]
    b_fast = consts["b_fast_bytes_s"]
    b_slow = consts["b_slow_bytes_s"]
    models = sorted(set(r6._model_group(p) for p in points))
    epts = [p for p in points if p.get("e_step") and p.get("p_idle_w")]

    energy_rows = []
    for g in models:
        tr = [p for p in epts if r6._model_group(p) != g]
        te = [p for p in epts if r6._model_group(p) == g]
        if len(tr) < 4 or not te:
            continue
        coef = r6._fit_energy(tr)
        for p in te:
            pred = r6._predict_energy(p, coef)
            err = (pred - p["e_step"]) / p["e_step"] * 100.0
            idle = p["p_idle_w"] * p["t_step"]
            energy_rows.append({
                "model": p.get("model"), "dtype": p.get("dtype"),
                "phase": p["phase"], "policy": p["policy"],
                "batch": p["batch"], "S": p["S"], "regime": p["regime"],
                "e_step_j": p["e_step"], "e_pred_j": pred,
                "error_pct": err, "abs_error_pct": abs(err),
                "idle_term_j": idle, "idle_share_pct": idle / p["e_step"] * 100.0,
                "dyn_measured_j": p["e_step"] - idle,
                "dyn_predicted_j": pred - idle,
            })

    e_abs = np.array([r["abs_error_pct"] for r in energy_rows], dtype=float)
    committed_e = summary["z1"]["energy_lomo"]
    if (len(e_abs) != committed_e["n"]
            or abs(float(np.median(e_abs)) - committed_e["median_abs_pct"]) > 1e-6
            or abs(float(np.percentile(e_abs, 90)) - committed_e["p90_abs_pct"]) > 1e-6
            or abs(float(e_abs.max()) - committed_e["max_abs_pct"]) > 1e-6):
        raise SystemExit("recomputed LOMO energy errors disagree with the committed summary")

    rng = _rng()
    ci_med = _bootstrap_stat_ci(e_abs, np.median, rng)
    ci_p90 = _bootstrap_stat_ci(e_abs, lambda a, axis: np.percentile(a, 90, axis=axis), rng)
    within30 = e_abs <= 30.0
    above30 = [r for r in energy_rows if r["abs_error_pct"] > 30.0]
    above30_resident_decode = [r for r in above30
                               if r["phase"] == "decode" and r["policy"] == "resident"]
    # Bootstrap share within +/-30% (mean of the indicator).
    draws = _rng().choice(within30.astype(float), size=(RESAMPLES, within30.size), replace=True)
    share = draws.mean(axis=1)
    share_lo, share_hi = np.quantile(share, [ALPHA / 2, 1 - ALPHA / 2])

    worst = sorted(energy_rows, key=lambda r: r["abs_error_pct"], reverse=True)[:5]
    worst_out = []
    for w in worst:
        dyn_meas = w["dyn_measured_j"]
        worst_out.append({
            **{k: w[k] for k in ("model", "dtype", "phase", "policy", "batch", "S",
                                 "regime", "e_step_j", "e_pred_j", "error_pct",
                                 "idle_term_j", "idle_share_pct",
                                 "dyn_measured_j", "dyn_predicted_j")},
            "dyn_predicted_over_measured": (w["dyn_predicted_j"] / dyn_meas) if dyn_meas > 0 else None,
        })

    # R_B LOMO errors (59 offloaded points)
    rb_rows = []
    for g in models:
        tr = [p for p in points if r6._model_group(p) != g]
        te = [p for p in points if r6._model_group(p) == g and p["t_comp"] and p["D"] > 0]
        a = {k: v for k, v in r6._fit_arith(tr).items() if v}
        psi = r6._fit_stream(tr, b_fast)
        for p in te:
            if p["dtype"] not in a:
                continue
            tc = r6._predict_t_comp(p, a, psi, b_fast)
            if tc is None:
                continue
            ttr = p["D"] / b_slow if p["D"] > 0 else None
            if ttr and p.get("r_b"):
                rbp = tc / ttr
                rb_rows.append({"model": p.get("model"), "phase": p["phase"],
                                "policy": p["policy"], "batch": p["batch"], "S": p["S"],
                                "r_b_measured": p["r_b"], "r_b_predicted": rbp,
                                "error_pct": (rbp - p["r_b"]) / p["r_b"] * 100.0,
                                "abs_error_pct": abs((rbp - p["r_b"]) / p["r_b"] * 100.0)})
    rb_abs = np.array([r["abs_error_pct"] for r in rb_rows], dtype=float)
    committed_rb = summary["z1"]["rb_lomo"]
    if (len(rb_abs) != committed_rb["n"]
            or abs(float(np.median(rb_abs)) - committed_rb["median_abs_pct"]) > 1e-6
            or abs(float(np.percentile(rb_abs, 90)) - committed_rb["p90_abs_pct"]) > 1e-6
            or abs(float(rb_abs.max()) - committed_rb["max_abs_pct"]) > 1e-6):
        raise SystemExit("recomputed LOMO R_B errors disagree with the committed summary")

    rng_rb = _rng()
    ci_rb_med = _bootstrap_stat_ci(rb_abs, np.median, rng_rb)
    ci_rb_p90 = _bootstrap_stat_ci(rb_abs, lambda a, axis: np.percentile(a, 90, axis=axis), rng_rb)

    return {
        "energy": {
            "n": int(e_abs.size),
            "median_abs_pct": float(np.median(e_abs)),
            "p90_abs_pct": float(np.percentile(e_abs, 90)),
            "max_abs_pct": float(e_abs.max()),
            "median_ci95": [ci_med["lo"], ci_med["hi"]],
            "p90_ci95": [ci_p90["lo"], ci_p90["hi"]],
            "within_30pct_n": int(within30.sum()),
            "within_30pct_pct": float(within30.mean() * 100.0),
            "within_30pct_ci95": [float(share_lo * 100.0), float(share_hi * 100.0)],
            "above_30pct_n": len(above30),
            "above_30pct_resident_decode_n": len(above30_resident_decode),
            "above_30pct_regimes": sorted({r["regime"] for r in above30}),
            "worst5": worst_out,
        },
        "rb": {
            "n": int(rb_abs.size),
            "median_abs_pct": float(np.median(rb_abs)),
            "p90_abs_pct": float(np.percentile(rb_abs, 90)),
            "max_abs_pct": float(rb_abs.max()),
            "median_ci95": [ci_rb_med["lo"], ci_rb_med["hi"]],
            "p90_ci95": [ci_rb_p90["lo"], ci_rb_p90["hi"]],
            "max_point": max(rb_rows, key=lambda r: r["abs_error_pct"]),
        },
    }


def _clean(obj, nd: int = 6):
    """Convert numpy scalars to Python types and round floats so the committed
    JSON is bit-stable across numpy/BLAS builds (last-digit jitter is 1e-14)."""
    if isinstance(obj, dict):
        return {k: _clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, nd) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    return obj


def analyse(probe_dir: Path = PROBE_DIR) -> dict:
    sign = sign_test_from_points(load_accel_devices(probe_dir))
    summary, points = _build_points()
    tails = law_error_tails(summary, points)
    return _clean({
        "provenance": {
            "note": ("Diagnostic re-analysis of committed records only; no measurement "
                     "was performed and no new data were added."),
            "accelerator_probe": [f"code/results/colab_probe/{f}" for f in ACCEL_FILES],
            "design_law_records": [
                "code/results/gpu_energy_r4/records_r4_t4.jsonl",
                "code/results/gpu_energy_r5/records_r5_t4.jsonl",
                "code/results/gpu_energy_r6/records_r6b_t4.jsonl",
            ],
            "summary_cross_check": "code/results/gpu_energy_r6/summary.json (z1.energy_lomo, z1.rb_lomo)",
            "bootstrap_seed": SEED,
            "bootstrap_resamples": RESAMPLES,
            "bootstrap_alpha": ALPHA,
            "bootstrap_scope": ("percentile bootstrap resampling the fixed set of measured "
                                "operating points; not a population-level confidence interval"),
        },
        "residency_sign_test": sign,
        "law_error_tails": tails,
    })


def _fmt_sci_macro(x: float) -> str:
    return _sci(x)


def latex_macros(result: dict) -> str:
    sign = result["residency_sign_test"]
    e = result["law_error_tails"]["energy"]
    rb = result["law_error_tails"]["rb"]
    w = e["worst5"][0]
    macros = {
        "RdgSignN": str(sign["n"]),
        "RdgSignSuccess": str(sign["successes"]),
        "RdgSignPTwo": _fmt_sci_macro(sign["p_two_sided"]),
        "RdgSignPOne": _fmt_sci_macro(sign["p_one_sided_greater"]),
        "RdgSignCiLo": _pct(sign["ci95"][0] * 100.0, 1),
        "RdgSignCiHi": _pct(sign["ci95"][1] * 100.0, 1),
        "RdgSignLooP": _fmt_sci_macro(sign["leave_one_point_out_p_max"]),
        "RdgSignPerDeviceN": str(sign["leave_one_device_out_n"][0]),
        "RdgSignPerDeviceP": f"{sign['leave_one_device_out_p']:.4f}",
        "RdgSignRatioMin": f"{sign['min_ratio']:.2f}",
        "RdgSignRatioMax": f"{sign['max_ratio']:.2f}",
        "RdgEnergyN": str(e["n"]),
        "RdgEnergyMedPct": _pct(e["median_abs_pct"], 1),
        "RdgEnergyMedCiLo": _pct(e["median_ci95"][0], 1),
        "RdgEnergyMedCiHi": _pct(e["median_ci95"][1], 1),
        "RdgEnergyPninPct": _pct(e["p90_abs_pct"], 1),
        "RdgEnergyPninCiLo": _pct(e["p90_ci95"][0], 1),
        "RdgEnergyPninCiHi": _pct(e["p90_ci95"][1], 1),
        "RdgEnergyWithinThirtyN": str(e["within_30pct_n"]),
        "RdgEnergyWithinThirtyPct": _pct(e["within_30pct_pct"], 1),
        "RdgEnergyAboveThirtyN": str(e["above_30pct_n"]),
        "RdgEnergyAboveThirtyResDecN": str(e["above_30pct_resident_decode_n"]),
        "RdgWorstErrPct": _pct(abs(w["error_pct"]), 1),
        "RdgWorstMeasJ": f"{w['e_step_j']:.2f}",
        "RdgWorstPredJ": f"{w['e_pred_j']:.2f}",
        "RdgWorstIdleShare": _pct(w["idle_share_pct"], 0),
        "RdgWorstDynRatio": f"{w['dyn_predicted_over_measured']:.2f}",
        "RdgRbN": str(rb["n"]),
        "RdgRbMedPct": _pct(rb["median_abs_pct"], 1),
        "RdgRbMedCiLo": _pct(rb["median_ci95"][0], 1),
        "RdgRbMedCiHi": _pct(rb["median_ci95"][1], 1),
        "RdgRbPninPct": _pct(rb["p90_abs_pct"], 1),
        "RdgRbPninCiLo": _pct(rb["p90_ci95"][0], 1),
        "RdgRbPninCiHi": _pct(rb["p90_ci95"][1], 1),
    }
    lines = ["% Generated by code/experiments/robustness_diagnostics.py; do not edit.",
             "% Diagnostic re-analysis of committed records; no new measurements."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    return "\n".join(lines) + "\n"


def latex_table(result: dict) -> str:
    sign = result["residency_sign_test"]
    e = result["law_error_tails"]["energy"]
    rb = result["law_error_tails"]["rb"]
    w = e["worst5"][0]
    lines = [
        "% Generated by code/experiments/robustness_diagnostics.py; do not edit.",
        "% Diagnostic re-analysis of committed records; no new measurements.",
        "\\begin{table}[h]",
        "\\centering",
        ("\\caption{\\textbf{Diagnostic robustness of the sign test and the design-law "
         "error tail, recomputed from committed records.} Bootstrap intervals are "
         "percentile intervals from 10,000 resamples of the fixed set of measured "
         "operating points (seed 20261231): they show how much each summary depends on "
         "which measured points are sampled, not a hardware-population confidence "
         "interval, and no new measurement or operating point was added. Top: exact "
         "sign test of the residency direction on the accelerator probes (capacity-limited "
         "point slower than the fully resident point of the same device). Bottom: "
         "leave-one-model-out (LOMO) absolute errors of the energy law and of $R_B$ "
         "over the 90 and 59 measured operating points of Supplementary Table~23, and "
         "the decomposition of the worst energy point into the idle term "
         "$P_{\\mathrm{idle}}T_{\\mathrm{step}}$ and the fitted dynamic term.}"),
        "\\label{tab:robustness_diagnostics}",
        "\\setlength{\\tabcolsep}{2pt}",
        "\\footnotesize",
        "\\begin{tabularx}{\\linewidth}{>{\\raggedright\\arraybackslash}p{4.6cm}rr>{\\raggedright\\arraybackslash}X}",
        "\\toprule",
        "Diagnostic & $n$ & Value & Interval / sensitivity \\\\",
        "\\midrule",
        "\\multicolumn{4}{l}{\\emph{Residency direction (accelerator probes, measured points)}} \\\\",
        (f"Capacity-limited point slower than resident & {sign['n']} & "
         f"{sign['successes']}/{sign['n']} & "
         f"two-sided $P={_sci(sign['p_two_sided'])}$; one-sided "
         f"$P={_sci(sign['p_one_sided_greater'])}$; Clopper--Pearson 95\\% "
         f"{sign['ci95'][0]*100:.1f}--{sign['ci95'][1]*100:.1f}\\% \\\\"),
        ("Sensitivity of the sign test & -- & -- & "
         f"leave one point out: $P={_sci(sign['leave_one_point_out_p_max'])}$; "
         f"each device alone ({sign['leave_one_device_out_n'][0]}/{sign['leave_one_device_out_n'][0]}): "
         f"$P={sign['leave_one_device_out_p']:.4f}$; point ratios "
         f"{sign['min_ratio']:.2f}--{sign['max_ratio']:.2f}$\\times$ \\\\"),
        "\\midrule",
        "\\multicolumn{4}{l}{\\emph{Design-law LOMO absolute error (sessions 4--6)}} \\\\",
        (f"Energy law, median & {e['n']} & {e['median_abs_pct']:.1f}\\% & "
         f"bootstrap 95\\% interval {e['median_ci95'][0]:.1f}--{e['median_ci95'][1]:.1f}\\% \\\\"),
        (f"Energy law, 90th percentile & {e['n']} & {e['p90_abs_pct']:.1f}\\% & "
         f"bootstrap 95\\% interval {e['p90_ci95'][0]:.1f}--{e['p90_ci95'][1]:.1f}\\% \\\\"),
        (f"Energy within $\\pm30\\%$ & {e['n']} & {e['within_30pct_n']}/{e['n']} "
         f"({e['within_30pct_pct']:.1f}\\%) & "
         f"interval {e['within_30pct_ci95'][0]:.1f}--{e['within_30pct_ci95'][1]:.1f}\\%, "
         f"{e['above_30pct_n']} above 30\\% \\\\"),
        (f"Worst energy point (OPT-1.3B decode resident, $B{{=}}1$, $S{{=}}512$) & 1 & "
         f"{abs(w['error_pct']):.1f}\\% & measured {w['e_step_j']:.2f}~J, predicted "
         f"{w['e_pred_j']:.2f}~J; idle term {w['idle_share_pct']:.1f}\\% of measured; "
         f"predicted dynamic {w['dyn_predicted_over_measured']:.2f}$\\times$ measured dynamic \\\\"),
        (f"$R_B$ law, median & {rb['n']} & {rb['median_abs_pct']:.1f}\\% & "
         f"bootstrap 95\\% interval {rb['median_ci95'][0]:.1f}--{rb['median_ci95'][1]:.1f}\\% \\\\"),
        (f"$R_B$ law, 90th percentile & {rb['n']} & {rb['p90_abs_pct']:.1f}\\% & "
         f"bootstrap 95\\% interval {rb['p90_ci95'][0]:.1f}--{rb['p90_ci95'][1]:.1f}\\% \\\\"),
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    args = parser.parse_args()
    result = analyse()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.tex.write_text(latex_macros(result), encoding="utf-8")
    args.table.write_text(latex_table(result), encoding="utf-8")
    sign = result["residency_sign_test"]
    e = result["law_error_tails"]["energy"]
    rb = result["law_error_tails"]["rb"]
    print(f"residency sign test: {sign['successes']}/{sign['n']} "
          f"(two-sided P={sign['p_two_sided']:.3g}, one-sided P={sign['p_one_sided_greater']:.3g})")
    print(f"energy LOMO: median {e['median_abs_pct']:.1f}% "
          f"[{e['median_ci95'][0]:.1f}, {e['median_ci95'][1]:.1f}], "
          f"P90 {e['p90_abs_pct']:.1f}% [{e['p90_ci95'][0]:.1f}, {e['p90_ci95'][1]:.1f}], "
          f"within 30% {e['within_30pct_n']}/{e['n']}")
    print(f"R_B LOMO: median {rb['median_abs_pct']:.1f}% "
          f"[{rb['median_ci95'][0]:.1f}, {rb['median_ci95'][1]:.1f}], "
          f"P90 {rb['p90_abs_pct']:.1f}% [{rb['p90_ci95'][0]:.1f}, {rb['p90_ci95'][1]:.1f}]")
    print(f"wrote {args.json}")
    print(f"wrote {args.tex}")
    print(f"wrote {args.table}")


if __name__ == "__main__":
    main()
