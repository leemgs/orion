#!/usr/bin/env python3
"""Export measured JSON summaries as LaTeX macros used by the manuscript."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Fixed seed so the reported bootstrap intervals are reproducible from the
# committed raw trials.
BOOTSTRAP_SEED = 20260818
BOOTSTRAP_RESAMPLES = 10000


def bootstrap_mean_ci(samples: list[float], seed: int = BOOTSTRAP_SEED,
                      resamples: int = BOOTSTRAP_RESAMPLES,
                      alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of a small trial set.

    This quantifies within-machine trial variability from the committed
    per-trial records; it is not a confidence interval over a hardware
    population (see Methods).
    """
    values = np.asarray(samples, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(resamples, values.size), replace=True)
    means = draws.mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def load_cpu_trials() -> dict[float, list[float]]:
    """Group per-trial dependent-load latencies by working-set size (MiB)."""
    path = ROOT / "code/results/cpu_probe/cpu_hierarchy_records.jsonl"
    trials: dict[float, list[float]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        w_mib = record["w_bytes"] / (1024 * 1024)
        trials.setdefault(w_mib, []).append(record["lat_per_access_ns"])
    return trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "paper/generated_results.tex")
    args = parser.parse_args()

    cpu = json.loads((ROOT / "code/results/cpu_probe/cpu_hierarchy_summary.json").read_text())
    points = {point["w_mib"]: point for point in cpu["points"]}
    matrix = json.loads((ROOT / "code/results/colab_probe/summary.json").read_text())
    rc_points = [point for point in matrix["points"] if point["sweep"] == "R_C"]
    low = [point["t_total_s"] for point in rc_points if point["r_c"] < 0.5]
    full = [point["t_total_s"] for point in rc_points if point["r_c"] >= 1.0]
    low_ms, full_ms = statistics.mean(low) * 1e3, statistics.mean(full) * 1e3

    # Real accelerator measurements. The Tesla T4 (CUDA-event timing) is the
    # primary device used in the running text; A100 and TPU v5e provide the
    # cross-accelerator comparison. Order: T4, A100, TPU.
    probe = ROOT / "code/results/colab_probe"
    accel_order = ["accel_tesla-t4.json", "accel_a100.json", "accel_tpu-xla.json"]

    def summarise(path: Path) -> dict:
        data = json.loads(path.read_text())
        rc = sorted((p for p in data["points"] if p["sweep"] == "R_C"),
                    key=lambda p: p["r_c"])
        cap = statistics.mean(p["t_total_s"] for p in rc if p["r_c"] < 0.5) * 1e3
        res = statistics.mean(p["t_total_s"] for p in rc if p["r_c"] >= 1.0) * 1e3
        # Robustness of the endpoint ratio: every capacity-limited point against
        # the resident point, and the capacity-limited mean against the fastest
        # point actually measured (R_C >= 0.9), which does not use the fully
        # resident code path at all.
        per_point = [p["t_total_s"] * 1e3 / res for p in rc if p["r_c"] < 0.5]
        fastest = min(p["t_total_s"] for p in rc if p["r_c"] >= 0.9) * 1e3
        rb = [p for p in data["points"] if p["sweep"] == "R_B"]
        io = [p["t_total_s"] for p in rb if p.get("r_b") is not None and p["r_b"] < 1.0]
        ovl = [p["t_total_s"] for p in rb if p.get("r_b") is not None and p["r_b"] >= 1.0]
        return {
            "device": data["device"].split(":", 1)[-1],
            "cap_ms": cap, "res_ms": res, "ratio": cap / res,
            "per_point": per_point, "ratio_fast": cap / fastest,
            "points": rc,
            "io_ms": statistics.mean(io) * 1e3 if io else None,
            "ovl_ms": statistics.mean(ovl) * 1e3 if ovl else None,
            "xla": data.get("xla_timing_caveat", False),
        }

    accels = [summarise(probe / f) for f in accel_order if (probe / f).exists()]
    gpu = accels[0]  # Tesla T4 primary
    gpu_cap, gpu_res = gpu["cap_ms"], gpu["res_ms"]
    gpu_io, gpu_ovl = gpu["io_ms"], gpu["ovl_ms"]

    # Two-session Kaggle T4 energy/policy probe (preregistered) rows for Table 2.
    gpu_energy_summary = ROOT / "code/results/gpu_energy/summary.json"
    kaggle_rows: list[str] = []
    if gpu_energy_summary.exists():
        ges = json.loads(gpu_energy_summary.read_text(encoding="utf-8"))
        p3 = ges["p3_layered"]
        resident_row = next((r for r in p3 if r["sweep"] == "R_C"
                             and r["policy"] == "resident"), None)
        sync_rows = [r for r in p3 if r["sweep"] == "R_C"
                     and r["policy"] == "sync_pinned"]
        for skey, slabel in (("session1", "S1"), ("session2", "S2")):
            res_ps = resident_row["per_session"].get(skey) if resident_row else None
            cap_ps = [r["per_session"][skey] for r in sync_rows
                      if r["r_c"] < 0.5 and skey in r["per_session"]]
            fast_ps = [r["per_session"][skey] for r in sync_rows
                       if r["r_c"] >= 0.9 and skey in r["per_session"]]
            if not (res_ps and cap_ps and fast_ps):
                continue
            res_mean = res_ps["t_step_ms"]["mean"]
            res_sd = res_ps["t_step_ms"]["sd"]
            cap_vals = [c["t_step_ms"]["mean"] for c in cap_ps]
            cap_mean = statistics.mean(cap_vals)
            cap_sd = statistics.stdev(cap_vals) if len(cap_vals) > 1 else 0.0
            fastest = min(c["t_step_ms"]["mean"] for c in fast_ps)
            n_win = res_ps["n_windows"]
            kaggle_rows.append(
                f"Tesla T4 (Kaggle {slabel}, $n$={n_win}) & "
                f"{res_mean:.2f}$\\pm${res_sd:.2f} & "
                f"{cap_mean:.1f}$\\pm${cap_sd:.1f} & "
                f"{cap_mean / res_mean:.1f}$\\times$ & "
                f"{cap_mean / fastest:.1f}$\\times$ & three policies \\\\")

    # Round-3 Kaggle T4 session (synthetic probe + real OPT-350M checkpoint).
    r3_rows: list[str] = []
    gpu_r3_summary = ROOT / "code/results/gpu_energy_r3/summary.json"
    if gpu_r3_summary.exists():
        r3s = json.loads(gpu_r3_summary.read_text(encoding="utf-8"))
        p3r = r3s.get("p3_layered", [])
        res_r = next((r for r in p3r if r["sweep"] == "R_C"
                      and r["policy"] == "resident"), None)
        sync_r = [r for r in p3r if r["sweep"] == "R_C"
                  and r["policy"] == "sync_pinned"]
        if res_r and sync_r:
            res_mean = res_r["t_step_ms"]["mean"]
            res_sd = res_r["t_step_ms"]["sd"]
            cap_vals = [r["t_step_ms"]["mean"] for r in sync_r
                        if r["r_c"] < 0.5]
            cap_mean = statistics.mean(cap_vals)
            cap_sd = statistics.stdev(cap_vals) if len(cap_vals) > 1 else 0.0
            fast_vals = [r["t_step_ms"]["mean"] for r in sync_r
                         if r["r_c"] >= 0.9]
            fastest = min(fast_vals) if fast_vals else res_mean
            n_win = res_r["n_windows"]
            r3_rows.append(
                f"Tesla T4 (Kaggle R3, $n$={n_win}) & "
                f"{res_mean:.2f}$\\pm${res_sd:.2f} & "
                f"{cap_mean:.1f}$\\pm${cap_sd:.1f} & "
                f"{cap_mean / res_mean:.1f}$\\times$ & "
                f"{cap_mean / fastest:.1f}$\\times$ & three policies \\\\")
        m1r = r3s.get("m1_realmodel", [])
        res_m = next((r for r in m1r if r["sweep"] == "M1_A"
                      and r["policy"] == "resident"
                      and int(r["seq_len"]) == 512), None)
        sync_m = [r for r in m1r if r["sweep"] == "M1_A"
                  and r["policy"] == "sync_pinned"
                  and int(r["seq_len"]) == 512 and r["r_c"] < 0.5]
        if res_m and sync_m:
            res_mean = res_m["t_step_ms"]["mean"]
            res_sd = res_m["t_step_ms"]["sd"]
            cap_vals = [r["t_step_ms"]["mean"] for r in sync_m]
            cap_mean = statistics.mean(cap_vals)
            cap_sd = statistics.stdev(cap_vals) if len(cap_vals) > 1 else 0.0
            n_win = res_m["n_windows"]
            r3_rows.append(
                f"Tesla T4 (OPT-350M, $n$={n_win}) & "
                f"{res_mean:.1f}$\\pm${res_sd:.1f} & "
                f"{cap_mean:.0f}$\\pm${cap_sd:.0f} & "
                f"{cap_mean / res_mean:.1f}$\\times$ & "
                f"{cap_mean / res_mean:.1f}$\\times$ & real checkpoint \\\\")

    # OPT-1.3B rows for Table 2. The prefill row comes from the Round-4 session
    # (prefill does not use a KV cache and is unaffected by the cache-path
    # defect). The decode row is the corrected cached-decode re-measurement
    # (Round-6 session Z3C, cache length verified to grow); the Round-4 and
    # Round-5 decode records ran without an effective KV cache, are archived as
    # invalid (Methods) and are never tabulated here.
    r4_rows: list[str] = []
    gpu_r4_summary = ROOT / "code/results/gpu_energy_r4/summary.json"
    if gpu_r4_summary.exists():
        r4s = json.loads(gpu_r4_summary.read_text(encoding="utf-8"))
        lm = r4s.get("large_model", {})
        table_rows = lm.get("prefill", [])
        res = next((r for r in table_rows
                    if r["policy"] == "resident"
                    and r.get("precision", "fp32") == "fp32"), None)
        sync_rows = [r for r in table_rows
                     if r["policy"] == "sync_pinned"
                     and r.get("planned_f") is not None
                     and r["planned_f"] < 0.5
                     and r.get("precision", "fp32") == "fp32"]
        if res and sync_rows:
            res_mean = res["t_step_ms"]["mean"]
            res_sd = res["t_step_ms"]["sd"]
            cap_vals = [r["t_step_ms"]["mean"] for r in sync_rows]
            cap_mean = statistics.mean(cap_vals)
            cap_sd = statistics.stdev(cap_vals) if len(cap_vals) > 1 else 0.0
            n_win = res["n_windows"]
            r4_rows.append(
                f"Tesla T4 (1.3B prefill) & "
                f"{res_mean:.1f}$\\pm${res_sd:.1f} & "
                f"{cap_mean:.1f}$\\pm${cap_sd:.1f} & "
                f"{cap_mean / res_mean:.1f}$\\times$ & "
                f"{cap_mean / res_mean:.1f}$\\times$ & prefill \\\\")
    r6b_records = ROOT / "code/results/gpu_energy_r6/records_r6b_t4.jsonl"
    if r6b_records.exists():
        recs = [json.loads(line) for line in r6b_records.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        gap = [r for r in recs if r.get("experiment") == "gap_decode"]
        res_recs = [r for r in gap if r.get("policy") == "resident"]
        sync_recs = [r for r in gap if r.get("policy") == "sync_pinned"
                     and r.get("planned_f") == 0.5]
        if res_recs and sync_recs:
            def _ms(vals):
                vals = [v * 1e3 for v in vals if v is not None]
                return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)
            res_mean, res_sd = _ms([r.get("t_step_s") for r in res_recs])
            cap_mean, cap_sd = _ms([r.get("t_step_s") for r in sync_recs])
            r4_rows.append(
                f"Tesla T4 (1.3B decode) & "
                f"{res_mean:.1f}$\\pm${res_sd:.1f} & "
                f"{cap_mean:.1f}$\\pm${cap_sd:.1f} & "
                f"{cap_mean / res_mean:.1f}$\\times$ & "
                f"{cap_mean / res_mean:.1f}$\\times$ & $f{{=}}0.5$, cached \\\\")

    # Cross-accelerator comparison table (device, capacity crossover ratio).
    rows = []
    for a in accels:
        note = "$R_B$ split unreliable (XLA)" if a["xla"] else \
               ("sweep spans $R_B=1$" if a["device"].endswith("T4") else
                "sweep compute-bound")
        rows.append(f"{a['device']} & {a['res_ms']:.1f} & {a['cap_ms']:.1f} & "
                    f"{a['ratio']:.2f}$\\times$ & {a['ratio_fast']:.2f}$\\times$ & {note} \\\\")
        if a is gpu:
            rows.extend(kaggle_rows)
            rows.extend(r3_rows)
            rows.extend(r4_rows)
    table = ("% Generated by export_paper_results.py; do not edit.\n"
             "\\begin{tabular}{lrrrll}\n\\toprule\n"
             "Accelerator & Resident (ms) & Cap.-lim. (ms) & "
             "Ratio & vs fastest & Overlap sweep \\\\\n\\midrule\n"
             + "\n".join(rows) +
             "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper/generated_accel_table.tex").write_text(table)

    # Per-point table body: every R_C-sweep point of every device, so that the
    # endpoint means of Table 1 (and the robustness ratios quoted in the text)
    # can be reconstructed without the raw session outputs.
    LABELS = {"capacity-limited": "Capacity-limited",
              "io-limited": "I/O-limited",
              "coordination-dominated": "Coordination-dominated"}
    point_rows = []
    for a in accels:
        for p in a["points"]:
            r_b = "---" if p.get("r_b") is None else f"{p['r_b']:.2f}"
            label = LABELS.get(p["regime"], p["regime"])
            point_rows.append(f"{a['device']} & {p['r_c']:.2f} & {r_b} & "
                              f"{1e3 * p['t_total_s']:.1f} & {label} \\\\")
    points_table = ("% Generated by export_paper_results.py; do not edit.\n"
                    "\\begin{tabular}{lrrrl}\n\\toprule\n"
                    "Accelerator & $R_C$ & $R_B$ & $T$ (ms) & Label \\\\\n\\midrule\n"
                    + "\n".join(point_rows) +
                    "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper/generated_accel_points.tex").write_text(points_table)

    def mean(size: float) -> str:
        return f"{points[size]['lat_ns_mean']:.1f}"

    def sd(size: float) -> str:
        return f"{points[size]['lat_ns_sd']:.1f}"

    trials = load_cpu_trials()

    def ci(size: float) -> tuple[str, str]:
        lo, hi = bootstrap_mean_ci(trials[size])
        return f"{lo:.1f}", f"{hi:.1f}"

    small_lo, small_hi = ci(0.5)
    llc_lo, llc_hi = ci(48)
    boundary_lo, boundary_hi = ci(96)
    large_lo, large_hi = ci(256)

    # Full processor table body: every working-set point with mean, population
    # s.d. across the seven trials, and a 95% percentile bootstrap CI for the
    # mean (10,000 resamples, fixed seed). Generated so that no point is
    # reported selectively.
    def rc_fmt(v: float) -> str:
        return f"{v:.3f}".rstrip("0").rstrip(".")

    cpu_rows = []
    for size in sorted(trials):
        lo, hi = ci(size)
        point = points[size]
        cpu_rows.append(f"{size:g} & {rc_fmt(point['r_c'])} & "
                        f"{point['lat_ns_mean']:.1f} & {point['lat_ns_sd']:.1f} & "
                        f"{lo}--{hi} \\\\")
    cpu_table = ("% Generated by export_paper_results.py; do not edit.\n"
                 "\\begin{tabular}{rrrrl}\n\\toprule\n"
                 "Working set (MiB) & $R_C$ & Mean (ns/load) & s.d. (ns) & "
                 "95\\% CI (ns) \\\\\n\\midrule\n"
                 + "\n".join(cpu_rows) +
                 "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper/generated_cpu_table.tex").write_text(cpu_table)

    macros = {
        "CpuSmallMean": mean(0.5), "CpuSmallSd": sd(0.5),
        "CpuLlcMean": mean(48), "CpuLlcSd": sd(48),
        "CpuBoundaryMean": mean(96), "CpuBoundarySd": sd(96),
        "CpuLargeMean": mean(256), "CpuLargeSd": sd(256),
        "CpuSmallCiLo": small_lo, "CpuSmallCiHi": small_hi,
        "CpuLlcCiLo": llc_lo, "CpuLlcCiHi": llc_hi,
        "CpuBoundaryCiLo": boundary_lo, "CpuBoundaryCiHi": boundary_hi,
        "CpuLargeCiLo": large_lo, "CpuLargeCiHi": large_hi,
        "MatrixLowMeanMs": f"{low_ms:.2f}",
        "MatrixFullMeanMs": f"{full_ms:.2f}",
        "MatrixLatencyRatio": f"{low_ms / full_ms:.2f}",
        "GpuDevice": gpu["device"].split(":", 1)[-1],
        "GpuCapacityMs": f"{gpu_cap:.2f}",
        "GpuResidentMs": f"{gpu_res:.2f}",
        "GpuCapacityRatio": f"{gpu_cap / gpu_res:.2f}",
        "GpuIoMeanMs": f"{gpu_io:.2f}",
        "GpuOverlapMeanMs": f"{gpu_ovl:.2f}",
        # Nature style: numbers below ten in words.
        "NumAccel": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")[len(accels)] if len(accels) < 10 else str(len(accels)),
        "AccelCapRatioMin": f"{min(a['ratio'] for a in accels):.2f}",
        "AccelCapRatioMax": f"{max(a['ratio'] for a in accels):.2f}",
        "AccelPointRatioMin": f"{min(min(a['per_point']) for a in accels):.2f}",
        "AccelPointRatioMax": f"{max(max(a['per_point']) for a in accels):.2f}",
        "AccelFastRatioMin": f"{min(a['ratio_fast'] for a in accels):.2f}",
        "AccelFastRatioMax": f"{max(a['ratio_fast'] for a in accels):.2f}",
        "AccelCapPointWords": ("zero", "one", "two", "three", "four", "five", "six",
                              "seven", "eight", "nine", "ten", "eleven", "twelve",
                              "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                              "eighteen", "nineteen", "twenty")[
            sum(1 for a in accels for _ in [p for p in a["points"] if p["r_c"] < 0.5])],
    }
    content = "% Generated by code/experiments/export_paper_results.py; do not edit.\n"
    content += "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n"
                       for name, value in macros.items())
    args.output.write_text(content)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
