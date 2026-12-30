#!/usr/bin/env python3
"""Analytical memory-hierarchy context for the manuscript, with measured T4 anchors.

This script combines vendor datasheet capacity/bandwidth specifications with
published per-bit and per-operation energy estimates to show, analytically,
where representative neural-network weight footprints sit on the two-ratio
coordinate and how large the movement-energy floor is relative to arithmetic.
The analytical rows/bars are NOT measurements. To ground the analytical DRAM
floor against real data, the figure and Table 1 also carry a clearly labelled
measured anchor from the committed Tesla T4 records of this repository:

  * capacity 16.1 GB from the NVML device report (memory_total_bytes);
  * 512 MiB streaming read: 277.2 GB/s at 30.8 pJ/bit board gross
    (16.2 pJ/bit incremental), n=20 windows over two sessions (Round 2);
  * pinned host link 410.4 pJ/bit and PCIe peer copy 942.6 pJ/bit board gross
    (Round 4 X1, via the committed Round-6 boundary rows);
  * the checkpoints that ran resident on the board (weight bytes from the
    committed session summaries).

No new data are produced here: every measured number is read from a committed
JSON summary under code/results/.

Inputs (committed, with sources and retrieval date):
    code/results/hardware_context/hardware_tiers.json   (analytical constants)
    code/results/gpu_energy/summary.json                 (measured Round-2 T4 stream)
    code/results/gpu_energy_r6/summary.json              (measured link rows, checkpoints)
    code/results/gpu_energy_r7/summary.json              (measured checkpoints)
    code/results/gpu_energy_r6/run_info_r6b_t4.json      (NVML memory_total_bytes)

Outputs:
    paper/generated_hardware_context.tex      LaTeX macros (preamble)
    paper/generated_hardware_table.tex        Table 1 body (document)
    paper/figures/orion_hardware_context.png  Fig. 2 (analytical + measured T4 anchor)

Usage:
    python code/experiments/hardware_context.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "code" / "results" / "hardware_context" / "hardware_tiers.json"
DEFAULT_R2_SUMMARY = ROOT / "code" / "results" / "gpu_energy" / "summary.json"
DEFAULT_R4_SUMMARY = ROOT / "code" / "results" / "gpu_energy_r4" / "summary.json"
DEFAULT_R6_SUMMARY = ROOT / "code" / "results" / "gpu_energy_r6" / "summary.json"
DEFAULT_R7_SUMMARY = ROOT / "code" / "results" / "gpu_energy_r7" / "summary.json"
DEFAULT_R6_INFO = ROOT / "code" / "results" / "gpu_energy_r6" / "run_info_r6b_t4.json"
DEFAULT_TEX = ROOT / "paper" / "generated_hardware_context.tex"
DEFAULT_TABLE = ROOT / "paper" / "generated_hardware_table.tex"
DEFAULT_FIG = ROOT / "paper" / "figures" / "orion_hardware_context.png"

THETA_C = 0.50  # declared residency convention of the manuscript (not derived)
WEIGHTS_70B_GB = 140.0  # fp16 weight pass used for the measured energy anchor


def load_data(path: Path = DEFAULT_DATA) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tier_by_id(data: dict, tier_id: str) -> dict:
    for tier in data["memory_tiers"]:
        if tier["id"] == tier_id:
            return tier
    raise KeyError(tier_id)


def compute_rc(capacity_gb: float, weights_gb: float) -> float:
    """R_C = C_fast / W for a weights-only working set."""
    return capacity_gb / weights_gb


def transfer_time_ms(bytes_gb: float, bandwidth_gbs: float) -> float:
    """T_transfer = D / B for D GB (1e9 bytes) and B GB/s."""
    return bytes_gb / bandwidth_gbs * 1e3


def movement_energy_j(bytes_gb: float, pj_per_bit: float) -> float:
    """E = D * 8 bits/byte * e_bit (pJ/bit) -> J."""
    return bytes_gb * 1e9 * 8.0 * pj_per_bit * 1e-12


def arithmetic_energy_j(ops: float, pj_per_op: float) -> float:
    return ops * pj_per_op * 1e-12


def crossover_intensity(pj_per_bit: float, pj_per_op: float) -> float:
    """Arithmetic intensity (operations per byte) at which movement energy
    equals arithmetic energy: e_bit / (8 * e_op)."""
    return pj_per_bit / (8.0 * pj_per_op)


def bandwidth_ridge(tflops: float, bandwidth_gbs: float) -> float:
    """Conventional Roofline ridge point in FLOP/byte (FLOP/s / bytes/s)."""
    return tflops * 1e3 / bandwidth_gbs  # 1e12 / 1e9 = 1e3


def analysis(data: dict) -> dict:
    fp16 = data["model_footprints"]
    w7 = fp16["7B_fp16"]["bytes_gb"]
    w70 = fp16["70B_fp16"]["bytes_gb"]
    w405 = fp16["405B_fp16"]["bytes_gb"]
    er = data["energy_references"]
    e_hbm2 = er["hbm2_pj_per_bit"]["value"]
    e_dram_lo, e_dram_hi = (er["offchip_dram_pj_per_bit"]["low"],
                            er["offchip_dram_pj_per_bit"]["high"])
    e_sram_lo, e_sram_hi = er["sram_pj_per_bit"]["low"], er["sram_pj_per_bit"]["high"]
    e_int, e_fp = er["logic_pj_per_op_45nm"]["int32_add"], er["logic_pj_per_op_45nm"]["fp32_add"]

    rows = []
    for tier in data["memory_tiers"]:
        cap, bw = tier["capacity_gb"], tier["bandwidth_gbs"]
        is_hbm = tier["memory_type"].upper().startswith("HBM")
        e_lo = e_hbm2 if is_hbm else e_dram_lo
        e_hi = e_hbm2 if is_hbm else e_dram_hi
        rows.append({
            "device": tier["device"],
            "memory_type": tier["memory_type"],
            "capacity_gb": cap,
            "bandwidth_gbs": bw,
            "rc_7b": compute_rc(cap, w7),
            "rc_70b": compute_rc(cap, w70),
            "rc_405b": compute_rc(cap, w405),
            "transfer_70b_ms": transfer_time_ms(w70, bw),
            "energy_70b_lo_j": movement_energy_j(w70, e_lo),
            "energy_70b_hi_j": movement_energy_j(w70, e_hi),
            "energy_basis": "HBM2 reference" if is_hbm else "off-chip DRAM range",
        })

    ops_70b = 2.0 * fp16["70B_fp16"]["parameters_billion"] * 1e9  # 2 FLOPs per parameter per pass
    e_comp_lo = arithmetic_energy_j(ops_70b, e_int)
    e_comp_hi = arithmetic_energy_j(ops_70b, e_fp)
    e_hbm2_j = movement_energy_j(w70, e_hbm2)
    e_dram_lo_j = movement_energy_j(w70, e_dram_lo)
    e_dram_hi_j = movement_energy_j(w70, e_dram_hi)
    e_sram_lo_j = movement_energy_j(w70, e_sram_lo)
    e_sram_hi_j = movement_energy_j(w70, e_sram_hi)

    h100 = tier_by_id(data, "h100_sxm")
    h200 = tier_by_id(data, "h200_sxm")
    return {
        "rows": rows,
        "weights_gb": {"7B": w7, "70B": w70, "405B": w405},
        "energy_pj_per_bit": {"sram": [e_sram_lo, e_sram_hi], "hbm2": e_hbm2,
                              "dram": [e_dram_lo, e_dram_hi]},
        "energy_pj_per_op": {"int32_add": e_int, "fp32_add": e_fp},
        "energy_70b_j": {
            "arithmetic": [e_comp_lo, e_comp_hi],
            "sram": [e_sram_lo_j, e_sram_hi_j],
            "hbm2": e_hbm2_j,
            "dram": [e_dram_lo_j, e_dram_hi_j],
        },
        "energy_ratio_70b": {
            "hbm2_vs_arithmetic": [e_hbm2_j / e_comp_hi, e_hbm2_j / e_comp_lo],
            "dram_vs_arithmetic": [e_dram_lo_j / e_comp_hi, e_dram_hi_j / e_comp_lo],
        },
        "operations_70b": ops_70b,
        "crossover_flop_per_byte": {
            "hbm2": [crossover_intensity(e_hbm2, e_fp), crossover_intensity(e_hbm2, e_int)],
            "dram": [crossover_intensity(e_dram_lo, e_fp), crossover_intensity(e_dram_hi, e_int)],
            "sram": [crossover_intensity(e_sram_lo, e_fp), crossover_intensity(e_sram_hi, e_int)],
        },
        "ridge_flop_per_byte": {
            "h100_fp32": bandwidth_ridge(h100["fp32_tflops"], h100["bandwidth_gbs"]),
            "h200_fp32": bandwidth_ridge(h200["fp32_tflops"], h200["bandwidth_gbs"]),
        },
        "peak_compute_70b_h100_ms": ops_70b / (h100["fp32_tflops"] * 1e12) * 1e3,
    }


def measured_context(data: dict, r2: dict, r4: dict, r6: dict, r7: dict,
                     r6_info: dict) -> dict:
    """Measured Tesla T4 anchors read from committed summaries (no new data).

    Returns per-bit energies (pJ/bit, board gross), the energy of one 70-billion-
    parameter fp16 weight pass (140 GB) at each measured link, and the
    checkpoints that ran resident on the 16 GB board.
    """
    stream_row = next(r for r in r2["p1_stream"] if r["size_mib"] == 512)
    b_stream = float(stream_row["bandwidth_gbs"]["mean"])
    e_stream_gross = float(stream_row["energy_gross_pj_per_bit"]["mean"])
    e_stream_inc = float(stream_row["energy_incremental_pj_per_bit"]["mean"])
    n_stream = int(stream_row["energy_gross_pj_per_bit"]["n"])

    boundary = {r["short"]: r for r in r6["boundary_r6"]["rows"] if r.get("class") == "measured"}
    host = boundary["Host pinned"]
    peer = boundary["PCIe P2P"]

    mem_bytes = r6_info.get("memory_total_bytes")
    cap_gb = float(mem_bytes) / 1e9 if mem_bytes else 16.0
    w7 = data["model_footprints"]["7B_fp16"]["bytes_gb"]
    w70 = data["model_footprints"]["70B_fp16"]["bytes_gb"]
    w405 = data["model_footprints"]["405B_fp16"]["bytes_gb"]

    # Checkpoints that ran resident on the board (weight bytes from the
    # committed session summaries; checkpoints >= 4 GB of the fp16 layout).
    ckpts = []
    for row in r6["z3a"]["rows"]:
        if row.get("phase") == "prefill" and row.get("policy") == "resident":
            ckpts.append((row["tag"], row["model_id"], row["decoder_bytes"]))
    for row in r7["r7"]["z3d"]["rows"]:
        if row.get("phase") == "prefill" and row.get("policy") == "resident":
            ckpts.append((row["tag"], row["model_id"], row["decoder_bytes"]))
    seen = {}
    for tag, model_id, dec_bytes in ckpts:
        seen.setdefault(tag, {"tag": tag, "model_id": model_id,
                              "weights_gb": float(dec_bytes) / 1e9})
    checkpoints = sorted((c for c in seen.values() if c["weights_gb"] >= 4.0),
                         key=lambda c: c["weights_gb"])
    # OPT-1.3B fp16 from the Round-4 prefill transfer (f=0.5 -> 2 x transferred).
    opt13 = next((r for r in r4["large_model"]["prefill"]
                  if r.get("precision") == "fp16" and r.get("planned_f") == 0.5
                  and r.get("policy") == "sync_pinned"), None)
    if opt13 and opt13.get("bytes_transferred"):
        checkpoints.append({"tag": "opt1.3b", "model_id": "facebook/opt-1.3b",
                            "weights_gb": 2.0 * opt13["bytes_transferred"] / 1e9})
    return {
        "capacity_gb": cap_gb,
        "stream": {"bw_gbs": b_stream, "gross_pj_per_bit": e_stream_gross,
                   "inc_pj_per_bit": e_stream_inc, "n_windows": n_stream,
                   "size_mib": 512},
        "host_pinned": {"bw_gbs": float(host["bandwidth_gbs"]),
                        "gross_pj_per_bit": float(host["pj_per_bit"])},
        "pcie_p2p": {"bw_gbs": float(peer["bandwidth_gbs"]),
                     "gross_pj_per_bit": float(peer["pj_per_bit"])},
        "stream_e70_j": movement_energy_j(WEIGHTS_70B_GB, e_stream_gross),
        "stream_e70_inc_j": movement_energy_j(WEIGHTS_70B_GB, e_stream_inc),
        "host_e70_j": movement_energy_j(WEIGHTS_70B_GB, float(host["pj_per_bit"])),
        "peer_e70_j": movement_energy_j(WEIGHTS_70B_GB, float(peer["pj_per_bit"])),
        "rc_7b": cap_gb / w7, "rc_70b": cap_gb / w70, "rc_405b": cap_gb / w405,
        "transfer_70b_ms": transfer_time_ms(w70, b_stream),
        "checkpoints": checkpoints,
    }


def load_measured(data: dict | None = None, r2_path: Path = DEFAULT_R2_SUMMARY,
                  r4_path: Path = DEFAULT_R4_SUMMARY, r6_path: Path = DEFAULT_R6_SUMMARY,
                  r7_path: Path = DEFAULT_R7_SUMMARY,
                  info_path: Path = DEFAULT_R6_INFO) -> dict:
    """Load the committed summaries and return the measured T4 anchors."""
    if data is None:
        data = load_data()
    return measured_context(
        data,
        json.loads(r2_path.read_text(encoding="utf-8")),
        json.loads(r4_path.read_text(encoding="utf-8")),
        json.loads(r6_path.read_text(encoding="utf-8")),
        json.loads(r7_path.read_text(encoding="utf-8")),
        json.loads(info_path.read_text(encoding="utf-8")),
    )


def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def latex_outputs(res: dict, meas: dict | None = None) -> str:
    er = res["energy_pj_per_bit"]
    eop = res["energy_pj_per_op"]
    ej = res["energy_70b_j"]
    ratio = res["energy_ratio_70b"]
    cross = res["crossover_flop_per_byte"]
    ridge = res["ridge_flop_per_byte"]
    rows_by_id = {r["device"]: r for r in res["rows"]}
    h100 = rows_by_id["NVIDIA H100 SXM"]
    h200 = rows_by_id["NVIDIA H200 SXM"]
    mi = rows_by_id["AMD Instinct MI300X"]
    orin = rows_by_id["NVIDIA Jetson AGX Orin 64GB"]

    macros = {
        "HwSramPjBitLow": fmt(er["sram"][0]), "HwSramPjBitHigh": fmt(er["sram"][1], 1),
        "HwHbmTwoPjBit": fmt(er["hbm2"], 1),
        "HwDramPjBitLow": fmt(er["dram"][0], 0), "HwDramPjBitHigh": fmt(er["dram"][1], 0),
        "HwOpIntPj": fmt(eop["int32_add"], 1), "HwOpFpPj": fmt(eop["fp32_add"], 1),
        "HwModelSevenGB": fmt(res["weights_gb"]["7B"], 0),
        "HwModelSeventyGB": fmt(res["weights_gb"]["70B"], 0),
        "HwModelFourOhFiveGB": fmt(res["weights_gb"]["405B"], 0),
        "HwRcHOneSeventy": fmt(h100["rc_70b"]), "HwRcHTwoSeventy": fmt(h200["rc_70b"]),
        "HwRcMITwoSeventy": fmt(mi["rc_70b"]), "HwRcOrinSeventy": fmt(orin["rc_70b"]),
        "HwRcHOneFourOhFive": fmt(h100["rc_405b"]), "HwRcMITwoFourOhFive": fmt(mi["rc_405b"]),
        "HwRcOrinSeven": fmt(orin["rc_7b"], 1),
        "HwTransferSeventyHOne": fmt(h100["transfer_70b_ms"], 0),
        "HwTransferSeventyHTwo": fmt(h200["transfer_70b_ms"], 0),
        "HwTransferSeventyMITwo": fmt(mi["transfer_70b_ms"], 0),
        "HwTransferSeventyOrin": fmt(orin["transfer_70b_ms"], 0),
        "HwEnergyHbmTwoJ": fmt(ej["hbm2"], 1),
        "HwEnergyDramLowJ": fmt(ej["dram"][0], 1), "HwEnergyDramHighJ": fmt(ej["dram"][1], 1),
        "HwEnergyComputeLowJ": fmt(ej["arithmetic"][0], 3),
        "HwEnergyComputeHighJ": fmt(ej["arithmetic"][1], 3),
        "HwEnergySramLowJ": fmt(ej["sram"][0], 1), "HwEnergySramHighJ": fmt(ej["sram"][1], 1),
        "HwRatioHbmTwoMin": fmt(ratio["hbm2_vs_arithmetic"][0], 0),
        "HwRatioHbmTwoMax": fmt(ratio["hbm2_vs_arithmetic"][1], 0),
        "HwRatioDramMin": fmt(ratio["dram_vs_arithmetic"][0], 0),
        "HwRatioDramMax": fmt(ratio["dram_vs_arithmetic"][1], 0),
        "HwCrossoverHbmTwoMin": fmt(cross["hbm2"][0], 1),
        "HwCrossoverHbmTwoMax": fmt(cross["hbm2"][1], 1),
        "HwCrossoverDramMin": fmt(cross["dram"][0], 1),
        "HwCrossoverDramMax": fmt(cross["dram"][1], 0),
        "HwCrossoverSramMin": fmt(cross["sram"][0], 2),
        "HwCrossoverSramMax": fmt(cross["sram"][1], 1),
        "HwRidgeHOne": fmt(ridge["h100_fp32"], 0),
        "HwRidgeHTwo": fmt(ridge["h200_fp32"], 0),
        "HwPeakComputeSeventyMs": fmt(res["peak_compute_70b_h100_ms"], 1),
    }
    if meas is not None:
        macros.update({
            "HwMeasTFourCapGB": fmt(meas["capacity_gb"], 1),
            "HwMeasTFourBw": fmt(meas["stream"]["bw_gbs"], 1),
            "HwMeasTFourStreamPj": fmt(meas["stream"]["gross_pj_per_bit"], 1),
            "HwMeasTFourStreamIncPj": fmt(meas["stream"]["inc_pj_per_bit"], 1),
            "HwMeasTFourStreamJ": fmt(meas["stream_e70_j"], 1),
            "HwMeasTFourStreamIncJ": fmt(meas["stream_e70_inc_j"], 1),
            "HwMeasTFourHostPj": fmt(meas["host_pinned"]["gross_pj_per_bit"], 0),
            "HwMeasTFourHostJ": fmt(meas["host_e70_j"], 0),
            "HwMeasTFourPeerPj": fmt(meas["pcie_p2p"]["gross_pj_per_bit"], 0),
            "HwMeasTFourPeerJ": f"{meas['peer_e70_j']:,.0f}",
            "HwMeasTFourStreamN": str(meas["stream"]["n_windows"]),
            "HwMeasTFourRcSeven": fmt(meas["rc_7b"], 2),
            "HwMeasTFourRcSeventy": fmt(meas["rc_70b"], 2),
            "HwMeasTFourRcFourOhFive": fmt(meas["rc_405b"], 2),
            "HwMeasTFourTransferSeventyMs": fmt(meas["transfer_70b_ms"], 0),
        })
    lines = ["% Generated by code/experiments/hardware_context.py; do not edit.",
             "% Analytical datasheet/literature context (NOT measurements except where marked measured)."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]

    short_device = {"NVIDIA H100 SXM": "H100 SXM", "NVIDIA H200 SXM": "H200 SXM",
                    "AMD Instinct MI300X": "MI300X",
                    "NVIDIA Jetson AGX Orin 64GB": "AGX Orin 64GB"}

    def row(r: dict, dagger: str) -> str:
        if r["energy_70b_lo_j"] == r["energy_70b_hi_j"]:
            e = f"{r['energy_70b_lo_j']:.1f}{dagger}"
        else:
            e = f"{r['energy_70b_lo_j']:.1f}--{r['energy_70b_hi_j']:.1f}{dagger}"
        name = short_device.get(r["device"], r["device"])
        return (f"{name} ({r['memory_type']}) & {r['capacity_gb']:.0f} & "
                f"{r['bandwidth_gbs']:,.1f} & {r['rc_7b']:.2f} & {r['rc_70b']:.2f} & "
                f"{r['rc_405b']:.2f} & {r['transfer_70b_ms']:.0f} & {e} \\\\")

    rows_tex = []
    for r in res["rows"]:
        dagger = r"$^\dagger$" if r["energy_basis"] == "HBM2 reference" else r"$^\ddagger$"
        rows_tex.append(row(r, dagger))
    measured_row = []
    if meas is not None:
        measured_row = [
            "\\midrule",
            (f"Tesla T4 GDDR6 (measured) & {meas['capacity_gb']:.1f} & "
             f"{meas['stream']['bw_gbs']:,.1f} & {meas['rc_7b']:.2f} & {meas['rc_70b']:.2f} & "
             f"{meas['rc_405b']:.2f} & {meas['transfer_70b_ms']:.0f} & "
             f"{meas['stream_e70_inc_j']:.1f}--{meas['stream_e70_j']:.1f} \\\\"),
        ]
    table = ("% Generated by code/experiments/hardware_context.py; do not edit.\n"
             "% Analytical datasheet/literature context (NOT measurements except where marked measured).\n"
             "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
             "\\makecell[l]{Tier\\\\(memory)} & \\makecell{$C_{\\mathrm{fast}}$\\\\(GB)} & \\makecell{$B$\\\\(GB\\,s$^{-1}$)} & "
             "\\makecell{$R_C$\\\\ 7B} & \\makecell{$R_C$\\\\ 70B} & \\makecell{$R_C$\\\\ 405B} & \\makecell{$T_{\\mathrm{tr}}$ 70B\\\\ (ms)} & "
             "\\makecell{$E_{\\mathrm{move}}$ 70B\\\\ (J)}\\\\\n\\midrule\n"
             + "\n".join(rows_tex) +
             ("\n" + "\n".join(measured_row) if measured_row else "") +
             "\n\\bottomrule\n\\end{tabular}\n")
    return "\n".join(lines) + "\n", table


def make_figure(res: dict, meas: dict | None, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Drawn slightly wider than the printed text width (~5.17 in) and scaled to
    # \linewidth, so the type below prints at ~5.6-6.0 pt (journal: 5-7 pt).
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
                         "axes.linewidth": 0.8, "font.family": "DejaVu Sans",
                         "legend.fontsize": 5.8})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.00, 2.85),
                               gridspec_kw={"wspace": 0.78})
    colours = {"NVIDIA H100 SXM": "#0072B2", "NVIDIA H200 SXM": "#009E73",
               "AMD Instinct MI300X": "#E69F00", "NVIDIA Jetson AGX Orin 64GB": "#D55E00"}
    short = {"NVIDIA H100 SXM": "H100 SXM", "NVIDIA H200 SXM": "H200 SXM",
             "AMD Instinct MI300X": "MI300X", "NVIDIA Jetson AGX Orin 64GB": "AGX Orin"}

    # a: analytical R_C = C_fast / W for weights-only fp16 footprints; the T4
    # line uses the measured NVML capacity and stars mark measured checkpoints.
    x = np.logspace(np.log10(4), np.log10(2000), 300)
    for r in res["rows"]:
        a.plot(x, r["capacity_gb"] / x, color=colours[r["device"]], lw=1.15)
    if meas is not None:
        a.plot(x, meas["capacity_gb"] / x, color="#CC79A7", lw=1.3)
    for w in (14.0, 140.0, 810.0):
        a.axvline(w, color="0.75", lw=0.5, ls=":")
    for r in res["rows"]:
        for w in (14.0, 140.0, 810.0):
            a.plot([w], [r["capacity_gb"] / w], "o", ms=2.4,
                   color=colours[r["device"]], mec="white", mew=0.3)
    if meas is not None:
        for ck in meas["checkpoints"]:
            w = ck["weights_gb"]
            if 4.0 <= w <= 2000.0:
                a.plot([w], [meas["capacity_gb"] / w], "*", ms=5.5,
                       color="#CC79A7", mec="white", mew=0.4, zorder=4)
    a.axhline(THETA_C, color="#d9534f", lw=0.9, ls="--")
    a.axhline(1.0, color="0.35", lw=0.7, ls="-")
    a.axhspan(0.03, THETA_C, color="#f4cccc", alpha=0.55, zorder=0)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(4, 2000); a.set_ylim(0.03, 30)
    a.set_xlabel("Weights, fp16 (GB)")
    a.set_ylabel(r"$R_C=C_{\mathrm{fast}}/W$")
    a.text(4.6, THETA_C * 0.50, r"$R_C<\theta_C=0.5$", color="#c9302c", fontsize=5.8)
    handles = [plt.Line2D([], [], color=colours[r["device"]], lw=1.2,
                          label=short[r["device"]]) for r in res["rows"]]
    if meas is not None:
        handles.append(plt.Line2D([], [], color="#CC79A7", lw=1.3,
                                  label="T4 GDDR6 (measured)"))
    a.legend(handles=handles, loc="upper right", frameon=False, fontsize=5.2,
             handlelength=1.1, labelspacing=0.22, borderpad=0.2)
    a.text(14, 0.036, "7B", ha="center", fontsize=5.2, color="0.4")
    a.text(140, 0.036, "70B", ha="center", fontsize=5.2, color="0.4")
    a.text(810, 0.036, "405B", ha="center", fontsize=5.2, color="0.4")
    if meas is not None:
        tag_map = {"opt2p7b": "OPT-2.7B", "opt6p7b": "OPT-6.7B",
                   "mistral7b": "Mistral-7B", "smollm2_1p7b": "SmolLM2",
                   "qwen2p5_1p5b": "Qwen2.5", "opt1.3b": "OPT-1.3B"}
        for ck in meas["checkpoints"]:
            w = ck["weights_gb"]
            if not (4.0 <= w <= 2000.0):
                continue
            y = meas["capacity_gb"] / w
            lab = tag_map.get(ck["tag"], ck["tag"])
            box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)
            if ck["tag"] == "mistral7b":
                a.annotate(lab, (w, y), xytext=(w * 0.84, y * 0.66), fontsize=4.8,
                           color="0.25", ha="right", va="top", bbox=box)
            elif ck["tag"] == "opt6p7b":
                a.annotate(lab, (w, y), xytext=(w * 1.10, y * 1.24), fontsize=4.8,
                           color="0.25", ha="left", va="bottom", bbox=box)
            else:
                a.annotate(lab, (w, y), xytext=(w * 1.12, y * 1.34), fontsize=4.8,
                           color="0.25", ha="left", va="bottom", bbox=box)
    a.text(-0.16, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=8)

    # b: movement-energy floor vs arithmetic energy for a 70B fp16 weight pass;
    # measured T4 link anchors are overlaid as diamonds on the same axis.
    ej = res["energy_70b_j"]
    er = res["energy_pj_per_bit"]
    items = [
        ("Arithmetic\n(140 GFLOP)", ej["arithmetic"][0], ej["arithmetic"][1], "0.3", "analytical"),
        ("On-die SRAM\n(0.16-1.6 pJ/bit)", ej["sram"][0], ej["sram"][1], "#56B4E9", "analytical"),
        ("HBM2 ref.\n(3.9 pJ/bit)", ej["hbm2"], ej["hbm2"], "#009E73", "analytical"),
        (f"Off-chip DRAM\n({er['dram'][0]:g}-{er['dram'][1]:g} pJ/bit)", ej["dram"][0], ej["dram"][1], "#D55E00", "analytical"),
    ]
    if meas is not None:
        items += [
            (f"Measured: T4 GDDR6 stream\n({meas['stream']['gross_pj_per_bit']:.1f} pJ/bit gross)",
             meas["stream_e70_inc_j"], meas["stream_e70_j"], "#CC79A7", "measured"),
            (f"Measured: T4 host pinned\n({meas['host_pinned']['gross_pj_per_bit']:.0f} pJ/bit gross)",
             meas["host_e70_j"], meas["host_e70_j"], "#CC79A7", "measured"),
            (f"Measured: T4 PCIe P2P\n({meas['pcie_p2p']['gross_pj_per_bit']:.0f} pJ/bit gross)",
             meas["peer_e70_j"], meas["peer_e70_j"], "#CC79A7", "measured"),
        ]
    ys = np.arange(len(items))
    for y, (label, lo, hi, colour, kind) in zip(ys, items):
        if kind == "analytical":
            if hi > lo:
                b.plot([lo, hi], [y, y], color=colour, lw=2.6, solid_capstyle="butt")
                b.plot([lo, hi], [y, y], "|", color=colour, ms=4.5, mew=1.0)
            else:
                b.plot([lo], [y], "s", color=colour, ms=4.5)
        else:
            if hi > lo:
                b.plot([lo, hi], [y, y], color=colour, lw=0.9)
                b.plot([lo], [y], "D", color="white", mec=colour, ms=3.8, mew=0.9)
            b.plot([hi], [y], "D", color=colour, ms=4.2)
        if hi > lo:
            nd = 1 if hi >= 1.0 else 2
            label_txt = f"{lo:.{nd}f}-{hi:.{nd}f} J"
        else:
            label_txt = f"{lo:.1f} J"
        if hi >= 100:
            label_txt = f"{lo:.0f} J"
        b.text(hi * 1.35 if hi > 0.05 else 0.05, y, label_txt, va="center", fontsize=5.4)
    if meas is not None:
        b.axhline(3.5, color="0.6", lw=0.6, ls="--")
    b.set_yticks(ys); b.set_yticklabels([it[0] for it in items], fontsize=5.6)
    b.set_xscale("log"); b.set_xlim(0.008, 5000)
    b.set_xlabel("Energy per 70B fp16 weight pass (J)")
    b.set_ylim(-0.6, len(items) - 0.35)
    b.invert_yaxis()
    b.text(0.02, 0.03, "bars: analytical\ndiamonds: measured (T4 gross)",
           transform=b.transAxes, fontsize=4.7, color="0.35", va="bottom")
    b.text(-0.26, 1.02, "b", transform=b.transAxes, fontweight="bold", fontsize=8)
    for ax in (a, b):
        ax.tick_params(pad=1.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()
    data = load_data(args.data)
    res = analysis(data)
    meas = load_measured(data)
    macros, table = latex_outputs(res, meas)
    args.tex.write_text(macros, encoding="utf-8")
    args.table.write_text(table, encoding="utf-8")
    make_figure(res, meas, args.figure)
    print(f"wrote {args.tex}")
    print(f"wrote {args.table}")
    print(f"wrote {args.figure}")
    for r in res["rows"]:
        print(f"{r['device']:30s} R_C(7B)={r['rc_7b']:.2f} R_C(70B)={r['rc_70b']:.2f} "
              f"R_C(405B)={r['rc_405b']:.2f} T70={r['transfer_70b_ms']:.0f} ms "
              f"E70={r['energy_70b_lo_j']:.1f}-{r['energy_70b_hi_j']:.1f} J")
    print(f"measured T4 anchor: C={meas['capacity_gb']:.1f} GB, stream {meas['stream']['bw_gbs']:.1f} GB/s "
          f"at {meas['stream']['gross_pj_per_bit']:.1f} pJ/bit gross ({meas['stream']['inc_pj_per_bit']:.1f} inc) "
          f"-> {meas['stream_e70_inc_j']:.1f}-{meas['stream_e70_j']:.1f} J per 70B pass; "
          f"host pinned {meas['host_pinned']['gross_pj_per_bit']:.0f} pJ/bit -> {meas['host_e70_j']:.0f} J; "
          f"PCIe P2P {meas['pcie_p2p']['gross_pj_per_bit']:.0f} pJ/bit -> {meas['peer_e70_j']:.0f} J")
    print("measured resident checkpoints (>=4 GB):",
          [(c['tag'], round(c['weights_gb'], 2)) for c in meas['checkpoints'] if c['weights_gb'] >= 4])
    print("energy ratios (HBM2, DRAM):", res["energy_ratio_70b"])
    print("crossover FLOP/byte:", res["crossover_flop_per_byte"])
    print("ridge FLOP/byte:", res["ridge_flop_per_byte"])


if __name__ == "__main__":
    main()
