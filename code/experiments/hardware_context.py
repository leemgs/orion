#!/usr/bin/env python3
"""Analytical memory-hierarchy context for the manuscript (NOT measurements).

This script combines vendor datasheet capacity/bandwidth specifications with
published per-bit and per-operation energy estimates to show, analytically,
where representative neural-network weight footprints sit on the two-ratio
coordinate and how large the movement-energy floor is relative to arithmetic.
Nothing here is measured by this repository, and every output carries the
"analytical" label.

Inputs (committed, with sources and retrieval date):
    code/results/hardware_context/hardware_tiers.json

Outputs:
    paper/generated_hardware_context.tex      LaTeX macros (preamble)
    paper/generated_hardware_table.tex        Table 1 body (document)
    paper/figures/orion_hardware_context.png  Fig. 2 (analytical, two panels)

Usage:
    python code/experiments/hardware_context.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "code" / "results" / "hardware_context" / "hardware_tiers.json"
DEFAULT_TEX = ROOT / "paper" / "generated_hardware_context.tex"
DEFAULT_TABLE = ROOT / "paper" / "generated_hardware_table.tex"
DEFAULT_FIG = ROOT / "paper" / "figures" / "orion_hardware_context.png"

THETA_C = 0.50  # declared residency convention of the manuscript (not derived)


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


def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def latex_outputs(res: dict) -> str:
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
    lines = ["% Generated by code/experiments/hardware_context.py; do not edit.",
             "% Analytical datasheet/literature context, NOT measurements."]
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
    table = ("% Generated by code/experiments/hardware_context.py; do not edit.\n"
             "% Analytical datasheet/literature context, NOT measurements.\n"
             "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
             "\\makecell[l]{Tier\\\\(memory)} & \\makecell{$C_{\\mathrm{fast}}$\\\\(GB)} & \\makecell{$B$\\\\(GB\\,s$^{-1}$)} & "
             "\\makecell{$R_C$\\\\ 7B} & \\makecell{$R_C$\\\\ 70B} & \\makecell{$R_C$\\\\ 405B} & \\makecell{$T_{\\mathrm{tr}}$ 70B\\\\ (ms)} & "
             "\\makecell{$E_{\\mathrm{move}}$ 70B\\\\ (J)}\\\\\n\\midrule\n"
             + "\n".join(rows_tex) +
             "\n\\bottomrule\n\\end{tabular}\n")
    return "\n".join(lines) + "\n", table


def make_figure(res: dict, out: Path) -> None:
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.00, 2.50),
                               gridspec_kw={"wspace": 0.72})
    colours = {"NVIDIA H100 SXM": "#0072B2", "NVIDIA H200 SXM": "#009E73",
               "AMD Instinct MI300X": "#E69F00", "NVIDIA Jetson AGX Orin 64GB": "#D55E00"}
    short = {"NVIDIA H100 SXM": "H100 SXM", "NVIDIA H200 SXM": "H200 SXM",
             "AMD Instinct MI300X": "MI300X", "NVIDIA Jetson AGX Orin 64GB": "AGX Orin"}

    # a: analytical R_C = C_fast / W for weights-only fp16 footprints
    x = np.logspace(np.log10(4), np.log10(2000), 300)
    for r in res["rows"]:
        a.plot(x, r["capacity_gb"] / x, color=colours[r["device"]], lw=1.15)
    for w in (14.0, 140.0, 810.0):
        a.axvline(w, color="0.75", lw=0.5, ls=":")
    for r in res["rows"]:
        for w in (14.0, 140.0, 810.0):
            a.plot([w], [r["capacity_gb"] / w], "o", ms=2.4,
                   color=colours[r["device"]], mec="white", mew=0.3)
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
    a.legend(handles=handles, loc="upper right", frameon=False, fontsize=5.5,
             handlelength=1.1, labelspacing=0.25, borderpad=0.2)
    a.text(14, 0.036, "7B", ha="center", fontsize=5.2, color="0.4")
    a.text(140, 0.036, "70B", ha="center", fontsize=5.2, color="0.4")
    a.text(810, 0.036, "405B", ha="center", fontsize=5.2, color="0.4")
    a.text(-0.16, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=8)

    # b: movement-energy floor vs arithmetic energy for a 70B fp16 weight pass
    ej = res["energy_70b_j"]
    er = res["energy_pj_per_bit"]
    items = [
        ("Arithmetic\n(140 GFLOP)", ej["arithmetic"][0], ej["arithmetic"][1], "0.3"),
        ("On-die SRAM\n(0.16-1.6 pJ/bit)", ej["sram"][0], ej["sram"][1], "#56B4E9"),
        ("HBM2 ref.\n(3.9 pJ/bit)", ej["hbm2"], ej["hbm2"], "#009E73"),
        (f"Off-chip DRAM\n({er['dram'][0]:g}-{er['dram'][1]:g} pJ/bit)", ej["dram"][0], ej["dram"][1], "#D55E00"),
    ]
    ys = np.arange(len(items))
    for y, (label, lo, hi, colour) in zip(ys, items):
        if hi > lo:
            b.plot([lo, hi], [y, y], color=colour, lw=2.6, solid_capstyle="butt")
            b.plot([lo, hi], [y, y], "|", color=colour, ms=4.5, mew=1.0)
        else:
            b.plot([lo], [y], "s", color=colour, ms=4.5)
        if hi > lo:
            nd = 1 if hi >= 1.0 else 2
            label_txt = f"{lo:.{nd}f}-{hi:.{nd}f} J"
        else:
            label_txt = f"{lo:.1f} J"
        b.text(hi * 1.35, y, label_txt, va="center", fontsize=5.4)
    b.set_yticks(ys); b.set_yticklabels([it[0] for it in items], fontsize=5.6)
    b.set_xscale("log"); b.set_xlim(0.008, 3000)
    b.set_xlabel("Energy per 70B fp16 weight pass (J)")
    b.set_ylim(-0.6, len(items) - 0.35)
    b.invert_yaxis()
    b.text(0.03, 0.04, "analytical; datasheet/literature\nconstants, not measured",
           transform=b.transAxes, fontsize=5.0, color="0.35", va="bottom")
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
    macros, table = latex_outputs(res)
    args.tex.write_text(macros, encoding="utf-8")
    args.table.write_text(table, encoding="utf-8")
    make_figure(res, args.figure)
    print(f"wrote {args.tex}")
    print(f"wrote {args.table}")
    print(f"wrote {args.figure}")
    for r in res["rows"]:
        print(f"{r['device']:30s} R_C(7B)={r['rc_7b']:.2f} R_C(70B)={r['rc_70b']:.2f} "
              f"R_C(405B)={r['rc_405b']:.2f} T70={r['transfer_70b_ms']:.0f} ms "
              f"E70={r['energy_70b_lo_j']:.1f}-{r['energy_70b_hi_j']:.1f} J")
    print("energy ratios (HBM2, DRAM):", res["energy_ratio_70b"])
    print("crossover FLOP/byte:", res["crossover_flop_per_byte"])
    print("ridge FLOP/byte:", res["ridge_flop_per_byte"])


if __name__ == "__main__":
    main()
