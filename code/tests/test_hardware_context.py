import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import hardware_context as h  # noqa: E402


def test_analytical_arithmetic():
    assert h.compute_rc(80.0, 140.0) == pytest.approx(80 / 140)
    assert h.transfer_time_ms(140.0, 3350.0) == pytest.approx(41.791, rel=1e-3)
    assert h.movement_energy_j(140.0, 3.9) == pytest.approx(4.368, rel=1e-9)
    assert h.arithmetic_energy_j(140e9, 0.9) == pytest.approx(0.126, rel=1e-9)
    assert h.crossover_intensity(3.9, 0.9) == pytest.approx(3.9 / (8 * 0.9))
    assert h.bandwidth_ridge(67.0, 3350.0) == pytest.approx(20.0)


def test_committed_sources_are_labelled_analytical():
    data = h.load_data()
    assert "NOT measurements" in data["note"]
    capacities = {t["id"]: t["capacity_gb"] for t in data["memory_tiers"]}
    bandwidths = {t["id"]: t["bandwidth_gbs"] for t in data["memory_tiers"]}
    assert capacities == {"h100_sxm": 80.0, "h200_sxm": 141.0,
                          "mi300x": 192.0, "jetson_agx_orin_64gb": 64.0}
    assert bandwidths == {"h100_sxm": 3350.0, "h200_sxm": 4800.0,
                          "mi300x": 5300.0, "jetson_agx_orin_64gb": 204.8}
    er = data["energy_references"]
    assert er["hbm2_pj_per_bit"]["value"] == 3.9
    assert er["logic_pj_per_op_45nm"]["int32_add"] == 0.1
    assert er["logic_pj_per_op_45nm"]["fp32_add"] == 0.9
    for tier in data["memory_tiers"]:
        assert tier["source"] and tier["source_url"]


def test_analysis_values_and_ranges():
    res = h.analysis(h.load_data())
    rows = {r["device"]: r for r in res["rows"]}
    assert rows["NVIDIA H100 SXM"]["rc_70b"] == pytest.approx(80 / 140)
    assert rows["NVIDIA H200 SXM"]["rc_70b"] == pytest.approx(141 / 140)
    assert rows["NVIDIA Jetson AGX Orin 64GB"]["rc_70b"] == pytest.approx(64 / 140)
    assert rows["NVIDIA H100 SXM"]["energy_70b_lo_j"] == pytest.approx(4.368)
    assert rows["NVIDIA Jetson AGX Orin 64GB"]["energy_70b_lo_j"] == pytest.approx(
        140e9 * 8 * 10e-12)
    assert res["crossover_flop_per_byte"]["hbm2"][0] == pytest.approx(0.5417, rel=1e-3)
    assert res["ridge_flop_per_byte"]["h100_fp32"] == pytest.approx(20.0)
    assert res["ridge_flop_per_byte"]["h200_fp32"] == pytest.approx(13.958, rel=1e-3)
    # movement energy is at least an order of magnitude above arithmetic
    assert res["energy_ratio_70b"]["hbm2_vs_arithmetic"][0] > 10


def test_generated_table_and_macros_match_fresh_run():
    res = h.analysis(h.load_data())
    macros, table = h.latex_outputs(res)
    tex = h.DEFAULT_TEX.read_text(encoding="utf-8")
    body = h.DEFAULT_TABLE.read_text(encoding="utf-8")
    assert tex == macros and body == table
    assert "NOT measurements" in tex and "NOT measurements" in body
    assert r"\newcommand{\HwRcHOneSeventy}{0.57}" in tex
    assert r"\newcommand{\HwHbmTwoPjBit}{3.9}" in tex
    assert r"\newcommand{\HwRidgeHOne}{20}" in tex
    assert body.count(r" \\") >= 4
    assert body.count("$^\\dagger$") == 3


def test_committed_figure_exists():
    assert h.DEFAULT_FIG.exists()
    assert h.DEFAULT_FIG.stat().st_size > 10_000
