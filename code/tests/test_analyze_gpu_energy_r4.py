import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy_r4 as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy_r4"


def _load():
    records = a.load_jsonl(RESULTS / "records_r4_t4.jsonl")
    info = json.loads((RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    return records, info


def _summary():
    records, info = _load()
    return a.analyze(records, info), records, info


def test_probe_script_hash_matches_committed_run_info():
    _records, info = _load()
    probe = CODE_ROOT / "experiments" / "gpu_energy_r4_probe.py"
    digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    assert digest == info["script_sha256"]
    assert info["smoke_test"] is False
    assert info["protocol"] == "paper/submission/gpu_energy_r4_protocol.md"
    assert "T4" in info["device_name"]


def test_committed_summary_matches_recomputed_analysis():
    summary, records, info = _summary()
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary == committed


def test_interconnect_both_boards_measured_and_peer_recorded():
    summary, records, info = _summary()
    rows = summary["interconnect"]["rows"]
    assert len(rows) == 8  # four kinds x two sizes
    assert all(r["n_windows"] == 10 for r in rows)
    peer = next(r for r in rows if r["kind"] == "d2d_peer" and r["size_mib"] == 512)
    assert len(peer["board_energy_pj_per_bit"]) == 2
    assert peer["bandwidth_gbs"]["mean"] > 1.0
    assert peer["energy_gross_pj_per_bit"]["mean"] > 0
    h2d = next(r for r in rows if r["kind"] == "h2d_pinned" and r["size_mib"] == 512)
    assert h2d["bandwidth_gbs"]["mean"] > 5.0
    assert info["capability"]["peer_access_0_to_1"] in (True, False)


def test_host_offload_versus_second_package():
    summary, records, info = _summary()
    rows = {r["policy"]: r for r in summary["host_vs_package"]["rows"]}
    assert set(rows) >= {"resident", "host_sync_pageable", "host_sync_pinned",
                         "host_overlap_pinned", "dual_gpu_shard"}
    for r in rows.values():
        assert r["logit_valid_frac"] == 1.0
        assert r["logit_max_abs_diff"]["max"] <= 1e-3
    host = rows["host_sync_pinned"]
    dual = rows["dual_gpu_shard"]
    assert host["bytes_transferred"] == 12 * 50384896
    assert dual["bytes_transferred"] == 2 * 512 * 1024 * 4
    chk = summary["host_vs_package"]["checks"]
    assert chk["H1_dual_vs_host_sync"]["traffic_ratio"] > 100
    # the dual-package shard moves activations and was faster in latency than
    # synchronous pinned host offloading at the same 12/12 split
    assert chk["H1_dual_vs_host_sync"]["t_ratio_latency"] < 1.0
    assert len(dual["boards"]) == 2
    assert dual["capacity_packages"] == 2
    assert chk["H2_dual_vs_resident"]["energy_ratio"] > 1.0


def test_precision_scaling_rows():
    summary, records, info = _summary()
    rows = {r["mode"]: r for r in summary["precision"]["rows"]}
    assert {"fp32", "fp16", "int8_wo"} <= set(rows)
    fp32, fp16, int8 = rows["fp32"], rows["fp16"], rows["int8_wo"]
    assert fp32["decoder_weight_bytes"] == 1209237504
    assert fp16["decoder_weight_bytes"] * 2 == fp32["decoder_weight_bytes"]
    assert int8["decoder_weight_bytes"] < fp32["decoder_weight_bytes"] / 3
    assert fp32["logit_max_abs_diff_initial"] == 0.0
    assert fp16["logit_max_abs_diff_initial"] < 0.2
    assert int8["logit_max_abs_diff_initial"] < 2.0
    assert fp32["effective_rc_512mib_budget"] < fp16["effective_rc_512mib_budget"]
    assert fp16["effective_rc_512mib_budget"] <= 1.0
    # bf16 either measured or its failure is recorded honestly
    status = {s["mode"]: s for s in summary["precision"]["status"]}
    if "bf16" not in rows:
        assert "bf16" in status and status["bf16"].get("error")
    off = {(r["precision"], r["policy"]): r for r in summary["precision"]["offload_rows"]}
    assert ("fp32", "sync_pinned") in off and ("fp16", "sync_pinned") in off
    assert off[("fp16", "sync_pinned")]["bytes_transferred"] * 2 == \
        off[("fp32", "sync_pinned")]["bytes_transferred"]
    assert off[("fp32", "sync_pinned")]["logit_valid_frac"] == 1.0
    assert off[("fp16", "sync_pinned")]["logit_valid_frac"] == 1.0


def test_large_checkpoint_prefill_and_decode():
    summary, records, info = _summary()
    lm = summary["large_model"]
    pre = lm["prefill"]
    dec = lm["decode"]
    assert len(pre) >= 11
    assert len(dec) >= 4
    for r in pre + dec:
        if r["precision"] == "fp32":
            assert r["logit_valid_frac"] == 1.0
            assert r["logit_max_abs_diff"]["max"] <= 1e-3
    chk = lm["checks"]
    assert chk["H1_phase_contrast"]["time_ratio"] > 5.0
    assert chk["H1_phase_contrast"]["energy_ratio"] > 5.0
    assert chk["H2_residency_prefill"]["ratio"] > 1.0
    # the decode grid has no point below theta_C=0.5; every offloaded decode
    # point exceeds resident latency (recorded honestly)
    assert "H2_residency_decode" not in chk
    assert chk["decode_offloaded_vs_resident"]["min"] > 1.0
    assert chk["H3_decode_rb"]["frac_below_one"] == 1.0
    assert chk["H3_decode_rb"]["max"] < 1.0
    assert chk["prefill_rb"]["max"] > 1.0


def test_board_dvfs_and_power_limit_honesty():
    summary, records, info = _summary()
    dv = summary["dvfs"]
    assert len(dv["sweep"]) == 5
    assert len(dv["soak"]) == 6
    assert dv["checks"]["energy_per_token_ratio"] is not None
    pl = summary["power_limit"]
    assert pl["modifiable"] in (True, False)
    assert pl["before_w"] == 70.0
    # in this Kaggle container the limit could not be changed: the attempts
    # and the NVML error are recorded rather than a power-cap sweep
    if pl["modifiable"] is False:
        assert pl["attempts"]
        assert any(a_i.get("returncode") not in (0, None) or a_i.get("readback_w") == 70.0
                   for a_i in pl["attempts"])
    rapl = info["rapl"]
    assert rapl["available"] is False


def test_analytical_design_map_is_labelled_projection():
    summary, records, info = _summary()
    rows = summary["design_map"]["rows"]
    assert len(rows) == len(a.X6_MODELS_B) * 3 * 2
    r70 = next(r for r in rows if r["model_b"] == 70.0
               and r["capacity"] == "H100 80 GB" and r["phase"] == "decode-1")
    assert r70["b_star_gbs"] > 1e5  # 60 GB / 0.14 ms ~ 4.2e5 GB/s
    assert r70["nonresident_gb"] == 60.0
    r70p = next(r for r in rows if r["model_b"] == 70.0
                and r["capacity"] == "H100 80 GB" and r["phase"] == "prefill-512")
    assert 500.0 < r70p["b_star_gbs"] < 1500.0
    r_h200 = next(r for r in rows if r["model_b"] == 70.0
                  and r["capacity"] == "H200 141 GB" and r["phase"] == "decode-1")
    assert r_h200["nonresident_gb"] == 0.0
    assert "not a measurement" in summary["design_map"]["assumptions"]["note"]
    lk = summary["links"]
    assert len([r for r in lk["measured"] if r["size_mib"] == 512]) == 4
    assert any("HBM3e" in d["label"] for d in lk["datasheet"])
    assert any("NVLink" in d["label"] for d in lk["datasheet"])


def test_latex_tables_and_macros_present():
    tex = (ROOT / "paper/generated_gpu_energy_r4.tex").read_text(encoding="utf-8")
    for macro in ("GpuRFourPeerBw", "GpuRFourDualVsHostTime",
                  "GpuRFourPrecFpOneSixRcEff", "GpuRFourLargeDecodeResidentTokMs",
                  "GpuRFourPhaseTimeRatio", "GpuRFourMapSeventyHOnePrefillBstar",
                  "GpuRFourDvfsClockMin"):
        assert f"\\{macro}" in tex
    for name in ("interconnect", "package", "precision", "large_model",
                 "dvfs", "links", "map"):
        path = ROOT / f"paper/generated_gpu_energy_r4_{name}_table.tex"
        assert path.exists()
        assert path.read_text(encoding="utf-8").count("\\\\") >= 4
    pkg = (ROOT / "paper/generated_gpu_energy_r4_package_table.tex").read_text(encoding="utf-8")
    assert "Dual-package" in pkg and "Host pinned sync" in pkg
    prec = (ROOT / "paper/generated_gpu_energy_r4_precision_table.tex").read_text(encoding="utf-8")
    assert "int8" in prec and "fp16" in prec
    mp = (ROOT / "paper/generated_gpu_energy_r4_map_table.tex").read_text(encoding="utf-8")
    assert "70 & H100 80 GB" in mp
