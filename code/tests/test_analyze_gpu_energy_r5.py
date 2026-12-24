import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy_r5 as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy_r5"
R4_RESULTS = CODE_ROOT / "results" / "gpu_energy_r4"


def _load():
    records = a.load_jsonl(RESULTS / "records_r5_t4.jsonl")
    info = json.loads((RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    return records, info


def _summary():
    records, info = _load()
    r4_records = a.load_jsonl(R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads((CODE_ROOT / "results" / "gpu_energy" / "summary.json").read_text(encoding="utf-8"))
    tiers = json.loads((CODE_ROOT / "results" / "hardware_context" / "hardware_tiers.json").read_text(encoding="utf-8"))
    return a.analyze(records, info, r4_recs=r4_records, r4_info=r4_info,
                     r4_summary=r4_summary, r2_summary=r2_summary, tiers=tiers), records, info


def test_probe_script_hash_matches_committed_run_info():
    _records, info = _load()
    probe = CODE_ROOT / "experiments" / "gpu_energy_r5_probe.py"
    digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    assert digest == info["script_sha256"]
    assert info["smoke_test"] is False
    assert info["protocol"] == "paper/submission/gpu_energy_r5_protocol.md"
    assert "T4" in info["device_name"]
    assert info["host_rapl_paths"] == []  # recorded honestly: no host RAPL
    assert info["cpu"]["cpu_model"]


def test_committed_summary_matches_recomputed_analysis():
    summary, records, info = _summary()
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary == committed


def test_cpu_second_architecture_measured_latency_only_when_no_rapl():
    summary, records, info = _summary()
    cpu = summary["cpu"]
    assert len(cpu["mem"]) == 8  # 4 sizes x 2 ops
    dram = next(m for m in cpu["mem"] if m["size_mib"] == 512 and m["op"] == "copy")
    assert dram["bandwidth_gbs"]["mean"] > 5.0
    assert all(i["n_windows"] == 10 for i in cpu["infer"])
    assert cpu["checks"]["H1_cpu_stream_bound"]["fraction_of_dram"] is not None
    # CPU energy is never reported: host RAPL is absent
    assert cpu["info"]["cpu_energy_measurable"] is False
    for i in cpu["infer"]:
        if i["host_rapl_j"]["n"]:
            assert i["host_rapl_j"]["mean"] is None


def test_scale_checkpoints_and_projection_error():
    summary, records, info = _summary()
    checks = summary["scale"]["checks"]
    rows = summary["scale"]["rows"]
    tags = checks["tags"]
    assert any(t.startswith("opt2p7") for t in tags)
    assert any(t.startswith("opt6p7") for t in tags)
    for tag in tags:
        t = checks[tag]
        assert t["resident_prefill_ms"] is not None
        assert t["resident_decode_ms"] is not None
        assert t["params"] >= 2.5e9
    # every valid logit check passes; record-level logit validity is reported
    valid_fracs = [r["logit_valid_frac"] for r in rows if r["policy"] == "resident"]
    assert all(v == 1.0 for v in valid_fracs)
    big = next(t for t in tags if t.startswith("opt6p7"))
    b = checks[big]
    assert b["sync_prefill_ms"] is not None and b["sync_prefill_rb"] is not None
    assert b["proj_t_comp_err_pct"] is not None
    assert b["proj_t_transfer_err_pct"] is not None
    assert b["proj_rb"] is not None


def test_gap_fill_fp16_prefill_and_decode_capacity_limited():
    summary, records, info = _summary()
    gap = summary["gap"]
    assert gap["fp16_prefill"] is not None
    assert gap["fp16_prefill"]["logit_valid_frac"] == 1.0
    assert gap["fp16_prefill"]["t_step_ms"]["mean"] > 1.0
    chk = gap["checks"]
    assert chk["H1_decode_residency"]["ratio"] > 1.0
    fvals = chk["H1_decode_residency"]["f_values"]
    assert 0.0 in fvals or 0.25 in fvals
    assert len(gap["decode"]) >= 6
    for r in gap["decode"]:
        assert r["logit_valid_frac"] == 1.0


def test_batch_and_kv_movement():
    summary, records, info = _summary()
    bchk = summary["batch"]["checks"]["H1_batch_rb"]
    assert bchk["transfer_spread_ratio"] is not None
    assert bchk["transfer_spread_ratio"] < 1.2  # T_xfer independent of batch
    rbs = [v for v in bchk["rb_by_batch"].values() if v is not None]
    assert rbs[-1] > rbs[0]
    assert bchk["crossing_batch"] is not None
    for r in summary["batch"]["rows"]:
        assert r["logit_valid_frac"] == 1.0
    kchk = summary["kv"]["checks"]
    assert kchk["kv_growth_resident"]["t_ratio"] > 1.0
    assert kchk["kv_growth_resident"]["kv_bytes_last"] > 0
    for r in summary["kv"]["rows"]:
        assert r["logit_valid_frac"] == 1.0


def test_idle_floor_and_crossover_law():
    summary, records, info = _summary()
    idle = summary["idle"]["checks"]
    assert idle["p_idle_mean_w"] > 10.0
    assert len(idle["p_idle_by_board_w"]) == 2
    c = summary["crossover"]["checks"]
    d = c["dual_vs_resident"]
    assert d["phi_dyn_over_idle"] > 0
    assert d["gamma_dyn2_over_dyn1"] > 0
    assert d["measured_speedup"] > 1.0
    assert d["crossover_speedup_s_star"] is not None
    # the law predicts the energy ratio without the measured dual dynamic energy
    assert d["pred_err_pct"] is not None
    assert d["accounting_err_pct"] is not None
    assert abs(d["accounting_err_pct"]) < 1e-6


def test_energy_bandwidth_boundary_is_labelled():
    summary, records, info = _summary()
    b = summary["boundary"]
    bases = {r["basis"] for r in b["rows"]}
    assert any("measured" in x for x in bases)
    assert "literature" in bases
    assert any("datasheet" in x for x in bases)
    chk = b["checks"]["Y5_H1_host_vs_hbm2"]
    assert chk["ratio_inc"] > 10.0
    assert chk["hbm2_14gb_j"] > 0
    for r in b["rows"]:
        if r["basis"] == "literature":
            assert r["energy_lit_lo"] is not None


def test_latex_tables_and_macros_present():
    tex = (ROOT / "paper/generated_gpu_energy_r5.tex").read_text(encoding="utf-8")
    for macro in ("GpuRFiveCpuDramBw", "GpuRFiveSixSevenPrefillTokMs",
                  "GpuRFiveGapFpSixPrefillMs", "GpuRFiveBatchRbEight",
                  "GpuRFiveKvResRatio", "GpuRFiveIdleW", "GpuRFiveCrossSStar",
                  "GpuRFiveBoundHbmPj"):
        assert f"\\{macro}" in tex
    for name in ("cpu", "scale", "gap", "batch", "kv", "crossover", "boundary"):
        path = ROOT / f"paper/generated_gpu_energy_r5_{name}_table.tex"
        assert path.exists()
        assert path.read_text(encoding="utf-8").count("\\\\") >= 2
    bnd = (ROOT / "paper/generated_gpu_energy_r5_boundary_table.tex").read_text(encoding="utf-8")
    assert "measured" in bnd and "literature" in bnd and "HBM2" in bnd
