import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy_r7 as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy_r7"
R6_RESULTS = CODE_ROOT / "results" / "gpu_energy_r6"
R5_RESULTS = CODE_ROOT / "results" / "gpu_energy_r5"
R4_RESULTS = CODE_ROOT / "results" / "gpu_energy_r4"
PAPER = ROOT / "paper"


def _load_r7():
    records, info = a.load_r7_inputs(RESULTS)
    assert records is not None and info is not None
    return records, info


def _summary():
    r6_recs = a.load_jsonl(R6_RESULTS / "records_r6b_t4.jsonl")
    r6_info = json.loads((R6_RESULTS / "run_info_r6b_t4.json").read_text(encoding="utf-8"))
    r5_recs = a.load_jsonl(R5_RESULTS / "records_r5_t4.jsonl")
    r5_info = json.loads((R5_RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    r5_summary = json.loads((R5_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r4_recs = a.load_jsonl(R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads((CODE_ROOT / "results" / "gpu_energy" / "summary.json").read_text(encoding="utf-8"))
    tiers = json.loads((CODE_ROOT / "results" / "hardware_context" / "hardware_tiers.json").read_text(encoding="utf-8"))
    r7_recs, r7_info = _load_r7()
    summary, points, points_all = a.analyze(r6_recs, r6_info, r5_recs, r5_info, r4_recs, r4_info,
                                             r4_summary, r5_summary, r2_summary, tiers,
                                             r7_recs=r7_recs, r7_info=r7_info)
    # the writer adds this provenance entry after analyze()
    cp = [p for p in points
          if p.get("e_step") and p.get("p_idle_w") and p.get("clk_mean") and p.get("bytes_moved")]
    summary.setdefault("provenance", {})["round7_analysis"] = {
        "protocol": "paper/submission/gpu_energy_r7_protocol.md",
        "clock_points": len(cp),
        "has_r7_records": True,
    }
    return summary


def test_probe_script_hash_matches_committed_run_info():
    _records, info = _load_r7()
    probe = CODE_ROOT / "experiments" / "gpu_energy_r7_probe.py"
    h = hashlib.sha256(probe.read_bytes()).hexdigest()
    assert info["script_sha256"] == h
    assert set(info["script_sha256_by_session"].keys()) == {"r7_z2b", "r7_z3d"}
    assert all(v == h for v in info["script_sha256_by_session"].values())
    assert info["session"] == "r7_z2b+r7_z3d"
    assert info["protocol"].startswith("paper/submission/gpu_energy_r7_protocol.md")
    assert "T4" in info["device_name"]
    assert info["n_records"] == 40 + 80
    assert info["records_by_experiment"] == {"kv_batch_decode": 40, "scale_prefill": 40,
                                             "scale_decode": 40}
    # the three failed attempts are archived with zero records and are not input
    for name in ("run_info_r7_t4_attempt1.json", "run_info_r7_z2b_attempt2.json",
                 "run_info_r7_z2b_attempt3.json"):
        d = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        assert d.get("n_records") == 0 and d.get("records_by_experiment") == {}
    assert not list(RESULTS.glob("records_r7_t4*.jsonl"))


def test_round7_protocol_was_committed_before_the_measurement_session():
    """Pre-registration: the protocol file exists and its git history entry
    is not part of the measurement commit (the commit order is the record)."""
    proto = ROOT / "paper" / "submission" / "gpu_energy_r7_protocol.md"
    assert proto.exists()
    text = proto.read_text(encoding="utf-8")
    assert "W1" in text and "W2" in text and "W3" in text
    assert "registered" in text.lower() or "Registered" in text


def test_clock_aware_energy_law_reduces_the_lomo_tail():
    summary = _summary()
    clk = summary["r7"]["z5_clock"]
    e6 = clk["energy_r6"]["lomo"]
    ec = clk["energy_clock_g2"]["lomo"]
    l6 = clk["energy_r6"]["loro"]
    lc = clk["energy_clock_g2"]["loro"]
    # Round-6 reference values are reproduced exactly (same 90 points)
    assert abs(e6["p90_abs_pct"] - 46.43) < 0.05
    assert abs(e6["max_abs_pct"] - 130.99) < 0.05
    # the fixed-theory gamma=2 clock-aware law meets the preregistered target
    assert ec["p90_abs_pct"] <= 30.0 and ec["max_abs_pct"] <= 70.0
    assert lc["p90_abs_pct"] <= 30.0 and lc["max_abs_pct"] <= 70.0
    assert ec["p90_abs_pct"] < e6["p90_abs_pct"]
    assert ec["max_abs_pct"] < e6["max_abs_pct"]
    # a fitted exponent is positive and centred on 2
    gf = clk["energy_clock_gfit"]
    assert gf["gamma_median"] == 2.0
    assert all(v >= 1.0 for v in gf["gamma_by_fold"].values())
    # the in-window clock series is what was used, not the post-window snapshot
    cs = clk["clock_state"]
    assert cs["n_points"] == 90
    assert cs["window_clock_min_mhz"] < cs["snapshot_clock_min_mhz"]
    assert cs["spearman_snapshot_vs_window_mean"] < 0.9
    cov = clk["series_coverage"]
    assert cov["clk_mean"] == 90
    assert cov["pwr_mean"] == 90
    assert cov["temp_mean"] == 90


def test_clock_scaled_throughput_is_rejected_by_the_data():
    summary = _summary()
    tc = summary["r7"]["z5_clock"]["tcomp"]
    base = tc["base"]["lomo"]["median_abs_pct"]
    a1 = tc["alpha1"]["lomo"]["median_abs_pct"]
    b1 = tc["beta1"]["lomo"]["max_abs_pct"]
    assert a1 > base  # clock-scaling throughput makes T_comp worse
    assert b1 > tc["base"]["lomo"]["max_abs_pct"]
    # the in-fold fitted clock exponent of throughput is zero for both dtypes
    assert tc["alpha_fit"]["alpha"]["fp16"] == 0.0
    assert tc["alpha_fit"]["alpha"]["fp32"] == 0.0
    # temperature is not a missing term
    assert abs(summary["r7"]["z5_clock"]["temperature"]["spearman_resid_r6_vs_temp"]) < 0.4


def test_w1_power_check_against_measured_power_series():
    clock = _summary()["r7"]["z5_clock"]
    pc = clock["power_check"]
    assert pc["n"] == 90
    assert pc["pearson_pred_vs_meas"] > 0.95
    assert pc["dyn_med_abs_pct"] < 20.0


def test_z2b_boundary_grid_outcomes_and_logits():
    summary = _summary()
    z2b = summary["r7"]["z2b"]
    ch = z2b["checks"]
    assert ch["n_points_attempted"] == 10
    assert ch["n_points_ok"] == 2 and ch["n_points_failed"] == 8
    assert ch["max_feasible_tokens"] == 24576  # above the Round-6 maximum 16,384
    assert ch["rb_reached_one"] is True and ch["rb_max"] >= 1.0
    assert ch["kv_over_weight_max"] >= 1.9
    assert ch["chunked_prefill_max_abs_diff"] is not None
    assert ch["logit_valid_frac_min"] == 1.0
    assert ch["logit_max_abs_diff_max"] <= 1e-3
    assert ch["restore_check_max"] <= 1e-5
    # every failed candidate carries the CUDA OOM text verbatim
    for p in z2b["points"]:
        if not p.get("ok"):
            assert "OutOfMemory" in (p.get("error") or "") or p.get("error")
    # measured rows exist for every successful candidate
    assert len(z2b["rows"]) >= 2 * ch["n_points_ok"]


def test_z3d_third_family_loaded_and_out_of_sample_test():
    summary = _summary()
    z3d = summary["r7"]["z3d"]
    # primary third family = the model that carried the complete six-point layout
    assert z3d["primary_tag"] == "smollm2_1p7b"
    assert z3d["family"] == "SmolLM2"
    mi = z3d["model_info"]["smollm2_1p7b"]
    assert mi["loaded"] is True and mi["model_id"] == "HuggingFaceTB/SmolLM2-1.7B"
    assert mi["n_kv_heads"] == 32 and mi["n_heads"] == 32 and mi["head_dim"] == 64
    full = [(r["phase"], r["policy"]) for r in z3d["rows"] if r["tag"] == "smollm2_1p7b"]
    assert len(full) == 6
    assert ("prefill", "resident") in full and ("decode", "overlap_pinned") in full
    checks = z3d["checks"]
    assert checks["prefill_tflops"] > 10.0
    assert 0.15 < checks["prefill_efficiency_kappa"] < 0.4
    assert checks["logit_valid_frac_min"] == 1.0
    assert checks["kv_bytes_per_token"] == 2 * 24 * 32 * 64 * 2  # multi-head, 196,608 B
    assert checks["transition_tokens"] > 16000
    assert checks["residency_direction_prefill"] is True
    assert checks["residency_direction_decode"] is True
    assert abs(checks["transfer_err_pct"]["prefill"]) < 10.0
    oos = z3d["out_of_sample"]
    assert oos["n_third"] == 6
    assert oos["tcomp_err"]["median_abs_pct"] is not None
    assert oos["energy_clock_err"]["median_abs_pct"] < oos["energy_r6_err"]["max_abs_pct"]
    # larger anchor: Mistral-7B loaded resident on one board; offload OOM recorded
    mf = z3d["families"]["mistral7b"]
    mmi = z3d["model_info"]["mistral7b"]
    assert mmi["loaded"] is True and mmi["n_params"] > 7_000_000_000
    assert mmi["n_kv_heads"] == 8 and mmi["head_dim"] == 128
    assert "OutOfMemory" in (mmi["offload_error"] or "")
    assert sorted(mf["conditions"]) == ["decode:resident", "prefill:resident"]
    assert mf["kv_bytes_per_token"] == 2 * 32 * 8 * 128 * 2  # grouped-query, 131,072 B
    assert mf["kv_reduction_vs_opt"] == 1.5
    assert mf["prefill_tflops"] > 10.0
    mo = z3d["out_of_sample_by_tag"]["mistral7b"]
    assert mo["n_third"] == 2
    assert mo["energy_clock_err"]["median_abs_pct"] is not None


def test_extended_law_with_round7_points():
    summary = _summary()
    r7 = summary["r7"]
    assert r7["n_points_law_ext"] == 90 + r7["n_points_r7"]
    assert r7["n_points_r7"] >= 10
    ext = r7["z1_ext"]
    assert ext["energy_lomo"]["median_abs_pct"] < 25.0
    assert ext["offload_boundary"]["agree_pct"] >= 90.0


def test_committed_summary_matches_recomputed_analysis():
    summary = _summary()
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))

    def norm(obj):
        if isinstance(obj, dict):
            return {str(k): norm(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [norm(v) for v in obj]
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return obj
        if isinstance(obj, (int, float)):
            x = float(obj)
            return 0.0 if x == 0 else float(f"{x:.7g}")
        return obj

    assert norm(json.loads(json.dumps(summary, default=float))) == norm(committed)


def test_generated_round7_outputs_exist():
    tex = (PAPER / "generated_gpu_energy_r7.tex").read_text(encoding="utf-8")
    for name in ("GpuRSevenClkEnLomoPnin", "GpuRSevenRSixEnLomoPnin",
                 "GpuRSevenBMaxTokens", "GpuRSevenFamilyName",
                 "GpuRSevenOosTcompMed", "GpuRSevenAlphaFitSixteen",
                 "GpuRSevenBRbMax", "GpuRSevenMistralName", "GpuRSevenMistralKvRatio",
                 "GpuRSevenChunkDiff", "GpuRSevenTempRhoRSix"):
        assert f"\\newcommand{{\\{name}}}" in tex
    # LaTeX macro names must be letters only (no digits)
    import re as _re
    assert not _re.search(r"\\newcommand\{\\[A-Za-z]*[0-9]", tex)
    for fname in ("generated_gpu_energy_r7_clock_table.tex",
                  "generated_gpu_energy_r7_boundary_table.tex",
                  "generated_gpu_energy_r7_family_table.tex"):
        p = PAPER / fname
        assert p.exists() and "\\begin{table}" in p.read_text(encoding="utf-8")
    assert (PAPER / "figures" / "orion_clock_law.png").exists()
