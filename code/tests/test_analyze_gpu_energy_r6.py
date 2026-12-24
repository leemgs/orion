import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy_r6 as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy_r6"
R5_RESULTS = CODE_ROOT / "results" / "gpu_energy_r5"
R4_RESULTS = CODE_ROOT / "results" / "gpu_energy_r4"
PAPER = ROOT / "paper"


def _load():
    """The corrected session (r6b_t4; cache path fixed)."""
    records = a.load_jsonl(RESULTS / "records_r6b_t4.jsonl")
    info = json.loads((RESULTS / "run_info_r6b_t4.json").read_text(encoding="utf-8"))
    return records, info


def test_uncached_first_session_is_archived_and_labelled():
    """Round-6 audit: the first session's decode ran without a KV cache."""
    info = json.loads((RESULTS / "run_info_r6_t4.json").read_text(encoding="utf-8"))
    assert info["session"] == "r6_t4"
    recs = a.load_jsonl(RESULTS / "records_r6_t4.jsonl")
    assert len(recs) == info["n_records"]
    # the first session's script hash differs from the corrected probe
    probe = CODE_ROOT / "experiments" / "gpu_energy_r6_probe.py"
    assert info["script_sha256"] != hashlib.sha256(probe.read_bytes()).hexdigest()


def _summary():
    records, info = _load()
    r5_records = a.load_jsonl(R5_RESULTS / "records_r5_t4.jsonl")
    r5_info = json.loads((R5_RESULTS / "run_info_r5_t4.json").read_text(encoding="utf-8"))
    r5_summary = json.loads((R5_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r4_records = a.load_jsonl(R4_RESULTS / "records_r4_t4.jsonl")
    r4_info = json.loads((R4_RESULTS / "run_info_r4_t4.json").read_text(encoding="utf-8"))
    r4_summary = json.loads((R4_RESULTS / "summary.json").read_text(encoding="utf-8"))
    r2_summary = json.loads((CODE_ROOT / "results" / "gpu_energy" / "summary.json").read_text(encoding="utf-8"))
    tiers = json.loads((CODE_ROOT / "results" / "hardware_context" / "hardware_tiers.json").read_text(encoding="utf-8"))
    summary, _points = a.analyze(records, info, r5_records, r5_info, r4_records, r4_info,
                                  r4_summary, r5_summary, r2_summary, tiers)
    return summary, records, info


def test_probe_script_hash_matches_committed_run_info():
    _records, info = _load()
    probe = CODE_ROOT / "experiments" / "gpu_energy_r6_probe.py"
    digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    assert digest == info["script_sha256"]
    assert info["smoke_test"] is False
    assert info["protocol"].startswith("paper/submission/gpu_energy_r6_protocol.md")
    assert "T4" in info["device_name"]


def test_committed_summary_matches_recomputed_analysis():
    summary, records, info = _summary()
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    # JSON round-trip normalises tuples / numpy floats / float dict keys; a
    # relative rounding at 7 significant digits keeps the comparison robust to
    # last-bit differences of the linear-algebra library across platforms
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
    rt = norm(json.loads(json.dumps(summary, default=float)))
    rt["provenance"].pop("first_uncached_session", None)
    committed = norm(committed)
    committed["provenance"].pop("first_uncached_session", None)
    assert rt == committed


def test_z2_batched_kv_grid_measured_with_valid_logits():
    summary, records, info = _summary()
    z2 = summary["z2"]
    res = [r for r in z2["rows"] if r["policy"] == "resident"]
    syn = [r for r in z2["rows"] if r["policy"] == "sync_pinned"]
    assert len(res) >= 8 and len(syn) >= 8
    assert z2["checks"]["logit_valid_frac"] == 1.0
    # the KV cache was actually consumed: the recorded cache length after the
    # reference decode is the prompt length plus the decode steps
    pts = [p for p in info["z2"]["points"] if p.get("ok")]
    assert pts and all(p.get("cache_kind") == "layers" for p in pts)
    assert all(p.get("restore_check_max_abs_diff") == 0.0 for p in pts)
    assert all(p.get("cache_len_after_restore") == p["seq_len"] for p in pts)
    # with the cache consumed the achieved rate must respect the device limit
    assert z2["checks"]["achieved_gbs_max_kv_point"] < 320.0
    assert z2["transition_tokens"] is not None
    assert z2["checks"]["max_kv_over_weight"] is not None
    assert z2["checks"]["max_kv_over_weight"] > 1.0
    # the measured step time is finite and the sync policy stays below R_B=1
    assert z2["checks"]["max_t_step_resident_ms"] > 0
    assert z2["checks"]["rb_sync_max"] is not None
    # no measured point may claim a per-step rate above the device streaming
    # bandwidth unless the cache was not read (sanity on the corrected path)
    assert z2["checks"].get("achieved_gbs_max_kv_point") is not None


def test_z3a_second_model_family_measured():
    summary, records, info = _summary()
    z3a = summary["z3a"]
    mi = next(iter(z3a["model_info"].values()))
    assert mi["loaded"] is True
    assert "qwen" in (mi["model_id"] or "").lower()
    assert mi["n_kv_heads"] is not None and mi["n_kv_heads"] < mi["n_heads"]  # GQA
    checks = z3a["checks"]
    assert checks["prefill_tflops"] is not None
    assert 0.1 < checks["prefill_efficiency_kappa"] < 0.45
    assert checks["residency_direction_prefill"] is True
    assert checks["logit_valid_frac_min"] == 1.0
    assert checks["transfer_err_pct"]["prefill"] is not None


def test_z3b_repeat_session_and_idle():
    summary, records, info = _summary()
    z3b = summary["z3b"]
    assert z3b["idle"]["mean_w"] is not None
    assert z3b["idle"]["r5_idle_w"] is not None
    assert len(z3b["pairs"]) >= 10
    assert z3b["checks"]["logit_valid_frac_min"] == 1.0
    assert z3b["checks"]["t_step_max_spread_pct"] is not None
    cr6 = summary["crossover_r6"]["checks"]["dual_vs_resident"]
    assert cr6["crossover_speedup_s_star"] is not None
    assert cr6["pred_err_pct"] is not None


def test_z3c_round5_decode_blocks_re_measured_with_cache():
    summary, records, info = _summary()
    z3c = summary["z3c"]
    kv = z3c["checks"]
    assert kv.get("resident_ratio") is not None and kv.get("sync_pinned_ratio") is not None
    gd = z3c["gap_decode"]
    assert gd["n"] >= 60 and gd["logit_valid_frac"] == 1.0
    assert gd["rb_max"] is not None and gd["rb_max"] < 1.0  # decode is I/O-limited
    assert summary["excluded_uncached_decode"]["r5_decode_records"] > 0


def test_z1_design_law_and_boundary():
    summary, records, info = _summary()
    law = summary["z1"]
    assert law["fitted_all"]["a_dtype_flops"]["fp16"] > 8e12
    assert law["fitted_all"]["a_dtype_flops"]["fp32"] > 1e12
    assert law["energy_fit"]["e_flop_fp16_pj"] > 0
    assert law["energy_fit"]["e_mem_pj_per_bit"] > 0
    assert law["energy_lomo"]["median_abs_pct"] < 25.0
    assert law["tcomp_prefill_lomo"]["median_abs_pct"] < 20.0
    assert law["offload_boundary"]["n"] >= 30
    assert law["offload_boundary"]["agree_pct"] >= 90.0
    # the Qwen points are inside the LOMO held-out evaluation
    assert law["tcomp_lomo"]["n"] >= 60


def test_generated_outputs_exist_and_are_consistent():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    tex = (PAPER / "generated_gpu_energy_r6.tex").read_text(encoding="utf-8")
    assert "\\newcommand{\\GpuRSixLawAddMedPct}" in tex
    assert "\\newcommand{\\GpuRSixKvTransitionTokens}" in tex
    assert "\\newcommand{\\GpuRSixQwenKappa}" in tex
    assert "\\newcommand{\\GpuRSixRepIdleW}" in tex
    for name in ("generated_gpu_energy_r6_law_table.tex",
                 "generated_gpu_energy_r6_boundary_table.tex",
                 "generated_gpu_energy_r6_kv_batch_table.tex",
                 "generated_gpu_energy_r6_family_table.tex",
                 "generated_gpu_energy_r6_repeat_table.tex"):
        p = PAPER / name
        assert p.exists() and "\\begin{table}" in p.read_text(encoding="utf-8")
    assert (PAPER / "figures" / "orion_design_law.png").exists()
    assert summary["z1"]["offload_boundary"]["agree_pct"] >= 90.0
