import hashlib
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy_r3 as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy_r3"


def _load():
    records = a.load_jsonl(RESULTS / "records_r3_t4.jsonl")
    info = json.loads((RESULTS / "run_info_r3_t4.json").read_text(encoding="utf-8"))
    return records, info


def test_probe_script_hash_matches_committed_run_info():
    _records, info = _load()
    probe = CODE_ROOT / "experiments" / "gpu_energy_r3_probe.py"
    digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    assert digest == info["script_sha256"]
    assert info["smoke_test"] is False
    assert info["protocol"] == "paper/submission/gpu_energy_r3_protocol.md"


def test_committed_summary_matches_recomputed_analysis():
    records, info = _load()
    summary = a.analyze_r3(records, info)
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary == committed


def test_real_checkpoint_logits_and_floor():
    records, info = _load()
    summary = a.analyze_r3(records, info)
    m1 = summary["m1_realmodel"]
    # 12 (M1-A) + 1 resident + 18 (M1-B) + 1 accelerate reference
    assert len(m1) >= 30
    assert all(r["logit_valid_all"] for r in m1)
    assert max(r["logit_max_abs_diff_overall"] for r in m1) <= 1e-3
    assert summary["provenance"]["model"]["model_id"] == "facebook/opt-350m"
    assert summary["provenance"]["model"]["n_layers"] == 24
    h4 = summary["checks"]["M1_H4_floor"]
    assert h4["n_points"] >= 20
    assert h4["n_holds_dram_hi_floor"] + h4["n_below_floor"] == h4["n_points"]
    sync_rows = [r for r in h4["rows"]
                 if r["policy"] in ("sync_pageable", "sync_pinned")]
    assert sync_rows and all(r["holds"] for r in sync_rows)
    # points below the floor are overlapped configurations only
    below = [r for r in h4["rows"] if not r["holds"]]
    assert all(r["policy"] == "overlap_pinned" for r in below)
    h1 = summary["checks"]["M1_H1_residency"]
    assert h1["sync_pageable"]["direction_holds"]
    assert h1["sync_pinned"]["direction_holds"]
    # the overlapped policy matches the resident reference at L=512 (0.98x),
    # which is recorded as a non-strict direction rather than hidden
    assert h1["overlap_pinned"]["direction_holds"] is False
    assert 0.95 < h1["overlap_pinned"]["ratio"] < 1.05


def test_second_architecture_unavailable_is_recorded_honestly():
    records, info = _load()
    summary = a.analyze_r3(records, info)
    assert summary["checks"]["coordinate_transfer"]["hbm2_p100"]["available"] is False
    assert "retired" in summary["checks"]["coordinate_transfer"]["hbm2_p100"]["reason"]
    assert all("T4" in r["device"] for r in records if r.get("device"))
    rapl = summary["provenance"]["rapl"]
    assert rapl["available"] is False
    assert "no intel-rapl" in rapl["error"]


def test_latex_tables_and_macros_present():
    tex = (ROOT / "paper/generated_gpu_energy_r3.tex").read_text(encoding="utf-8")
    for macro in ("GpuRThreeRealResidentMs", "GpuRThreeRealRcZeroSyncJ",
                  "GpuRThreeTrapzMedianPct", "GpuRThreePcieCorr",
                  "GpuRThreeConcFiveOneTwoPj"):
        assert f"\\{macro}" in tex
    model_table = (ROOT / "paper/generated_gpu_energy_r3_model_table.tex").read_text(encoding="utf-8")
    assert model_table.count("\\\\") >= 30
    assert "accelerate auto" in model_table
    transfer = (ROOT / "paper/generated_gpu_energy_r3_transfer_table.tex").read_text(encoding="utf-8")
    assert "HBM2" in transfer and "OPT-350M" in transfer
    device = (ROOT / "paper/generated_gpu_energy_r3_device_table.tex").read_text(encoding="utf-8")
    assert "Concurrent" in device and "float16" in device
