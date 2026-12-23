import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import rb_uncertainty as r  # noqa: E402


def make_run(policy, batch, pinned, r_c, ratio):
    return {"source": "measured", "policy": policy, "batch": batch,
            "pinned_blocks": pinned, "R_C": r_c,
            "T_comp_s": ratio * 0.1, "T_transfer_s": 0.1}


def test_cell_summary_flags_ci_crossing_unity():
    vals = [0.98, 1.02, 0.99, 1.01, 0.98, 1.00, 0.99, 1.02, 0.98, 1.00]
    runs = [make_run("sync", 128, 12, 0.745, v) for v in vals[:5]]
    runs += [make_run("overlap", 128, 12, 0.745, v) for v in vals[5:]]
    cell = r.cell_summary((128, 12), runs)
    assert cell["overlap_test_applies"] is True
    assert cell["ci_crosses_theta_B"] is True
    assert cell["label"] == "I/O-limited"


def test_cell_summary_capacity_cell_never_flags_overlap_boundary():
    runs = [make_run("sync", 1, 0, 0.15, 1.0) for _ in range(5)]
    runs += [make_run("overlap", 1, 0, 0.15, 1.0) for _ in range(5)]
    cell = r.cell_summary((1, 0), runs)
    assert cell["overlap_test_applies"] is False
    assert cell["ci_crosses_theta_B"] is False
    assert cell["label"] == "capacity-limited"


def test_non_measured_records_are_refused(tmp_path):
    p = tmp_path / "r.jsonl"
    record = make_run("sync", 1, 0, 0.2, 0.5)
    record["source"] = "simulated"
    p.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        r.load(p)


def test_committed_json_is_reproducible():
    result = r.analyse(r.DEFAULT_RECORDS)
    committed = json.loads(r.DEFAULT_JSON.read_text(encoding="utf-8"))
    assert result == committed
    assert result["sessions"]["session_1"]["cells"] == 16
    assert result["sessions"]["session_2"]["cells"] == 16
    assert result["sessions"]["session_1"]["cells_crossing_theta_b"] == 1
    assert result["sessions"]["session_2"]["cells_crossing_theta_b"] == 0


def test_exported_macros_match_the_summary():
    result = r.analyse(r.DEFAULT_RECORDS)
    tex = r.DEFAULT_TEX.read_text(encoding="utf-8")
    assert tex == r.latex_macros(result)
    assert r"\newcommand{\RbUncCells}{16}" in tex
    assert r"\newcommand{\RbUncCrossOne}{1}" in tex
    assert r"\newcommand{\RbUncCrossTwo}{0}" in tex
    assert r"\newcommand{\RbUncStableOne}{15}" in tex
    assert r"\newcommand{\RbUncStableTwo}{16}" in tex
