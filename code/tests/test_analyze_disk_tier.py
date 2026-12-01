import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import analyze_disk_tier as a  # noqa: E402


def rec(policy, batch, k, total, tc=1.0, tx=1.0):
    return {"source": "measured", "policy": policy, "batch": batch, "pinned_blocks": k,
            "T_total_s": total, "T_comp_s": tc, "T_transfer_s": tx, "R_C": 0.1 * k}


def test_predictions_sync_and_overlap():
    assert a.predictions(rec("sync", 1, 0, 2))["framework"] == 2.0
    assert a.predictions(rec("overlap", 1, 0, 1, tc=1, tx=3))["framework"] == 3.0


def test_e2_floor_flags_violations():
    rows = [rec("sync", 1, 0, 0.1)] * 3 + [rec("sync", 1, 0, 2.0)]
    assert a.e2_floor(rows)["passed"] is False


def test_e1_requires_strict_decrease():
    rows = [rec(p, 1, k, 10 - k) for p in ("sync", "overlap") for k in (0, 1, 2)]
    assert a.e1_direction(rows)["series_monotone"] == 2


def test_non_measured_rejected(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text('{"source": "simulated"}\n')
    with pytest.raises(ValueError):
        a.load(f)
