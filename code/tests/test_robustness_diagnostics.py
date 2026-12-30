import json
import sys
from pathlib import Path

import pytest
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import robustness_diagnostics as rd  # noqa: E402


def test_clopper_pearson_edges():
    lo, hi = rd.clopper_pearson(15, 15)
    assert lo == pytest.approx(0.78198, rel=1e-3)
    assert hi == 1.0
    lo, hi = rd.clopper_pearson(0, 10)
    assert lo == 0.0
    assert hi > 0.0


def test_clopper_pearson_midpoint_contains_estimate():
    lo, hi = rd.clopper_pearson(5, 10)
    assert lo < 0.5 < hi
    assert lo == pytest.approx(1 - hi)


def test_sign_test_toy_15_of_15():
    devices = {
        "dev": [{"r_c": 0.05 * i, "t_total_s": 1.0 + i * 0.1} for i in range(1, 6)]
        + [{"r_c": 1.0, "t_total_s": 1.0}]
    }
    res = rd.sign_test_from_points(devices)
    assert res["n"] == 5 and res["successes"] == 5
    assert res["p_two_sided"] == pytest.approx(stats.binomtest(5, 5, 0.5).pvalue)
    assert res["p_one_sided_greater"] == pytest.approx(stats.binomtest(5, 5, 0.5, alternative="greater").pvalue)


def _assert_close(a, b, tol=1e-4):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _assert_close(a[k], b[k], tol)
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_close(x, y, tol)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert float(a) == pytest.approx(float(b), abs=tol)
    else:
        assert a == b


def test_committed_json_is_reproducible():
    result = json.loads(json.dumps(rd.analyse()))
    committed = json.loads(rd.DEFAULT_JSON.read_text(encoding="utf-8"))
    _assert_close(result, committed)


def test_committed_diagnostics_match_manuscript_claims():
    committed = json.loads(rd.DEFAULT_JSON.read_text(encoding="utf-8"))
    sign = committed["residency_sign_test"]
    assert sign["n"] == 15 and sign["successes"] == 15
    assert sign["p_two_sided"] == pytest.approx(6.1035e-5, rel=1e-3)
    assert sign["ci95"][1] == 1.0
    e = committed["law_error_tails"]["energy"]
    assert e["n"] == 90
    assert e["median_abs_pct"] == pytest.approx(5.8358, abs=1e-3)
    assert e["p90_abs_pct"] == pytest.approx(46.433, abs=1e-2)
    assert e["max_abs_pct"] == pytest.approx(130.99, abs=0.01)
    assert e["within_30pct_n"] == 75
    assert e["above_30pct_n"] == 15
    assert e["above_30pct_resident_decode_n"] == 15
    w = e["worst5"][0]
    assert w["phase"] == "decode" and w["policy"] == "resident"
    assert w["e_step_j"] == pytest.approx(1.82, abs=0.01)
    assert 40.0 < w["idle_share_pct"] < 55.0
    assert w["dyn_predicted_j"] > w["dyn_measured_j"] > 0
    rb = committed["law_error_tails"]["rb"]
    assert rb["n"] == 59
    assert rb["median_abs_pct"] == pytest.approx(26.328, abs=1e-2)
    assert rb["max_abs_pct"] == pytest.approx(102.41, abs=0.01)
    # bootstrap interval ordering
    for block in (e, rb):
        assert block["median_ci95"][0] <= block["median_abs_pct"] <= block["median_ci95"][1]
        assert block["p90_ci95"][0] <= block["p90_abs_pct"] <= block["p90_ci95"][1]


def test_exported_macros_and_table_match_summary():
    result = rd.analyse()
    tex = rd.DEFAULT_TEX.read_text(encoding="utf-8")
    table = rd.DEFAULT_TABLE.read_text(encoding="utf-8")
    assert tex == rd.latex_macros(result)
    assert table == rd.latex_table(result)
    assert r"\newcommand{\RdgSignSuccess}{15}" in tex
    assert r"\newcommand{\RdgSignN}{15}" in tex
    assert r"\newcommand{\RdgEnergyN}{90}" in tex
    assert r"\newcommand{\RdgRbN}{59}" in tex
    assert r"\newcommand{\RdgWorstIdleShare}{49}" in tex
    assert r"\label{tab:robustness_diagnostics}" in table
    assert table.count(r" \\") >= 8
    assert "Clopper--Pearson" in table
    assert "bootstrap" in table
