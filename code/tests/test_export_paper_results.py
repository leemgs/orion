import json
import re
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import export_paper_results as e  # noqa: E402


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    samples = [1.0, 1.1, 0.9, 1.05, 0.95, 1.02, 0.98]
    lo, hi = e.bootstrap_mean_ci(samples)
    assert (lo, hi) == e.bootstrap_mean_ci(samples)
    assert lo < sum(samples) / len(samples) < hi


def test_full_cpu_table_matches_committed_summary():
    tex = (e.ROOT / "paper" / "generated_cpu_table.tex").read_text(encoding="utf-8")
    summary = json.loads((e.ROOT / "code/results/cpu_probe/cpu_hierarchy_summary.json")
                         .read_text())
    rows = [line for line in tex.splitlines() if " & " in line and not line.startswith("Working set")]
    assert len(rows) == len(summary["points"]) == 14
    for point, row in zip(sorted(summary["points"], key=lambda p: p["w_mib"]), rows):
        assert f"{point['lat_ns_mean']:.1f}" in row
        assert f"{point['lat_ns_sd']:.1f}" in row
        assert re.match(r"^\s*[\d.]+ &", row)


def test_accel_table_reports_fastest_point_ratio():
    tex = (e.ROOT / "paper" / "generated_accel_table.tex").read_text(encoding="utf-8")
    assert "vs fastest" in tex
    # two ratio columns x (three legacy accelerators + two Kaggle T4 sessions
    # + Round-3 Kaggle T4 synthetic row + Round-3 OPT-350M real-checkpoint row
    # + Round-4 OPT-1.3B prefill and decode rows)
    assert tex.count("$\\times$") == 18
    assert "Kaggle S1" in tex and "Kaggle S2" in tex
    assert "Kaggle R3" in tex and "OPT-350M" in tex
    assert "1.3B prefill" in tex and "1.3B decode" in tex
    assert "$\\pm$" in tex
