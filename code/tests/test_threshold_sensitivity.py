import re
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import threshold_sensitivity as t  # noqa: E402


def record(policy, batch, pinned, r_c, r_b, source="measured"):
    return {"source": source, "policy": policy, "batch": batch,
            "pinned_blocks": pinned, "R_C": r_c, "R_B": r_b}


def write(path, rows):
    path.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n",
                    encoding="utf-8")
    return path


def test_cell_medians_ignore_non_measured_and_resident(tmp_path):
    rows = [record("sync", 1, 0, 0.2, 0.5), record("overlap", 1, 0, 0.4, 0.5),
            record("resident", 1, 24, 1.0, None),
            record("sync", 1, 0, 0.9, 0.9, source="simulated")]
    cells = t.cell_ratios(write(tmp_path / "r.jsonl", rows))
    assert list(cells) == [(1, 0)]
    assert cells[(1, 0)] == pytest.approx((0.3, 0.5))


def test_label_counts_and_changes():
    cells = {(1, 0): (0.45, 0.2), (1, 1): (0.70, 0.2), (1, 2): (0.70, 2.0)}
    summary = t.session_summary(cells)
    assert summary["cells"] == 3
    assert summary["by_theta"]["0.50"]["n_changed_vs_0.50"] == 0
    # 0.45 is capacity-limited at theta 0.5 but I/O-limited at theta 0.4
    assert summary["by_theta"]["0.40"]["n_changed_vs_0.50"] == 1
    assert summary["by_theta"]["0.40"]["transitions"] == [
        "capacity-limited -> I/O-limited"]
    for theta, entry in summary["by_theta"].items():
        assert sum(entry["counts"].values()) == 3, theta


def test_committed_summary_is_reproducible():
    """The committed JSON must equal a fresh run over the committed records."""
    result = t.analyse(t.DEFAULT_RECORDS)
    committed = __import__("json").loads(t.DEFAULT_JSON.read_text(encoding="utf-8"))
    assert result == committed
    for session in result["sessions"].values():
        assert session["cells"] == 16


def test_exported_macros_match_the_summary():
    """The LaTeX macros must carry the numbers the JSON holds (no drift)."""
    result = t.analyse(t.DEFAULT_RECORDS)
    tex = (t.REPO_ROOT / "paper" / "generated_threshold_sensitivity.tex").read_text(
        encoding="utf-8")
    one = result["sessions"]["session_1"]["by_theta"]
    two = result["sessions"]["session_2"]["by_theta"]
    assert r"\newcommand{\SensCells}{16}" in tex
    assert (r"\newcommand{\SensChangedLowOne}{%d}"
            % one["0.40"]["n_changed_vs_0.50"]) in tex
    assert (r"\newcommand{\SensChangedHighTwo}{%d}"
            % two["0.60"]["n_changed_vs_0.50"]) in tex
    for theta, entry in one.items():
        row = (rf"^{theta} & {entry['counts']['CAPACITY_LIMITED']} & "
               rf"{entry['counts']['IO_LIMITED']} & "
               rf"{entry['counts']['COORDINATION_DOMINATED']} & "
               rf"{entry['n_changed_vs_0.50']} & ")
        assert re.search(row, tex, flags=re.MULTILINE), theta
