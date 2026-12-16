#!/usr/bin/env python3
"""Recompute the regime labels of the two-tier decoding grid under several
residency conventions theta_C.

The paper uses theta_C = 0.50 as a declared convention and states that it is a
reporting choice, not an estimated device boundary. This script makes that
statement checkable: it re-labels the operating points of the two-tier decoding
sessions from the committed records alone, at theta_C from 0.40 to 0.60, and
counts how many cells move between labels.

No measurement is performed and no value is invented: every ratio comes from
``code/results/disk_tier/records*.jsonl``. Each decoding cell (batch size x
pinned blocks) is summarised by the median R_C and median R_B over its runs,
because compute and transfer are re-measured inside every run; the label is
then assigned with the released classifier (``orion.ratios.classify_regime``),
so the manuscript, the code and this analysis share one definition.

Usage::

    python code/experiments/threshold_sensitivity.py            # print + JSON
    python code/experiments/threshold_sensitivity.py --export   # + LaTeX macros

Outputs:
    code/results/disk_tier/threshold_sensitivity.json     (machine-readable)
    paper/generated_threshold_sensitivity.tex             (--export only)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from orion.config import THETA_B  # noqa: E402
from orion.ratios import classify_regime  # noqa: E402

REPO_ROOT = CODE_ROOT.parent
DEFAULT_RECORDS = (
    CODE_ROOT / "results" / "disk_tier" / "records.jsonl",
    CODE_ROOT / "results" / "disk_tier" / "records_run2.jsonl",
)
DEFAULT_JSON = CODE_ROOT / "results" / "disk_tier" / "threshold_sensitivity.json"
DEFAULT_TEX = REPO_ROOT / "paper" / "generated_threshold_sensitivity.tex"
THETA_GRID = (0.40, 0.45, 0.50, 0.55, 0.60)
REFERENCE_THETA = 0.50
LABELS = ("CAPACITY_LIMITED", "IO_LIMITED", "COORDINATION_DOMINATED")
SHORT = {
    "CAPACITY_LIMITED": "capacity-limited",
    "IO_LIMITED": "I/O-limited",
    "COORDINATION_DOMINATED": "coordination-dominated",
}


def cell_ratios(path: Path) -> dict[tuple[int, int], tuple[float, float]]:
    """Median (R_C, R_B) per (batch, pinned blocks) cell of one session."""
    grouped: dict[tuple[int, int], list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("source") != "measured" or record.get("R_B") is None:
            continue
        grouped.setdefault((record["batch"], record["pinned_blocks"]), []).append(record)
    return {
        cell: (statistics.median(r["R_C"] for r in runs),
               statistics.median(r["R_B"] for r in runs))
        for cell, runs in grouped.items()
    }


def session_summary(cells: dict[tuple[int, int], tuple[float, float]]) -> dict:
    reference = {cell: classify_regime(rc, rb, REFERENCE_THETA).name
                 for cell, (rc, rb) in cells.items()}
    summary: dict = {"cells": len(cells), "theta_b": THETA_B, "by_theta": {}}
    for theta in THETA_GRID:
        labels = {cell: classify_regime(rc, rb, theta).name
                  for cell, (rc, rb) in cells.items()}
        counts = {name: sum(1 for v in labels.values() if v == name) for name in LABELS}
        changed = sorted(cell for cell in labels if labels[cell] != reference[cell])
        transitions = sorted({f"{SHORT[reference[c]]} -> {SHORT[labels[c]]}" for c in changed})
        summary["by_theta"][f"{theta:.2f}"] = {
            "counts": counts,
            "n_changed_vs_0.50": len(changed),
            "changed_cells": [list(c) for c in changed],
            "transitions": transitions,
        }
    assert sum(summary["by_theta"]["0.50"]["counts"].values()) == len(cells)
    return summary


def analyse(record_paths: tuple[Path, ...]) -> dict:
    sessions = {}
    for index, path in enumerate(record_paths, start=1):
        sessions[f"session_{index}"] = session_summary(cell_ratios(path))
    changed_low = {k: v["by_theta"]["0.40"]["n_changed_vs_0.50"] for k, v in sessions.items()}
    changed_high = {k: v["by_theta"]["0.60"]["n_changed_vs_0.50"] for k, v in sessions.items()}
    return {
        "source_records": [str(p.relative_to(REPO_ROOT)) for p in record_paths],
        "theta_c_grid": list(THETA_GRID),
        "theta_c_reference": REFERENCE_THETA,
        "theta_b": THETA_B,
        "sessions": sessions,
        "summary": {
            "cells_per_session": {k: v["cells"] for k, v in sessions.items()},
            "changed_at_0.40": changed_low,
            "changed_at_0.60": changed_high,
            "transitions": sorted({t for v in sessions.values()
                                   for th in ("0.40", "0.60")
                                   for t in v["by_theta"][th]["transitions"]}),
        },
    }


def latex_macros(result: dict) -> str:
    sessions = result["sessions"]
    cells = result["summary"]["cells_per_session"]
    if len(set(cells.values())) != 1:
        raise SystemExit("sessions disagree on the number of cells; refusing to export")
    n_cells = next(iter(cells.values()))
    low = sorted(result["summary"]["changed_at_0.40"].values())
    high = sorted(result["summary"]["changed_at_0.60"].values())
    rows = []
    for theta in THETA_GRID:
        key = f"{theta:.2f}"
        parts = [key.replace("0.", "0.")]
        for session in sessions.values():
            entry = session["by_theta"][key]
            parts.append(str(entry["counts"]["CAPACITY_LIMITED"]))
            parts.append(str(entry["counts"]["IO_LIMITED"]))
            parts.append(str(entry["counts"]["COORDINATION_DOMINATED"]))
            parts.append(str(entry["n_changed_vs_0.50"]))
        rows.append(" & ".join(parts) + r" \\")
    body = "\n".join(rows)
    lines = [
        "% Generated by code/experiments/threshold_sensitivity.py; do not edit.",
        r"\newcommand{\SensCells}{%d}" % n_cells,
        r"\newcommand{\SensThetaLow}{0.40}",
        r"\newcommand{\SensThetaHigh}{0.60}",
        r"\newcommand{\SensChangedLow}{%s}" % ("--".join(str(v) for v in low)
                                               if len(set(low)) > 1 else str(low[0])),
        r"\newcommand{\SensChangedHigh}{%s}" % ("--".join(str(v) for v in high)
                                                if len(set(high)) > 1 else str(high[0])),
        r"\newcommand{\SensChangedLowOne}{%d}" % low[0],
        r"\newcommand{\SensChangedLowTwo}{%d}" % low[-1],
        r"\newcommand{\SensChangedHighOne}{%d}" % high[0],
        r"\newcommand{\SensChangedHighTwo}{%d}" % high[-1],
        r"\newcommand{\SensTransitions}{%s}" % (
            "capacity-limited and I/O-limited" if result["summary"]["transitions"] and
            all("coordination" not in t for t in result["summary"]["transitions"])
            else "more than two labels"),
        r"\newcommand{\SensTableBody}{%",
        body,
        r"}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="*", type=Path,
                        help="record files (default: the two committed sessions)")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--export", action="store_true",
                        help="also write the LaTeX macros/table body")
    args = parser.parse_args()
    paths = tuple(args.records) or DEFAULT_RECORDS
    result = analyse(paths)
    args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.json.relative_to(REPO_ROOT)}")
    for name, session in result["sessions"].items():
        print(f"{name}: {session['cells']} cells")
        for theta, entry in session["by_theta"].items():
            counts = entry["counts"]
            print(f"  theta_C={theta}: capacity={counts['CAPACITY_LIMITED']} "
                  f"io={counts['IO_LIMITED']} coord={counts['COORDINATION_DOMINATED']} "
                  f"changed={entry['n_changed_vs_0.50']}")
    if args.export:
        DEFAULT_TEX.write_text(latex_macros(result), encoding="utf-8")
        print(f"wrote {DEFAULT_TEX.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
