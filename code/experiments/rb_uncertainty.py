#!/usr/bin/env python3
"""Within-session bootstrap uncertainty of the overlap ratio R_B at cell level.

The two-tier decoding experiment stores ten measured runs per cell (five
synchronous and five overlapped). This script asks how well the categorical
overlap label (theta_B = 1, derived) is determined by that finite sample: it
resamples the ten runs of each (batch, pinned-blocks) cell with replacement,
recomputes the cell-mean R_B exactly as the pre-registered analysis E4 does
(mean of T_comp/T_transfer over the sync and overlap runs), and reports the
95% percentile bootstrap interval. A cell is flagged as boundary-uncertain
when R_C >= theta_C (so the overlap test applies) and the interval contains 1.

No measurement is performed and no new data are added: every value comes from
``code/results/disk_tier/records.jsonl`` and ``records_run2.jsonl``.

Outputs:
    code/results/disk_tier/rb_uncertainty.json
    paper/generated_rb_uncertainty.tex      (LaTeX macros)

Usage:
    python code/experiments/rb_uncertainty.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
DEFAULT_RECORDS = (
    CODE_ROOT / "results" / "disk_tier" / "records.jsonl",
    CODE_ROOT / "results" / "disk_tier" / "records_run2.jsonl",
)
DEFAULT_JSON = CODE_ROOT / "results" / "disk_tier" / "rb_uncertainty.json"
DEFAULT_TEX = REPO_ROOT / "paper" / "generated_rb_uncertainty.tex"

SEED = 20261201
RESAMPLES = 10000
THETA_C = 0.50
THETA_B = 1.00


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("source") != "measured":
            raise ValueError(f"non-measured record ({record.get('source')!r}) refused as evidence")
        rows.append(record)
    return rows


def cell_groups(rows: list[dict]) -> dict[tuple[int, int], list[dict]]:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in rows:
        if r["policy"] in ("sync", "overlap"):
            grouped[(r["batch"], r["pinned_blocks"])].append(r)
    return dict(grouped)


def cell_summary(key: tuple[int, int], runs: list[dict],
                 seed: int = SEED, resamples: int = RESAMPLES) -> dict:
    batch, pinned = key
    r_c = float(np.mean([r["R_C"] for r in runs]))
    ratios = np.array([r["T_comp_s"] / r["T_transfer_s"] for r in runs], dtype=float)
    r_b = float(ratios.mean())
    rng = np.random.default_rng(seed + batch * 100 + pinned)
    boots = rng.choice(ratios, size=(resamples, ratios.size), replace=True).mean(axis=1)
    lo, hi = (float(x) for x in np.quantile(boots, [0.025, 0.975]))
    overlap_applies = r_c >= THETA_C
    crosses = bool(overlap_applies and lo < THETA_B < hi)
    label = ("capacity-limited" if r_c < THETA_C else
             ("I/O-limited" if r_b < THETA_B else "coordination-dominated"))
    return {
        "batch": batch, "pinned_blocks": pinned, "n_runs": len(runs),
        "R_C": r_c, "R_B": r_b, "R_B_ci95": [lo, hi],
        "overlap_test_applies": bool(overlap_applies),
        "ci_crosses_theta_B": crosses,
        "label": label,
    }


def analyse(record_paths: tuple[Path, ...]) -> dict:
    sessions = {}
    for index, path in enumerate(record_paths, start=1):
        rows = load(path)
        cells = [cell_summary(key, runs)
                 for key, runs in sorted(cell_groups(rows).items())]
        crossing = [{"batch": c["batch"], "pinned_blocks": c["pinned_blocks"],
                     "R_B": c["R_B"], "R_B_ci95": c["R_B_ci95"]}
                    for c in cells if c["ci_crosses_theta_B"]]
        near_theta_c = [{"batch": c["batch"], "pinned_blocks": c["pinned_blocks"],
                         "R_C": c["R_C"]}
                        for c in cells if abs(c["R_C"] - THETA_C) <= 0.1 * THETA_C]
        sessions[f"session_{index}"] = {
            "n_records": len(rows),
            "cells": len(cells),
            "runs_per_cell": sorted({c["n_runs"] for c in cells}),
            "cells_crossing_theta_b": len(crossing),
            "crossing_cells": crossing,
            "labels_stable_fraction": (len(cells) - len(crossing)) / len(cells),
            "cells_within_10pct_of_theta_c": len(near_theta_c),
            "near_theta_c_cells": near_theta_c,
            "per_cell": cells,
        }
    return {
        "source_records": [str(p.relative_to(REPO_ROOT)) for p in record_paths],
        "theta_c": THETA_C, "theta_b": THETA_B,
        "resamples": RESAMPLES, "seed_note": "seed = 20261201 + batch*100 + pinned_blocks",
        "sessions": sessions,
    }


def latex_macros(result: dict) -> str:
    one = result["sessions"]["session_1"]
    two = result["sessions"]["session_2"]
    cells = sorted({one["cells"], two["cells"]})
    if len(cells) != 1:
        raise SystemExit("sessions disagree on the number of cells; refusing to export")
    macros = {
        "RbUncCells": str(cells[0]),
        "RbUncCrossOne": str(one["cells_crossing_theta_b"]),
        "RbUncCrossTwo": str(two["cells_crossing_theta_b"]),
        "RbUncStableOne": str(round(one["labels_stable_fraction"] * one["cells"])),
        "RbUncStableTwo": str(round(two["labels_stable_fraction"] * two["cells"])),
        "RbUncNearThetaC": str(one["cells_within_10pct_of_theta_c"]),
    }
    lines = ["% Generated by code/experiments/rb_uncertainty.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    # Detail for the session-1 crossing cell (if any).
    if one["crossing_cells"]:
        c = one["crossing_cells"][0]
        lines += [
            "\\newcommand{\\RbUncOneBatch}{%d}" % c["batch"],
            "\\newcommand{\\RbUncOnePinned}{%d}" % c["pinned_blocks"],
            "\\newcommand{\\RbUncOneR}{%.2f}" % c["R_B"],
            "\\newcommand{\\RbUncOneLo}{%.2f}" % c["R_B_ci95"][0],
            "\\newcommand{\\RbUncOneHi}{%.2f}" % c["R_B_ci95"][1],
        ]
    if two["crossing_cells"]:
        c = two["crossing_cells"][0]
        lines += [
            "\\newcommand{\\RbUncTwoBatch}{%d}" % c["batch"],
            "\\newcommand{\\RbUncTwoPinned}{%d}" % c["pinned_blocks"],
            "\\newcommand{\\RbUncTwoR}{%.2f}" % c["R_B"],
            "\\newcommand{\\RbUncTwoLo}{%.2f}" % c["R_B_ci95"][0],
            "\\newcommand{\\RbUncTwoHi}{%.2f}" % c["R_B_ci95"][1],
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, nargs="+", default=list(DEFAULT_RECORDS))
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    args = parser.parse_args()
    result = analyse(tuple(args.records))
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.tex.write_text(latex_macros(result), encoding="utf-8")
    for name, s in result["sessions"].items():
        print(f"{name}: cells={s['cells']} crossing_theta_B={s['cells_crossing_theta_b']} "
              f"stable={s['labels_stable_fraction']:.3f} near_theta_C={s['cells_within_10pct_of_theta_c']}")
        for c in s["crossing_cells"]:
            print(f"   crossing cell batch={c['batch']} pinned={c['pinned_blocks']} "
                  f"R_B={c['R_B']:.3f} CI=[{c['R_B_ci95'][0]:.3f}, {c['R_B_ci95'][1]:.3f}]")
    print(f"wrote {args.json}")
    print(f"wrote {args.tex}")


if __name__ == "__main__":
    main()
