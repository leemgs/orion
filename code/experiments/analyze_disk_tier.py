#!/usr/bin/env python3
"""Analysis of the two-tier decode experiment, exactly as fixed in
``paper/submission/disk_tier_protocol.md`` before any measurement.

Criteria E1-E5, predictions and the bootstrap settings are those of the
protocol. The script reports every criterion, pass or fail; it never decides on
acceptance and it never fabricates data. Only ``source == "measured"`` records
are admitted.

    python experiments/analyze_disk_tier.py results/disk_tier/records.jsonl \
        [results/disk_tier/records_run2.jsonl] --summary results/disk_tier/summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261201
RESAMPLES = 10000
FLOOR_TOLERANCE = 0.95
FLOOR_REQUIRED_FRACTION = 0.95
E1_MIN_SERIES = 7
E3_MAX_MARE = 0.20
E4_MIN_R = 0.8
BAND = (0.5, 2.0)
LOW_RB, HIGH_RB = 0.25, 2.0


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") != "measured":
            raise ValueError(f"non-measured record ({r.get('source')!r}) cannot be used as evidence")
        rows.append(r)
    return rows


def predictions(r: dict) -> dict:
    tc, tx = r["T_comp_s"], r["T_transfer_s"]
    return {"framework": tc + tx if r["policy"] == "sync" else max(tc, tx),
            "B0_compute_only": tc, "B1_no_overlap": tc + tx}


def bootstrap_ci(values: np.ndarray, stat=np.median, seed: int = SEED, n: int = RESAMPLES):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def e1_direction(rows: list[dict]) -> dict:
    series = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["policy"] in ("sync", "overlap"):
            series[(r["batch"], r["policy"])][r["pinned_blocks"]].append(r["T_total_s"])
    detail, ok = {}, 0
    for key, levels in sorted(series.items()):
        ks = sorted(levels)
        means = [float(np.mean(levels[k])) for k in ks]
        mono = all(means[i] > means[i + 1] for i in range(len(means) - 1))
        ok += mono
        detail[f"batch{key[0]}/{key[1]}"] = {"pinned": ks, "mean_T_s": means, "strictly_decreasing": mono}
    return {"series_total": len(series), "series_monotone": ok,
            "criterion": f">= {E1_MIN_SERIES} of 8", "passed": ok >= E1_MIN_SERIES, "detail": detail}


def e2_floor(rows: list[dict]) -> dict:
    pol = [r for r in rows if r["policy"] in ("sync", "overlap")]
    holds = [r["T_total_s"] >= FLOOR_TOLERANCE * max(r["T_comp_s"], r["T_transfer_s"]) for r in pol]
    frac = float(np.mean(holds))
    return {"records": len(pol), "fraction_satisfying_floor": frac,
            "criterion": f">= {FLOOR_REQUIRED_FRACTION:.0%} with {1 - FLOOR_TOLERANCE:.0%} tolerance",
            "passed": frac >= FLOOR_REQUIRED_FRACTION}


def e3_prediction(rows: list[dict]) -> dict:
    out = {}
    for pol in ("sync", "overlap"):
        sel = [r for r in rows if r["policy"] == pol]
        errs = {k: np.array([abs(predictions(r)[k] - r["T_total_s"]) / r["T_total_s"] for r in sel])
                for k in ("framework", "B0_compute_only", "B1_no_overlap")}
        out[pol] = {k: {"MARE": float(np.median(v)), "ci95": bootstrap_ci(v)} for k, v in errs.items()}
    fw_ok = all(out[p]["framework"]["MARE"] <= E3_MAX_MARE for p in out)
    ov = out["overlap"]
    beats = all(ov["framework"]["ci95"][1] < ov[b]["ci95"][0] for b in ("B0_compute_only", "B1_no_overlap"))
    return {"results": out, "framework_MARE_within_20pct": fw_ok,
            "framework_beats_both_baselines_for_overlap_nonoverlapping_ci": bool(beats),
            "criterion": "MARE <= 20% for both policies AND beats B0, B1 for overlap with non-overlapping CIs",
            "passed": bool(fw_ok and beats)}


def cells(rows: list[dict]) -> dict:
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["policy"] in ("sync", "overlap"):
            grouped[(r["batch"], r["pinned_blocks"])][r["policy"]].append(r)
    return grouped


def e4_speedup(rows: list[dict]) -> dict:
    per_cell = []
    for (batch, k), pols in sorted(cells(rows).items()):
        if "sync" not in pols or "overlap" not in pols:
            continue
        ts = np.array([r["T_total_s"] for r in pols["sync"]])
        to = np.array([r["T_total_s"] for r in pols["overlap"]])
        rb = float(np.mean([r["T_comp_s"] / r["T_transfer_s"] for r in pols["sync"] + pols["overlap"]]))
        s_meas = float(ts.mean() / to.mean())
        s_pred = 1 + min(rb, 1 / rb)
        rng = np.random.default_rng(SEED + batch * 100 + k)
        boots = [rng.choice(ts, len(ts)).mean() / rng.choice(to, len(to)).mean() for _ in range(2000)]
        per_cell.append({"batch": batch, "pinned": k, "R_C": float(np.mean([r["R_C"] for r in pols["sync"]])),
                         "R_B": rb, "S_measured": s_meas, "S_predicted": s_pred,
                         "S_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]})
    sm = np.array([c["S_measured"] for c in per_cell]); sp = np.array([c["S_predicted"] for c in per_cell])
    r_pearson = float(np.corrcoef(sm, sp)[0, 1])
    mid = [c["S_measured"] for c in per_cell if BAND[0] <= c["R_B"] <= BAND[1]]
    low = [c["S_measured"] for c in per_cell if c["R_B"] < LOW_RB]
    high = [c["S_measured"] for c in per_cell if c["R_B"] > HIGH_RB]
    comparisons = {}
    for name, grp in (("low_RB", low), ("high_RB", high)):
        if grp and mid:
            comparisons[name] = {"mean_mid": float(np.mean(mid)), "mean_other": float(np.mean(grp)),
                                 "mid_exceeds": bool(np.mean(mid) > np.mean(grp)), "n_other": len(grp)}
    peak_ok = all(c["mid_exceeds"] for c in comparisons.values()) if comparisons else None
    return {"cells": per_cell, "pearson_r": r_pearson, "n_cells": len(per_cell), "n_mid": len(mid),
            "peak_comparisons": comparisons, "peak_criterion_evaluable": bool(comparisons),
            "criterion": f"Pearson r >= {E4_MIN_R} AND mid-R_B cells exceed low- and high-R_B cells",
            "passed": bool(r_pearson >= E4_MIN_R and peak_ok)}


def e5_inversion(e4: dict) -> dict:
    slower = [c for c in e4["cells"] if c["S_ci95"][1] < 1.0]
    return {"cells_where_overlap_is_measurably_slower": len(slower),
            "cells": [{k: c[k] for k in ("batch", "pinned", "R_B", "S_measured", "S_ci95")} for c in slower],
            "criterion": "reported only (the framework predicts none)"}


def analyze(path: Path) -> dict:
    rows = load(path)
    e4 = e4_speedup(rows)
    return {"n_records": len(rows), "E1_residency_direction": e1_direction(rows),
            "E2_exposed_transfer_floor": e2_floor(rows), "E3_latency_prediction": e3_prediction(rows),
            "E4_speedup_curve": e4, "E5_ranking_inversion": e5_inversion(e4)}


def reproducibility(first: dict, second: dict) -> dict:
    """Do two independent sessions agree? Compares per-cell speed-ups and the
    pass/fail of every criterion. Not part of E1-E5; added with the replication."""
    a = {(c["batch"], c["pinned"]): c for c in first["E4_speedup_curve"]["cells"]}
    b = {(c["batch"], c["pinned"]): c for c in second["E4_speedup_curve"]["cells"]}
    keys = sorted(set(a) & set(b))
    sa = np.array([a[k]["S_measured"] for k in keys]); sb = np.array([b[k]["S_measured"] for k in keys])
    sign_flips = [k for k in keys if (a[k]["S_measured"] - 1) * (b[k]["S_measured"] - 1) < 0]
    return {
        "cells_compared": len(keys),
        "speedup_correlation_between_sessions": float(np.corrcoef(sa, sb)[0, 1]),
        "cells_where_overlap_vs_sync_sign_flips": [{"batch": k[0], "pinned": k[1],
                                                    "S_session1": a[k]["S_measured"],
                                                    "S_session2": b[k]["S_measured"]} for k in sign_flips],
        "criteria_passed": {name: [first[name]["passed"], second[name]["passed"]]
                            for name in ("E1_residency_direction", "E2_exposed_transfer_floor",
                                         "E3_latency_prediction", "E4_speedup_curve")},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, nargs="+",
                   help="one JSONL per independent session; each is analysed separately")
    p.add_argument("--summary", type=Path, default=None)
    args = p.parse_args()
    sessions = [analyze(r) for r in args.records]
    report = {"sessions": {r.name: s for r, s in zip(args.records, sessions)}}
    if len(sessions) == 2:
        report["reproducibility"] = reproducibility(sessions[0], sessions[1])
    if len(sessions) == 1:
        report = sessions[0]
    text = json.dumps(report, indent=2)
    if args.summary:
        args.summary.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
