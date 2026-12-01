#!/usr/bin/env python3
"""POST-HOC check: does the interpreter's thread-switch interval change the
overlap speed-up?

Added after the main two-tier results. The hypothesis (Python's GIL switch interval
delays the I/O thread) was formed after seeing a slow overlap at one batch size; the
test is direct: run sync and overlap at the default 5 ms and at 0.1 ms, interleaved
in random order, and compare the speed-up. Output is saved as JSON.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disk_tier_decode as dt  # noqa: E402


def run(store: Path, out: Path, batches: list[int], reps: int, seed: int) -> None:
    records = []
    for batch in batches:
        dec = dt.TierDecoder(store, batch, 32, 6)
        dec.prefill([100 + i for i in range(32)])
        start = dec.pos
        order = [(iv, rep) for rep in range(reps) for iv in (0.005, 0.0001)]
        random.Random(seed).shuffle(order)
        for iv, rep in order:
            sys.setswitchinterval(iv)
            ts = dt.timed_steps(lambda t: dec.step_sync(t, 0), 4, dec, start, rep)
            to = dt.timed_steps(lambda t: dec.step_overlap(t, 0), 4, dec, start, rep)
            records.append({"batch": batch, "switch_interval_s": iv, "rep": rep, "T_sync_s": ts,
                            "T_overlap_s": to, "speedup": ts / to, "source": "measured", "posthoc": True})
        dec.close()
    sys.setswitchinterval(0.005)
    summary = {}
    for batch in batches:
        for iv in (0.005, 0.0001):
            v = [r["speedup"] for r in records if r["batch"] == batch and r["switch_interval_s"] == iv]
            summary[f"batch{batch}/switch{iv * 1e3:g}ms"] = {"median_speedup": float(np.median(v)), "n": len(v)}
    out.write_text(json.dumps({"records": records, "summary": summary}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True); p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[16, 64]); p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261202)
    a = p.parse_args()
    run(a.store, a.output, a.batches, a.reps, a.seed)
