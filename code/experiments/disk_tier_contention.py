#!/usr/bin/env python3
"""POST-HOC diagnostic: how much do compute and disk reads slow each other down?

Added AFTER the main two-tier results (E3-E5) were seen, to examine why the
ideal-overlap prediction failed. It is labelled post-hoc in the protocol and in
the manuscript; it is not part of the fixed E1-E5 criteria.

For each batch size it measures, in the same run and back to back:

* ``T_comp`` alone, and ``T_comp`` while a background thread reads blocks from
  disk continuously  ->  compute slowdown ``c_comp``;
* ``T_transfer`` alone, and ``T_transfer`` while a background thread runs decode
  steps continuously  ->  transfer slowdown ``c_xfer``.

Both slowdowns are measured independently of the overlap runs; nothing is fitted
to them.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disk_tier_decode as dt  # noqa: E402


def with_background(background, foreground):
    """Run ``foreground()`` while ``background()`` loops in another thread."""
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            background()

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    time.sleep(0.2)                       # let the background work reach steady state
    try:
        return foreground()
    finally:
        stop.set(); th.join()


def run(store: Path, out: Path, batches: list[int], reps: int, steps: int, seed: int) -> int:
    import torch
    records = []
    for batch in batches:
        dec = dt.TierDecoder(store, batch, 32, steps + 2)
        dec.prefill([100 + i for i in range(32)])
        start = dec.pos
        n = dec.cfg.n_layer
        g = torch.Generator().manual_seed(seed)

        def one_step():
            dec.pos = start
            with torch.no_grad():
                dec.step_resident(torch.randint(0, dec.cfg.vocab, (batch,), generator=g))

        def read_all_blocks_on_buffer_1():
            for i in range(n):
                dt.read_into(dec.fds[i], dec.bufs[1][0], dec.padded, dec.direct)

        def comp_alone():
            return dt.timed_steps(dec.step_resident, steps, dec, start, seed)

        def xfer_alone():
            return float(np.mean([dec.transfer_only(0) for _ in range(3)]))

        for rep in range(reps):
            t_comp = comp_alone()
            t_comp_io = with_background(read_all_blocks_on_buffer_1, comp_alone)
            t_xfer = xfer_alone()
            t_xfer_comp = with_background(one_step, xfer_alone)
            records.append({"batch": batch, "rep": rep, "T_comp_alone_s": t_comp,
                            "T_comp_with_io_s": t_comp_io, "T_xfer_alone_s": t_xfer,
                            "T_xfer_with_compute_s": t_xfer_comp,
                            "c_comp": t_comp_io / t_comp, "c_xfer": t_xfer_comp / t_xfer,
                            "source": "measured", "posthoc": True})
        dec.close()
        print(f"batch {batch} done", file=sys.stderr, flush=True)
    out.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return len(records)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 128])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261201)
    a = p.parse_args()
    print(f"wrote {run(a.store, a.output, a.batches, a.reps, a.steps, a.seed)} post-hoc records to {a.output}")


if __name__ == "__main__":
    main()
