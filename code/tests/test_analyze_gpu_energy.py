import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "experiments"))

import analyze_gpu_energy as a  # noqa: E402

RESULTS = CODE_ROOT / "results" / "gpu_energy"


def _base(session="s1", window=0, **kw):
    rec = {
        "session": session, "device": "Tesla T4", "driver": "0",
        "window": window, "timestamp_utc": "2026-12-24T00:00:00Z",
    }
    rec.update(kw)
    return rec


def _stream_rec(session="s1", window=0, mib=4, energy=1.0, t=0.5):
    n = mib * 1024 * 1024
    return _base(session, window, experiment="stream", sweep="P1_stream",
                 policy="stream_sum", size_mib=mib, size_bytes=n,
                 repeats=10, bytes_moved=n * 10, t_window_s=t,
                 energy_counter_j=energy, power_mean_w=30.0)


def _h2d_rec(session="s1", window=0, pinned=True, mib=64):
    n = mib * 1024 * 1024
    return _base(session, window, experiment="h2d", sweep="P2_h2d",
                 policy="h2d_pinned" if pinned else "h2d_pageable",
                 size_mib=mib, size_bytes=n, host_pinned=pinned,
                 repeats=10, bytes_moved=n * 10, t_window_s=0.5,
                 energy_counter_j=5.0, power_mean_w=40.0)


def _label(r_c, r_b):
    if r_c < 0.5:
        return "capacity-limited"
    if r_b is not None and r_b < 1.0:
        return "io-limited"
    return "coordination-dominated"


def _layered_rec(session="s1", window=0, sweep="R_C", policy="sync_pinned",
                 r_c=0.0, n_off=24, comp_rep=1, t_step=0.03, energy=1.0,
                 r_b=0.05, steps=10):
    d = 2048
    bt = n_off * d * d * 4
    return _base(session, window, experiment="layered", sweep=sweep,
                 policy=policy, planned_r_c=0.0, r_c=r_c, r_b=r_b,
                 label=_label(r_c, r_b), d=d, n_layers=24, batch=8,
                 comp_repeats=comp_rep, n_resident_layers=24 - n_off
                 if policy != "resident" else 24,
                 n_offloaded_layers=n_off, bytes_per_layer=d * d * 4,
                 bytes_transferred=bt, steps_per_window=steps,
                 t_comp_iso_s=0.002, t_transfer_iso_s=0.03
                 if n_off else None, t_step_s=t_step,
                 energy_per_step_j=energy, energy_per_transferred_byte_pj=None,
                 t_window_s=t_step * steps, energy_counter_j=energy * steps,
                 power_mean_w=40.0)


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    lo1, hi1 = a.bootstrap_mean_ci(vals, resamples=200)
    lo2, hi2 = a.bootstrap_mean_ci(vals, resamples=200)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= 3.0 <= hi1


def test_analyze_groups_and_derives_metrics():
    records = []
    for w in range(2):
        records.append(_stream_rec(window=w, mib=4, energy=1.0, t=0.5))
        records.append(_stream_rec(window=w, mib=512, energy=2.0, t=0.5))
        records.append(_h2d_rec(window=w, pinned=True, mib=64))
        records.append(_h2d_rec(window=w, pinned=False, mib=64))
        records.append(_layered_rec(window=w, policy="sync_pinned", r_c=0.5,
                                    n_off=12, t_step=0.02))
        records.append(_layered_rec(window=w, policy="resident", r_c=1.0,
                                    n_off=0, t_step=0.002, r_b=None))
    infos = {s: {"device_name": "Tesla T4",
                 "idle_baseline": [{"power_mean_w": 20.0}],
                 "script_sha256": "x"} for s in ("session1", "session2")}
    # duplicate into session 2 with identical values
    records += [dict(r, session="s2") for r in records]
    summary = a.analyze(records, infos)

    p1 = {row["size_mib"]: row for row in summary["p1_stream"]}
    assert p1[4]["n_windows"] == 4
    assert p1[4]["bandwidth_gbs"]["mean"] == pytest.approx(
        4 * 1024 * 1024 * 10 / 0.5 / 1e9)
    # gross energy per bit: 1 J over (4 MiB*10) bytes = 1/(4*1024*1024*10*8)
    assert p1[4]["energy_gross_pj_per_bit"]["mean"] == pytest.approx(
        1.0 / (4 * 1024 * 1024 * 10 * 8) * 1e12)
    p2 = {(r["host_pinned"]): r for r in summary["p2_h2d"]}
    assert p2[True]["n_windows"] == 4 and p2[False]["n_windows"] == 4
    p3 = [r for r in summary["p3_layered"]
          if r["policy"] == "sync_pinned" and r["r_c"] == 0.5][0]
    assert p3["n_windows"] == 4
    assert p3["t_step_ms"]["mean"] == pytest.approx(20.0)
    assert p3["energy_per_byte_gross_pj"]["mean"] == pytest.approx(
        1.0 / (12 * 2048 * 2048 * 4) * 1e12)
    assert "H3_residency" in summary["checks"]
    assert "H4_overlap" in summary["checks"]
    assert "H5_energy" in summary["checks"]


def test_latex_outputs_have_expected_macros():
    records = []
    for s in ("s1", "s2"):
        for w in range(2):
            records.append(_stream_rec(session=s, window=w, mib=4))
            records.append(_stream_rec(session=s, window=w, mib=512))
            records.append(_h2d_rec(session=s, window=w, pinned=True, mib=512))
            records.append(_h2d_rec(session=s, window=w, pinned=False, mib=512))
            records.append(_layered_rec(session=s, window=w,
                                        policy="sync_pinned", r_c=0.0,
                                        n_off=24, t_step=0.03))
            records.append(_layered_rec(session=s, window=w,
                                        policy="overlap_pinned", r_c=0.0,
                                        n_off=24, t_step=0.02))
            records.append(_layered_rec(session=s, window=w,
                                        policy="resident", r_c=1.0,
                                        n_off=0, t_step=0.002, r_b=None))
    infos = {s: {"device_name": "Tesla T4",
                 "idle_baseline": [{"power_mean_w": 20.0}],
                 "script_sha256": "x"} for s in ("session1", "session2")}
    summary = a.analyze(records, infos)
    tex, table, policy_table = a.latex_outputs(summary)
    assert "\\newcommand{\\GpuStreamLTwoBw}" in tex
    assert "\\newcommand{\\GpuHTwoDPinnedPj}" in tex
    assert "\\newcommand{\\GpuSyncRatio}" in tex
    assert "\\begin{tabular}" in table and "Stream (sum)" in table
    assert "\\begin{tabular}" in policy_table and "overlap, pinned" in policy_table


def test_committed_gpu_energy_summary_matches_fresh_analysis():
    """The committed summary/macros must equal a fresh run on the raw records."""
    if not (RESULTS / "records_session1.jsonl").exists():
        pytest.skip("GPU energy records are not committed yet")
    records, infos = [], {}
    for key, tag in a.SESSIONS:
        recs, info = a.load_session(RESULTS, key)
        assert all(not r.get("smoke_test") for r in recs)
        assert {r["session"] for r in recs} == {tag}
        assert len(recs) > 0
        records += recs
        infos[key] = info
    assert infos["session1"]["script_sha256"] == infos["session2"]["script_sha256"]
    summary = a.analyze(records, infos)
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(summary, allow_nan=False))
    tex, table, policy_table = a.latex_outputs(summary)
    assert (CODE_ROOT.parent / "paper/generated_gpu_energy.tex").read_text(
        encoding="utf-8") == tex
    assert (CODE_ROOT.parent / "paper/generated_gpu_energy_table.tex").read_text(
        encoding="utf-8") == table
    assert (CODE_ROOT.parent / "paper/generated_gpu_energy_policy_table.tex").read_text(
        encoding="utf-8") == policy_table
    # every layered point carries 2 sessions x 10 windows
    for row in summary["p3_layered"]:
        assert row["n_windows"] == 20 and row["sessions"] == ["s1", "s2"]
    # the probe records measured energy for every window
    for r in records:
        assert r["energy_counter_j"] > 0
        assert r["power_samples_n"] >= 1
