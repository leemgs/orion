# Orion — Source Code

Reference implementation for:

> **"Separating memory capacity from data movement in neural network inference"**  
> Primary submission target: *Nature Electronics* (Article, traditional subscription route)

This directory contains the Orion measurement framework and the scripts used to reproduce the manuscript's figures, tables, and regime-classification results. The code documentation follows the manuscript framing: ORION provides a measurement discipline for memory-bound inference -- two independently measurable ratios plus a reporting contract -- with proof-of-concept evidence, and it keeps a strict distinction between simulated reproduction and real-hardware measurements.

### Manuscript alignment

- **Scientific claim:** two independently measurable ratios, residency R_C and overlap R_B, separate capacity pressure from exposed transfer, and a conservative service-time bound gives two floors, max(0, 1-R_C) and max(0, 1-R_B). The three labels are screening conventions (θ_C = 0.5 is declared, θ_B = 1 is derived), not intrinsic phases; the manuscript reports no discontinuity at R_C = 0.5.
- **Generality (hypothesis):** the ratios are dimensionless, so the same audit can describe different hardware and workloads; generality across workloads and devices is not yet demonstrated.
- **Strategy inversion (open test, not a result):** whether an optimization that helps in one regime hurts in another is tested by the preregistered harnesses in `experiments/{vllm,deepspeed,flexgen}_strategy_inversion.py`; no such result is claimed.
- **Reproducibility:** CPU-only simulation reproduces the qualitative regime structure; quantitative values reported as hardware measurements must come from live traces.
- **Transparency:** unavailable counters are reported as `NaN` or `MeasurementUnavailable`; live mode never falls back silently to simulation.

The manuscript sources are [`../paper/section/006_abstract_nature.tex`](../paper/section/006_abstract_nature.tex) and [`../paper/section/010_introduction.tex`](../paper/section/010_introduction.tex). Build and submission instructions are in [`../paper/README.md`](../paper/README.md).

---

## Directory structure

```
code/
├── orion/                      # Core Orion framework
│   ├── config.py               #   Thresholds, hardware profiles, model specs
│   ├── ratios.py               #   R_C, R_B computation & regime classification
│   ├── classifier.py           #   Depth-3 CART regime classifier (<0.1 ms)
│   ├── strategies.py           #   Per-regime orchestration strategies
│   ├── lower_bound.py          #   Structural lower bound & sharpness coefficient S
│   ├── profiler.py             #   Latency decomposition & hardware profiling
│   └── orchestrator.py         #   Main control loop (Orion_HW / Orion_Full)
├── experiments/
│   ├── simulated_backend.py    #   CPU-only synthetic backend for offline reproduction
│   ├── run_regime_sweep.py     #   Full R_C / R_B probing sweep (→ JSONL logs)
│   ├── reproduce_table2.py     #   (legacy simulator) strategy inversion, not a manuscript table
│   ├── reproduce_table3.py     #   (legacy simulator) workload generality, not a manuscript table
│   ├── reproduce_figure2.py    #   (legacy simulator) regime map + decomposition, not the manuscript figure
│   ├── reproduce_regime_map.py #   manuscript Fig. 1: analytical regime map (no empirical data)
│   ├── hardware_context.py      #   manuscript Table 1 + Fig. 2: analytical datasheet context (not measured)
│   ├── rb_uncertainty.py        #   cell-level R_B bootstrap interval for the two-tier grid
│   ├── gpu_energy_probe.py      #   preregistered NVML power/energy + fixed-policy probe (Tesla T4)
│   ├── analyze_gpu_energy.py    #   T4 energy summaries, bootstrap CIs and Supplementary Tables 4-5
│   ├── gpu_energy_r3_probe.py   #   Round-3 probe: counters, T4x2 concurrency, OPT-350M offloading
│   ├── analyze_gpu_energy_r3.py #   Round-3 summaries, macros and Supplementary Tables 6-8
│   ├── gpu_energy_r4_probe.py   #   Round-4 probe: interconnect, second package, precision, OPT-1.3B, DVFS
│   ├── analyze_gpu_energy_r4.py #   Round-4 summaries, macros, Supplementary Tables 9-15 and design map
│   ├── gpu_energy_r5_probe.py   #   Round-5 probe: host CPU, OPT-2.7B/6.7B-class, gap fill, batch/KV, idle
│   ├── analyze_gpu_energy_r5.py #   Round-5 summaries, macros, Supplementary Tables 16-22 + boundary
│   ├── gpu_energy_r6_probe.py   #   Round-6 probe (corrected cache path): Z2 batched KV grid, Z3a Qwen2.5-1.5B, Z3b repeat, Z3C Round-5 decode re-measure
│   ├── analyze_gpu_energy_r6.py #   Round-6 design law (LOMO/LORO), boundary f*, Z2/Z3a/Z3b/Z3c summaries, macros, SI Tables 23-27, Fig. 1
│   ├── gpu_energy_r7_probe.py   #   Round-7 probe: Z2B batched KV boundary grid (chunked-prefill cache), Z3D SmolLM2-1.7B + Mistral-7B-v0.3
│   ├── analyze_gpu_energy_r7.py #   Round-7 clock-aware energy law (theta^2), Z2B boundary, Z3D families out of sample, macros, SI Tables 28-30, clock figure
│   └── reproduce_classifier_ablation.py  # (legacy simulator) Orion_HW vs Orion_Full
├── utils/
│   ├── stats.py                #   Bootstrap CI, Wilcoxon test, SweepStats
│   └── logging.py              #   JSONL record writer/reader
├── requirements.txt
└── setup.py
```

---

## Installation

### Prerequisites

- Python ≥ 3.9
- For **simulated reproduction** (no GPU): no additional dependencies required
- For **live GPU experiments**: CUDA 12.x, PyTorch ≥ 2.4, NVML (pynvml ≥ 11.0)

### Install (simulated mode)

```bash
cd code/
pip install -e ".[plot]"
# or without pip install:
pip install numpy scipy matplotlib
```

### Install (live GPU mode)

```bash
pip install -e ".[gpu,plot]"
# Install inference backends (as needed):
pip install vllm>=0.5.3
pip install deepspeed>=0.14
# FlexGen: follow https://github.com/FMInference/FlexGen
```

---

## Quick start — verify installation

```python
import sys; sys.path.insert(0, 'code')
from orion import from_hardware_model, A100_80GB, LLAMA3_8B

# Library usage example (illustrative inputs, not a value reported in the paper):
# Llama-3 8B at batch=8 on 80 GB HBM server
op = from_hardware_model(A100_80GB, LLAMA3_8B, t_comp_s=0.120, d_bytes=1.2e9)
print(f"R_C = {op.r_c:.2f}")   # 1.92
print(f"R_B = {op.r_b:.2f}")   # 1.61
print(f"Regime: {op.regime.name}")              # COORDINATION_DOMINATED
```

---

## Real-hardware measurement (GPU/TPU/CPU)

Two scripts perform **real** measurements (wall-clock / CUDA-event timing, nothing synthesised):

- `experiments/colab_regime_measurement.py` — varies R_C (residency) and R_B (overlap) on real hardware; auto-detects a CUDA GPU, a TPU (via XLA), or a CPU. Measured on **three accelerators of two vendors** — NVIDIA Tesla T4 (2.83× capacity crossover; its sweep spans θ_B=1), NVIDIA A100 (1.35×), and Google TPU v5e (1.23×) — see [`results/colab_probe/README.md`](results/colab_probe/README.md). The residency direction is descriptively consistent on all three; magnitudes are device-dependent and not predicted. Spanning θ_B=1 demonstrates reachability, not independent validation of a classification defined by that threshold.
- `experiments/cpu_hierarchy_probe.py` — pointer-chasing latency sweep over this machine's real cache hierarchy (L2/L3/DRAM); mean dependent-load latency rises from **6.8 ns at 0.5 MiB to 169.7 ns at 256 MiB**, non-monotonically in between (see [`results/cpu_probe/README.md`](results/cpu_probe/README.md)).
- `experiments/gpu_energy_probe.py` + `experiments/analyze_gpu_energy.py` — preregistered board-level NVML energy telemetry and fixed-policy comparison on a Tesla T4 (two independent sessions, raw per-window records; see [`results/gpu_energy/README.md`](results/gpu_energy/README.md)). The NVML reading is board-level, not chip-only or DRAM-interface.
- `experiments/gpu_energy_r3_probe.py` + `experiments/analyze_gpu_energy_r3.py` — Round-3 T4 session (1,020 raw per-window records): trapezoid/PCIe/clock decomposition, T4×2 concurrent streaming, float16/float32 sensitivity, and layer-by-layer offloading of the released OPT-350M checkpoint (see [`results/gpu_energy_r3/README.md`](results/gpu_energy_r3/README.md)). P100/HBM2 was requested but retired by the runtime; host RAPL was absent — recorded in the run log.
- `experiments/gpu_energy_r4_probe.py` + `experiments/analyze_gpu_energy_r4.py` — Round-4 T4×2 session (416 raw per-window records): GPU0→GPU1 interconnect microbenchmark, host-DRAM offloading versus a dual-package layer shard, precision scaling (fp32/fp16/bf16/weight-only int8), the released OPT-1.3B checkpoint in prefill and decode, a board DVFS/thermal sweep, and an analytical interconnect design map labelled as a datasheet projection (see [`results/gpu_energy_r4/README.md`](results/gpu_energy_r4/README.md)). The board power limit was not modifiable in the container (recorded verbatim).
- `experiments/gpu_energy_r5_probe.py` + `experiments/analyze_gpu_energy_r5.py` — Round-5 session (516 raw per-window records): the host x86 CPU as a second architecture (memory bandwidth, OPT-350M CPU inference; no host RAPL, so CPU energy is not reported), released OPT-2.7B and OPT-6.7B-class fp16 checkpoints resident and host-pinned, the Round-4 gap fill (OPT-1.3B fp16 prefill point; decode $f=0$–0.75 grid), batch and KV-cache sweeps, idle-power blocks with the crossover law evaluated on the Round-4 X2 records, and an energy-versus-bandwidth-density boundary (see [`results/gpu_energy_r5/README.md`](results/gpu_energy_r5/README.md)). The TPU v5e-8 capability kernel stayed queued without allocation (recorded).
- `experiments/gpu_energy_r6_probe.py` + `experiments/analyze_gpu_energy_r6.py` — Round-6 session pair (see [`results/gpu_energy_r6/README.md`](results/gpu_energy_r6/README.md)): the first session (386 records) is archived and labelled because its decode steps ran without an effective KV cache (`transformers` 5.20.2 accepts and ignores `cache=`; the argument is `past_key_values`); the corrected session (cache call accepted only if the cache length grew; position ids clamped past OPT `max_position_embeddings`) holds the batched KV-cache decode grid on OPT-1.3B fp16 ($B\times S$ up to 16x2048), Qwen2.5-1.5B fp16 as a second model family (GQA/SwiGLU/RMSNorm), the second-session repeat (idle power, OPT-2.7B/6.7B anchors) and Z3C, the corrected re-measurement of the Round-5 decode blocks (OPT-1.3B fp32 decode grid, OPT-350M batch and KV-cache sweeps). The analyzer builds the unified design law (in-sample / leave-one-model-out / leave-one-regime-out), the offload boundary $f^*$, the KV-transition analysis, the family and repeat tables, generated macros and Supplementary Tables 23–27, and Figure 1.
- `experiments/gpu_energy_r7_probe.py` + `experiments/analyze_gpu_energy_r7.py` — Round-7 sessions `r7_z2b` (boundary grid) and `r7_z3d` (third family), analysis of the committed Round-4–6 clock/power series (see [`results/gpu_energy_r7/README.md`](results/gpu_energy_r7/README.md)).

Together they are small, qualitative confirmations of the capacity crossover;
they do **not** substitute a preregistered, replicated accelerator campaign.

## Reproducing the manuscript results

The analysis pipeline can be exercised **without a GPU** using the simulated
backend, but this does not reproduce the real-hardware experiments. Simulated
output must not be presented as empirical evidence. Exact numerical identity is
not expected across hardware; the committed accelerator files contain per-point
summaries, not raw device-event traces. No archive DOI is claimed.

### The submitted manuscript's numbers (from committed records)

```bash
cd code
python experiments/export_paper_results.py          # Table 2, Supplementary Tables 1 and 3, text macros
python experiments/analyze_disk_tier.py \
  results/disk_tier/records.jsonl results/disk_tier/records_run2.jsonl \
  --summary results/disk_tier/summary_two_sessions.json
python experiments/export_disk_tier.py                   # Fig. 2 + disk-tier macros
python experiments/threshold_sensitivity.py --export  # Supplementary Table 2
python experiments/hardware_context.py               # Table 1 and Fig. 2 (analytical, not measured)
python experiments/rb_uncertainty.py                 # cell-level R_B bootstrap macros
python experiments/analyze_gpu_energy.py             # T4 energy summaries + Supplementary Tables 4-5
python experiments/analyze_gpu_energy_r3.py          # Round-3 summaries + Supplementary Tables 6-8
python experiments/analyze_gpu_energy_r4.py          # Round-4 summaries, Supplementary Tables 9-15 + design map
python experiments/analyze_gpu_energy_r5.py          # Round-5 summaries, Supplementary Tables 16-22 + boundary
```

Each command reads the committed JSON/JSONL records; none measures anything.
`README.md` at the repository root maps each of these commands to the output it
produces, with run times, in the form the Nature Portfolio code and software
checklist asks for.

### Legacy simulated analyses (software tests, not evidence)

The scripts in this subsection were written for earlier drafts of the
manuscript. They use `experiments/simulated_backend.py`, and the numbers they
print are properties of that simulator, not measurements. The submitted
manuscript reports none of them: it makes no claim about strategy inversion,
workload generality or classifier accuracy, and it explicitly denies a sharp
transition at θ_C = 0.5. Treat their output as a software test of the analysis
pipeline only; do not cite it as a result.

#### Table 2 — Regime-dependent strategy inversion

```bash
cd code/
python experiments/reproduce_table2.py
```

Expected output: FlexGen shows −24% in coordination-dominated regime but +8–12% in I/O-limited.

#### Table 3 — Workload generality (BLIP2 / RAG / YOLOv8)

```bash
python experiments/reproduce_table3.py
```

### Figure 2 — Regime map and latency decomposition

Regenerate the analytical regime-map asset used in the manuscript directly
from `orion.config` (this schematic contains no measured values):

```bash
python experiments/reproduce_regime_map.py
```

```bash
# Save as PDF (requires matplotlib):
python experiments/reproduce_figure2.py --save-pdf figure2_reproduced.pdf

# Save raw CSV data (no matplotlib required):
python experiments/reproduce_figure2.py --save-csv
# → results/figure2/fig2a_rc_sweep.csv
#   results/figure2/fig2b_decomposition.csv
#   results/figure2/fig2c_rb_sweep.csv
```

#### Table D.1 — Classifier ablation (Orion_HW vs Orion_Full)

```bash
python experiments/reproduce_classifier_ablation.py
```

Expected: hardware-only gain −3.8 to −8.3%; classifier adds −1.1 to −18.8% (21–76% of total).

### Full regime probing sweep

```bash
# Simulated (CPU-only, ~2 min):
python experiments/run_regime_sweep.py --mode simulate

# Live A100 hardware:
python experiments/run_regime_sweep.py --mode live --platform A100-80GB
```

Output is written to `results/regime_sweep/`:
- `sweep_XX.jsonl` — raw 10-second window records (Zenodo archive format)
- `summary.json` — per-sweep summaries of the simulator

A simulated sweep can suggest where to measure; it cannot locate a boundary in
real hardware, which is why the manuscript reports the measured grids instead.

---

## Running on real hardware

### A100 80 GB (primary platform)

Software requirements: PyTorch 2.4, CUDA 12.2, vLLM 0.5.3, pynvml ≥ 11.0.

```bash
python experiments/run_regime_sweep.py \
    --mode live \
    --platform A100-80GB \
    --n-sweeps 5 \
    --n-windows 30 \
    --output-dir results/a100_sweep
```

The sweep varies R_C ∈ {0.10 … 2.00} and R_B ∈ {0.10 … 2.00} (14 grid points each).
A 60-second warm-up period precedes each operating point.
Grid points that the hardware cannot realise are skipped and recorded, with a
reason, under `rc_unreachable` / `rb_unreachable` in `summary.json` — see
*Reachability* below, which affects far more of the grid than one might expect.

### Live measurement caveats

These are properties of the measurement, not bugs, and they constrain what the
live backend can report.

**Nothing is synthesised.** Every field of a live `LatencyRecord` is a device
measurement. When a quantity cannot be measured the backend raises
`MeasurementUnavailable` or records `NaN`. `--mode live` will *not* silently
fall back to `--mode simulate`: simulated records are synthetic and must never
be reported as measurements.

**T_mem needs a separate pass.** Nsight Compute replays kernels to read HBM
counters, which perturbs the very timings under study, so counters cannot be
collected inside a timed window. Live windows carry `t_mem = NaN` until
`CUDABackend.attach_mem_counters()` supplies a miss volume from an `ncu` pass at
the same operating point. `ncu` also needs GPU performance-counter permissions
(NVIDIA `ERR_NVGPUCTRPERM`).

**T_comp and T_mem overlap.** Kernel time already contains the HBM stall cycles
that T_mem quantifies, so `t_comp + t_mem` double-counts them. The additive
four-term decomposition needs a compute-only definition of T_comp to be well
posed. `LatencyRecord.completeness_error` surfaces this rather than hiding it.

**T_swap is exposed stall, not transfer time.** Transfers that fully overlap
compute cost nothing end-to-end, so the backend charges only the time the
compute stream is *blocked* on a staging copy. This is what makes an additive
decomposition physically meaningful.

**ρ is measured, not assumed.** `calibrate_rho()` runs a streaming microbenchmark
whose working set far exceeds L2 and derives ρ = 1/effective_HBM_bandwidth from
the achieved rate. The `HardwareProfile.rho` constants in `config.py` are used
only if calibration is explicitly disabled; they have not been reconciled with
measured bandwidth.

**Weights are random by default.** Latency depends on tensor shapes, dtypes and
residency, not on weight values, so this is sound for regime characterisation —
but such a run measures the architecture, not a specific checkpoint.

### Reachability: which operating points exist

Two hard limits bound the (R_C, R_B) grid, and both bite at realistic
batch/sequence settings:

**R_C floor.** Activations and the KV cache must be resident for a step to run,
so only parameter bytes are tradeable. This puts a floor under R_C:

```
R_C ≥ (W_act + W_kv) / W
```

For Llama-3 8B at batch=8, seq=2048 (`config.py`: W=41.8 GB, W_act=17.2 GB,
W_kv=8.6 GB) the floor is **0.617** — above θ_C = 0.50. The capacity-limited
regime is not reachable at this configuration; reaching it requires a smaller
batch or sequence length, or offloading activations too.

**R_B ceiling.** The token bucket can only throttle *below* the link's sustained
rate, so:

```
R_B ≤ B_hw · T_comp / D
```

Raising R_B past that requires shrinking D (more residency, smaller batch) —
bandwidth cannot be added in software. The backend raises
`MeasurementUnavailable` with the implied cap rather than silently running at a
different R_B than requested.

**R_C and R_B are coupled.** D grows as R_C falls, so R_B is a function of R_C.
They decouple only via the throttle, and only downward: at each R_C the reachable
set is R_B ≤ B_hw·T_comp/D(R_C). The probe region is a **triangle**, not the
rectangle a naive grid sweep assumes.

The planner rejects non-finite or non-positive FLOPs estimates and requires
`--mfu` in (0, 1].

Run `python experiments/plan_reachable_grid.py` (no GPU needed) to see which
(batch, seq) admit all three regimes on your platform before booking GPU time.
For Llama-3 8B on an A100, batch=8/seq=2048 does **not** — batch=1/seq=512 does.

### Correction to R_B (θ_B = 1.0, not 0.40)

`config.THETA_B` is 1.0 and the submitted manuscript uses θ_B = 1.0 throughout;
the superseded value 0.40 survives only in this repository's history. The change is not a
recalibration; the old definition was not well posed.

The paper defines R_B = B_slow·Δt/D with Δt the **step duration**. Steady state
requires the link to deliver D bytes every Δt seconds, so D/Δt ≤ B_slow and
therefore:

```
R_B = B_slow·Δt/D ≥ 1        always, on any hardware
```

R_B < 1 is not an operating point but a diverging queue: the backlog grows, Δt
stretches, and R_B returns to 1. R_B = 1 is an attractor, not a boundary. Under
that definition θ_B = 0.40 named a state the system cannot occupy, and every
I/O-limited operating point in the manuscript (R_B = 0.55, 0.18, 0.22, 0.26) sits
in infeasible territory. The one self-consistent R_B in the paper is the
Introduction's 1.61.

Substituting Δt := T_comp makes it an **overlap ratio**:

```
R_B = B_slow·T_comp/D = T_comp / T_transfer
```

well posed, reachable on both sides, and with the boundary at exactly **1.0** —
where transfer stops fitting behind compute. That value is derived, not fitted,
and is identical across platforms. `ratios.predict_theta_b()`, which fitted θ_B
per platform from free parameters α_wb and α_q, is correspondingly obsolete and
now raises.

θ_C = 0.50 is **not** repaired by this and remains unvalidated — its
majority-eviction "derivation" restates the definition rather than arguing
physics, and the structural lower bound implies sharpness S ≤ 1 at R_C = 0.50,
so the bound cannot produce an abrupt transition there. See `orion/config.py`.

### Other platforms

Backend adapters for these platforms are **not implemented**. Each needs a class
exposing `measure(r_c, r_b) -> LatencyRecord` and `warmup(sec)`, registered via
`HardwareProfiler.register_backend()`; `experiments/cuda_backend.py` is the
reference implementation to port.

| Platform | Software stack | Status |
|----------|---------------|--------|
| Google TPU v4 | JAX 0.4.26 | adapter not implemented |
| AWS Inferentia2 | NeuronSDK 2.18 | adapter not implemented |
| AMD MI250 | ROCm 6.0 | adapter not implemented; ROCm exposes rocm-smi and rocprof rather than NVML/CUPTI |
| Intel Xeon + Optane-PMem | PyTorch 2.4 | adapter not implemented; DRAM as fast tier, no GPU HBM |

Platform-specific backend adapters are not included (hardware unavailable for open release). Implement `measure(r_c, r_b) → LatencyRecord` and register via `HardwareProfiler.register_backend()`.

---

## Programmatic API

### Compute R_C, R_B from hardware and model parameters

```python
from orion import compute_rc, compute_rb, classify_regime

r_c = compute_rc(c_fast_bytes=80e9, w_bytes=41.8e9)   # 1.91
r_b = compute_rb(b_slow_bps=16.1e9, t_comp_s=0.120, d_bytes=1.2e9)  # 1.61
regime = classify_regime(r_c, r_b)                    # COORDINATION_DOMINATED
```

### Structural lower bound

```python
from orion import compute_lower_bound, A100_80GB
from orion.ratios import OperatingPoint

op = OperatingPoint(r_c=1.91, r_b=1.61, w_gb=41.8, d_gb=1.2, b_slow_gbs=16.1)
lb = compute_lower_bound(op, rho=A100_80GB.rho, t_measured_s=0.93)
print(f"Achievability τ = {lb.achievability:.2f}")   # 0.86–0.92 range
print(f"Residual (T_sync) = {lb.residual_fraction:.1%}")
```

### Runtime regime classifier

```python
from orion import RegimeClassifier, RuntimeFeatures

clf = RegimeClassifier()
# Features collected from DMA logs + CUPTI counters:
features = RuntimeFeatures(
    swap_to_comp_ratio=0.08,
    cache_hit_rate=0.82,
    dma_utilisation=0.45,
    r_c=1.91, r_b=1.61,      # pass ratios directly for highest accuracy
)
regime = clf.classify(features)
print(f"Regime: {regime.name}")
print(f"Latency: {clf.mean_latency_ms:.3f} ms")    # < 0.1 ms
```

### Regime-aware orchestrator

```python
from orion import OrionOrchestrator, OrionMode

# Orion_Full: hardware + 100-ms classifier loop
orc = OrionOrchestrator(mode=OrionMode.FULL)
orc.start()

for request in workload:
    latency = orc.infer(request, r_c=current_r_c, r_b=current_r_b)

orc.stop()
print(f"Mean latency: {orc.metrics.mean_latency_ms:.1f} ms")
print(f"Regime switches: {orc.metrics.n_regime_switches}")
```

---

## Data availability

Raw measurement logs use JSONL format with one entry per timing window. The
records supporting the submitted manuscript are committed under
`results/cpu_probe/`, `results/colab_probe/` and `results/disk_tier/` (the
latter also holds `threshold_sensitivity.json`, the recomputed label counts of
Supplementary Table 2). No archive DOI has been
assigned; cite the exact repository commit during review and add a persistent
archive identifier only after a deposit exists.

Each JSONL entry contains: `timestamp`, `r_c`, `r_b`, `t_comp`, `t_mem`, `t_swap`, `t_sync`, `t_wall`, `platform`, `model`, `sweep_id`, `window_id`.

Load with the provided utility:

```python
from utils.logging import load_jsonl
records = list(load_jsonl("path/to/sweep_00.jsonl"))
```

---

## Sharpness-coefficient API example

This helper is not used in the submitted manuscript, which reports no
functional-form assumption about how latency varies across θ_C and explicitly
finds no discontinuity there; the values below are illustrative inputs, not
measurements. `experiments/threshold_sensitivity.py` is the analysis behind
Supplementary Table 2 and only recounts labels from committed records.

```python
from orion.lower_bound import sharpness_coefficient

# T_total measurements across R_C grid near θ_C = 0.50
t_values = [0.95, 0.93, 0.92, 0.88, 0.72, 0.54, 0.52, 0.51]
r_values = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
S = sharpness_coefficient(t_values, r_values)
print(f"S = {S:.2f}")
```

---

## Statistical-utility API examples

```python
from utils.stats import bootstrap_ci, wilcoxon_one_sided, SweepStats

# Aggregate across 5 sweeps
stats = SweepStats(sweep_means=[0.93, 0.91, 0.94, 0.92, 0.93])
print(stats)
# SweepStats(mean=0.9260, 95% CI=[0.9100, 0.9400], n_eff≈150)

# Wilcoxon test: H0: S ≤ S* = 2.0
s_estimates = [4.05, 4.12, 3.98, 4.18, 4.09]
p = wilcoxon_one_sided(s_estimates, null_value=2.0)
print(f"p = {p:.4f}")
```

---

## Plotting (Figure 2)

```bash
# Interactive:
python experiments/reproduce_figure2.py

# PDF at 300 DPI:
python experiments/reproduce_figure2.py --save-pdf fig2.pdf
```

For custom plots, export CSV and use your preferred tool:

```bash
python experiments/reproduce_figure2.py --save-csv
# Files: results/figure2/fig2a_rc_sweep.csv
#        results/figure2/fig2b_decomposition.csv
#        results/figure2/fig2c_rb_sweep.csv
```

---

## Citation

```bibtex
@article{orion2026ncs,
  title   = {Separating memory capacity from data movement in neural
             network inference},
  author  = {Lim, Geunsik and others},
  journal = {Nature Electronics (submitted)},
  year    = {2026},
  note    = {Manuscript in preparation},
}
```
