# Colab regime-measurement harness — run results (CPU validation + real GPU measurements)

`experiments/colab_regime_measurement.py` measures the manuscript's R_C (residency)
and R_B (overlap) methodology on **real hardware**. It detects GPU (CUDA events),
TPU (XLA) or CPU automatically, and every timing is measured (nothing is synthetic).

## Accelerator measurements — three devices, two vendors

Each `accel_<device>.json` holds **measured accelerator data** obtained with
CUDA-event timing (XLA on the TPU): d=2048, 24 layers, batch 8, 10 windows.

| Device | File | Capacity transition (prediction 1) | Overlap boundary (prediction 2) |
|--------|------|------------------------------------|---------------------------------|
| NVIDIA Tesla T4 | `accel_tesla-t4.json` | 14.53 → 41.08 ms = **2.83×** | the sweep includes points on both sides of R_B=1 (the labels follow from the declared rule, so this is not an independent validation) |
| NVIDIA A100 | `accel_a100.json` | 52.40 → 70.55 ms = **1.35×** | sweep B stayed compute-bound (R_B>2) → boundary not probed |
| Google TPU v5e | `accel_tpu-xla.json` | 220.6 → 270.6 ms = **1.23×** | XLA deferred execution → R_B unreliable (reference value only) |

→ **Prediction 1 (lower residency raises latency) holds on all three devices**
(in direction; the magnitude is device-dependent, and the manuscript does not
predict it). **Prediction 2 (transfer exposed at R_B<1) is supported only by the
T4 sweep reaching points on both sides of R_B=1**; because the labels are deduced
from the rule, this is not an independent validation of θ_B, and it establishes
no per-device boundary value.

### Cause of the non-monotonicity around R_C≈1 (conclusion)

Latency decreases **monotonically with the number of offloaded layers (transfer
count) over the n_off≥2 range on all three devices**. The only departure is the
**fully resident point (R_C=1, n_off=0)**, which jumps above the trend only on the
A100 (+9 ms) and the TPU (+42 ms) and does not jump on the slower T4. The cause
was identified as a **measurement artifact**:

- R_C=1 is the **only run with a different structure**, because the offloading
  loop is skipped entirely (on the TPU it is a separately compiled XLA graph).
- At d=2048 the real memory signal is small on the fast devices, so the one-off
  compile and launch overhead of that point exceeds the remaining signal (on the
  slower T4 the signal is large enough that the ordering stays monotone).
- **Eager (NumPy) control experiment**: in the same sweep R_C=1 had the **lowest
  latency** (monotone) → confirming that the artifact arises in the accelerator
  execution/timing path, not in the workload logic.
- Added **one warm-up step (excluded from measurement)** to the harness → per-point
  compilation cost is excluded from future runs.

Only per-point means are stored (the Colab session's per-window raw records were
not retained).

## Reproducing on Colab (run it yourself)

```python
# Runtime → Change runtime type → select GPU (or TPU), then:
!git clone https://github.com/leemgs/orion.git
%cd orion/code
!pip -q install torch                 # for TPU: !pip -q install torch torch_xla
!python experiments/colab_regime_measurement.py
```

When it finishes, save the `[논문 붙여넣기용 요약]` (paper-paste summary) block
that it prints, together with the JSON it generates, under
`code/results/colab_probe/`.

## Local CPU validation (run in this repository)

`summary.json` / `records.jsonl` are the results of a CPU validation run on the
numpy backend (capacity transition 2.15×). They only confirm that the script
works; the GPU results are the actual measurements.

## Honest limitations

- The results above are a **directional proof-of-concept** on three accelerators
  (one device each, repeats within a single machine only). They do not replace a
  preregistered multi-platform, multi-machine campaign, strategy inversion,
  classifier accuracy, energy, or per-device boundary claims.
