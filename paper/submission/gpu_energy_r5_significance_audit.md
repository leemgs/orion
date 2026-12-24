# Round-4 review §3.3 / §4 sentence-by-sentence audit for Round 5

Source: `NE-review-round4-orion.md` (2026-12-24). Classification:
**M** = measurable in this environment and preregistered in
`gpu_energy_r5_protocol.md`; **L** = literature / analytical quantification
(clearly labelled, not a measurement); **H** = hardware limitation (cannot be
fabricated or measured here; stated honestly); **X** = external (author or
platform action, not a measurement).

| ID | Round-4 statement | Class | Round-5 response | Block |
|---|---|---|---|---|
| S1 | ① packaging/interconnect economics: board-to-board link vs host | M + L | Measured T4 links combined with Horowitz/O'Connor/datasheet energies into an energy-versus-bandwidth-density boundary for one 7 B fp16 weight pass | Y5 |
| S2 | …latency/energy gain–loss of the second-package shard | M | Closed-form idle-power-floor crossover law fitted and evaluated on the committed Round-4 X2 records with the measured per-board idle power | Y4c, Y4-H2 |
| S3 | ② precision = bit-width is a circuit/architecture lever | M | fp16 scaled to 2.7 B and 7 B-class checkpoints; the missing OPT-1.3B fp16 resident prefill timing point measured | Y2, Y3a |
| S4 | ③ industrial scale: 1.3 B measured + 7 B/70 B analytical thresholds | M | Measured `opt-2.7b` and `Qwen2.5-7B` (or fallback) prefill/decode and offload; projection error vs the X6 formula reported | Y2 |
| S5 | …decode needs 88× HBM3e (design insight) | M + L | 7 B-class measured decode/prefill and offloaded R_B compared with the X6 projection; 70 B remains labelled projection | Y2, Y5 |
| S6 | ④ board DVFS/thermal breaks the static roofline | M | Batch B∈{1,2,4,8} and KV-cache length 128–2048 movement of (R_C, R_B) and J/token measured | Y4a, Y4b |
| S7 | no device/circuit/silicon/interposer result | H | No fabrication claimed; circuit/packaging literature linked quantitatively | Y5 |
| S8 | no second-architecture measurement | M | Kaggle TPU v5e-8 allocation attempt recorded; x86 host CPU of the same runtime measured (CPU model, threads, host DRAM bandwidth, OPT-350M CPU latency); CPU energy not measurable (no host RAPL) stated | TPU cap, Y1 |
| S9 | industrial scale (7 B/70 B) still projection | M (7 B) / L (70 B) | 7 B-class measured; 70 B projection kept and labelled | Y2, Y5 |
| S10 | therefore 3.5 not 4.0 | — | Re-scored in `NE-review-round5-orion.md` | review |

## Round-4 §4 remaining limits

| ID | Limit | Class | Round-5 action |
|---|---|---|---|
| L1 | HBM2 / second architecture not measured (P100 retired) | H + M substitute | TPU v5e-8 attempt recorded; x86 CPU second architecture measured; HBM2 3.9 pJ/bit cited as literature only |
| L2 | no device/circuit/silicon/interposer; X6 is a datasheet projection | H + L | kept; energy-versus-bandwidth boundary separates measured and literature columns |
| L3 | board-level NVML only; no host RAPL; no chip/GDDR decomposition | H | host RAPL presence re-checked and recorded verbatim; CPU energy not reported |
| L4 | power limit not modifiable (60–70 W, Insufficient Permissions) | H | re-attempted and recorded verbatim |
| L5 | two protocol gaps: timed fp16 resident prefill; decode f<0.5 | M | Y3a measures the fp16 resident prefill point; Y3b measures decode sync f∈{0,0.25,0.5,0.75}, overlap f∈{0.25,0.5} |
| L6 | largest measured model 1.32 B; 7 B/70 B projections | M | Y2 measures 2.7 B and 7 B-class checkpoints and reports projection error |
| L7 | archive DOI requires the author's deposit | X | not fabricated; metadata updated only |
| L8 | CI `workflows` permission | X | unchanged, documented |
| L9 | portal submission decision (`mts-natelectron.nature.com`) | X | not performed |
| L10 | temporary Kaggle token cleanup | X | `pickle-orion-ne-r5-20261224` expired in the UI and `KAGGLE_API_TOKEN` deleted at the end (existing `pickle-vigil-2nd-family-20261221` and `KAGGLE_AUTH_CODE` untouched) |
