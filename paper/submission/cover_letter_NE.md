# Cover letter — *Nature Electronics*

Dear Editors,

Please consider the manuscript “Separating memory capacity from data movement in
neural network inference” for publication as an Article in *Nature Electronics*.
The work has not been submitted elsewhere and is not under consideration at
another journal. For transparency, we disclose its prior history: an earlier
version was submitted to *Nature Communications* (`NCOMMS-26-105117`) and
withdrawn by the author on 17 December 2026, and a subsequent version was
submitted to *Nature Computational Science* (`NATCOMPUTSCI-26-5657`) and
declined at the editorial stage on 24 December 2026 (06:07 KST) without
external review. In response, we have retargeted and restructured the
manuscript for *Nature Electronics*, added an explicitly analytical
hardware/energy context grounded in vendor datasheets and published circuit
energy measurements, expanded the uncertainty analysis, and added **measured
board-level GPU energy and a fixed-policy comparison on an NVIDIA Tesla T4**
(two independent sessions with raw per-window NVML energy/power records, plus a
Round-3 session with 1,020 raw per-window records covering a second T4
session, a T4×2 multi-board check, auxiliary counter cross-checks and a released
OPT-350M checkpoint offloaded layer by layer, plus a Round-4 session with 416
raw per-window records covering board-to-board interconnect, a second-package
layer shard against host-DRAM offloading, precision scaling, a released
OPT-1.3B checkpoint in prefill and decode, and a board DVFS/thermal sweep, plus
a Round-5 session with 516 raw per-window records that adds the host x86 CPU as
a second architecture, the released OPT-2.7B and OPT-6.7-billion-parameter
checkpoints resident and host-pinned, the remaining prefill/decode grid points,
batch and KV-cache sweeps, and an idle-power crossover law; and a Round-6
session pair (an earlier session whose decode steps ran without an effective
KV cache is archived and labelled after re-analysis found the runtime ignores
the `cache=` keyword; the corrected session on a verified cache path adds the
unified cross-architecture design law with leave-one-model-out errors, a
batched KV-cache decode grid that shows the weight-to-KV- dominated
step-time transition and the energy-per-token gain of batching, a second model
family, Qwen2.5-1.5B, a second-session repeat and the corrected re-measurement
of the Round-5 decode blocks; a TPU v5e-8 allocation stayed queued and is
recorded, and no host CPU energy is claimed), and a Round-7 pair of
preregistered kernels that (i) turn the in-window SM-clock series already
stored with every Round-4–6 window into a clock-aware dynamic-energy law
(dynamic energy per byte scaling as θ²; leave-one-model-out energy error
falls from 5.8/46.4/131.0% to 4.0/18.4/48.2% median/90th percentile/maximum,
with throughput shown to be clock-invariant on the power-capped board and no
residual temperature correlation), (ii) push the batched KV-cache grid on
OPT-1.3B fp16 to the 16 GB board's limit: two points at B·S = 24,576 tokens
are feasible (KV cache twice the weights, peak 13.22 GB) and eight larger
candidates failed with the CUDA out-of-memory message recorded verbatim, and
at the feasible maximum the synchronous overlap ratio reaches R_B = 1.34, so
the overlap boundary lies inside a single board, and (iii) add two new model
families measured out of sample — SmolLM2-1.7B through the full six-point
layout (logits exact; energy error 8.2% median and 37.8% maximum with θ²
against 68.6% maximum for the Round-6 form) and Mistral-7B-v0.3 (7.25 B,
grouped-query attention) as a resident anchor, whose host-pinned offload
could not be allocated on the 14.56 GiB board (recorded); the TPU v5e-8
allocation was still queued after six hours and no TPU data exist. Three
earlier Round-7 attempts wrote zero records and are archived. The
new energy measurement is board-level telemetry, not a chip-only or
HBM-interface measurement, and the manuscript states this evidence boundary
plainly. A Tesla P100 (HBM2) was requested for the second architecture; Kaggle
reported the P100 shape as retired and ran the session on T4×2, and host RAPL
domains were absent from the container, so neither HBM2 nor host-DRAM energy is
claimed.

**The problem and why it matters to the broad electronics readership.** Running
large neural networks is now limited less by arithmetic than by how data move
across the memory hierarchy — from on-die SRAM caches, through on-package
stacked DRAM such as high-bandwidth memory (HBM), to off-chip DRAM and
storage. That hierarchy is electronic: a 32-bit on-die SRAM read costs a few
picojoules, an off-chip DRAM access costs around a nanojoule, and a
contemporary HBM2 stack consumes about 3.9 pJ/bit; for a 70-billion-parameter
model in fp16 (140 GB of weights), one pass of the weights is bounded below by
roughly 4.4 J of movement energy even at the HBM2 reference, far above the
0.014–0.126 J of 32-bit arithmetic for the same 140 GFLOP. Yet reported gains
from offloading, caching and compression are hard to compare: the operating
condition of each measurement is usually unreported, and common bandwidth
ratios are circular, placing total step time in both the metric and the
outcome it is meant to explain.

**What the manuscript contributes.** It proposes a modelling and measurement
standard for the memory hierarchy rather than a benchmark result. An operating
point is described by two independently measurable, dimensionless ratios:
fast-memory residency, $R_C=C_{\mathrm{fast}}/W$, and compute–transfer
overlap, $R_B=T_{\mathrm{comp}}/T_{\mathrm{transfer}}$. The overlap ratio is
non-circular by construction because compute and transfer are timed
separately. A conservative service-time bound yields two floors that no
placement or scheduling policy can remove under five stated assumptions, the
same non-resident bytes imply an energy floor $E_{\mathrm{move}}\geq
D_{\mathrm{nr}}e_{\mathrm{bit}}$, and a minimal reporting contract (our Table 3)
lets any reader recompute both ratios and audit the denominator choices behind
a published speed-up. The coordinate is not tied to one model family: the same
audit applies to weights, key–value caches, embeddings, feature maps and
retrieval indices, and it connects naturally to in-memory and near-memory
computing, where reducing the volume of non-resident data movement is the same
objective.

**Electronics context added for this journal.** Our new Table 1 and Fig. 2
place weights-only fp16 footprints of 7, 70 and 405 billion parameters on four
vendor-reported memory configurations (NVIDIA H100 SXM, NVIDIA H200 SXM, AMD
Instinct MI300X and NVIDIA Jetson AGX Orin 64GB) and compare the movement
energy floor with arithmetic energy. All of these values are **analytical,
datasheet-level calculations**, not measurements made in this work; every
constant, source and retrieval date is committed in the repository, and the
manuscript labels these items as analytical in the text, captions and Methods.
The measured evidence itself is a deliberately bounded proof of concept: a
compiled pointer-chain probe on one server processor, layered-matrix sweeps on
three accelerators from two vendors (NVIDIA Tesla T4 and A100, Google TPU v5e),
GPT-2-medium decoding from a disk tier on one shared virtual machine, and two
preregistered Tesla T4 sessions that measured board-level energy with the NVML
cumulative counter and compared fixed offloading policies across the
$(R_C,R_B)$ coordinate (gross energy per bit: 21.6 pJ/bit for L2-resident
streaming, 30.8 pJ/bit for device-memory streaming, 449 pJ/bit for pinned
host-to-device copies at 12.4 GB/s; step energy 1.73 J at $R_C=0$ against
0.144 J fully resident). The Round-3 session reproduced the synthetic probe
(median point difference 0.2%), validated the NVML energy reading against the
trapezoidal power integral (median 100.4%) and the PCIe RX counter against
achieved bandwidth ($r=1.00$), ran two T4 boards concurrently (29.5 against
30.4 pJ/bit at 512 MiB), and offloaded the 24 decoder layers of the released
OPT-350M checkpoint: logits matched the resident forward exactly, residency
direction held for pageable (2.12×) and pinned synchronous (1.19×) staging, and
the movement increment exceeded the Eq. (6) floor for all 14 synchronous points
(1.5–316×). Additive errors were larger on the power-capped board (mean 14.8%,
maximum 22.1%) and overlapped pinned staging matched the resident latency
(0.98×) rather than strictly exceeding it; we report these outcomes and the
570–1590 MHz clock range plainly. The Round-4 session measured the design levers
behind the same ratios: a GPU0→GPU1 copy ran at 9.9 GB/s and 942.6 pJ/bit gross
against 12.3 GB/s for a pinned host copy; a 12/12 dual-package shard of
OPT-350M moved only the boundary activation and cut step latency to 83.7 ms
against 136.5 ms for synchronous pinned host staging (0.61×) and 108.7 ms for
one-board residency (0.77×), at 1.06× the host-staged and 1.33× the resident
step energy — the predicted energy saving did not appear and is reported as
such; fp16 storage halved decoder bytes (1209 to 605 MB), raised residency at
a fixed 512 MiB budget from 0.44 to 0.89 and moved offloaded $R_B$ from 2.20 to
0.63 with maximum logit deviation 0.032; OPT-1.3B resident decode cost 22.3 ms
and 1.45 J per token against 0.87 ms and 0.057 J in prefill, and all offloaded
decode points had $R_B$ 0.12–0.24 (exposed transfer), with exact logits. The
board power limit could not be changed in the container (recorded verbatim),
and a datasheet-level design map shows that a 70-billion-parameter model on an
80 GB package would need 828 GB/s to hide prefill transfer but 423,857 GB/s
for decode — far above HBM3e — so residency, not link bandwidth, is the lever
in decode. The Round-5 session measured a host CPU (memory bandwidth and OPT-350M
inference; no host RAPL, so no CPU energy), the 2.7B and 6.7B-class released
checkpoints resident and half host-pinned, the decode capacity-limited grid,
batch and KV-cache growth, and the idle-power floor that explains the
second-package energy loss; it showed that the datasheet-peak compute term of
our projection is four times optimistic while the transfer term is accurate to
5%, so the 70B decode threshold remains far above HBM3e even after correcting
by the measured factor. The measured host-pinned link costs 18–105× the
literature HBM2 energy per bit, and on-package HBM2 needs 0.44 J for one 14 GB
fp16 pass against 8–46 J over the host path. No device, circuit, silicon or
interposer was fabricated; these are
board-level measurements and analytical projections, labelled as such.

**What the evidence does and does not show.** The residency prediction is
directionally consistent on the processor, on all three accelerators (all 15
capacity-limited points exceed the fully resident run by 1.06–4.13×, and the
fastest-point comparison by 1.52–2.83×) and in both decoding sessions. The
preregistered overlap prediction failed and did not reproduce between
sessions in disk decoding, while pinned double buffering on the T4 matched the
ideal-overlap bound for transfer-dominated steps ($R_B<1$) and fell short near
$R_B\approx1$; we report both outcomes in full, alongside a cell-level
bootstrap of $R_B$ showing that 15/16 and 16/16 overlap labels are stable to
within-session resampling. We make no claim about production serving stacks,
models above 7.25 billion parameters, chip-level energy sensors, policy rankings
across production stacks, per-device boundary values or hardware-population
generalisation. A persistent archive DOI
is not yet assigned; the reviewed version is identified by the repository tag
`ne-review-2026-12-24-r7` and the exact commit, and all data and analysis code
are available during review at https://github.com/leemgs/orion (MIT licence).

**Why *Nature Electronics*.** The journal spans memory, digital circuits,
VLSI, neuromorphic systems and the commercial and industrial aspects of
electronics. This manuscript sits where those topics meet: it turns the
capacity and movement trade-offs of the memory hierarchy into an auditable
coordinate that memory architects, packaging and interconnect engineers, and
system builders can report consistently. Its principal reusable output is the
reporting contract and the energy/latency floors, not a single device number,
and we believe that serves the journal's broad, application-facing readership.

**Publishing route and declarations.** We intend to publish under the
traditional subscription route, which carries no article processing charge
(funding: none; no funder open-access mandate applies). The author declares no
competing interests. AI coding assistants (Anthropic Claude through Claude Code
and OpenAI Codex) were used throughout the project for code, text and analysis,
and executed the processor and language-model measurements in cloud sandbox
sessions; the earlier accelerator sweeps were run by the author, and the T4
energy/policy sessions (Rounds 2–7) were executed by an AI assistant
through the author's Kaggle account with the released scripts. This use, and
the provenance of every result, is disclosed in the Methods; AI tools are not
authors and the author is accountable for the work.

Thank you for considering this manuscript.

Sincerely,

Geunsik Lim
College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
