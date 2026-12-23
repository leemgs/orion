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
energy measurements, and expanded the uncertainty analysis. We have **not**
added new hardware or power measurements, and the manuscript states this
evidence boundary plainly.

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
and GPT-2-medium decoding from a disk tier on one shared virtual machine.

**What the evidence does and does not show.** The residency prediction is
directionally consistent on the processor, on all three accelerators (all 15
capacity-limited points exceed the fully resident run by 1.06–4.13×, and the
fastest-point comparison by 1.52–2.83×) and in both decoding sessions. The
preregistered overlap prediction failed and did not reproduce between
sessions; we report this negative result in full, alongside a cell-level
bootstrap of $R_B$ showing that 15/16 and 16/16 overlap labels are stable to
within-session resampling. We make no claim about production serving stacks,
models of billions of parameters, measured power, policy rankings, per-device
boundary values or hardware-population generalisation. A persistent archive DOI
is not yet assigned; the reviewed version is identified by the repository tag
`ne-review-2026-12-24` and the exact commit, and all data and analysis code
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
sessions; the accelerator measurements were run by the author. This use, and
the provenance of every result, is disclosed in the Methods; AI tools are not
authors and the author is accountable for the work.

Thank you for considering this manuscript.

Sincerely,

Geunsik Lim
College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
