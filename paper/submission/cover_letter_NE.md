# Cover letter — *Nature Electronics*

Dear Editors,

Please consider “Separating memory capacity from data movement in neural network inference” for publication as an Article in *Nature Electronics*.

**Why the electronics readership may care.** Inference is limited less by arithmetic than by moving weights, activations and key–value caches across the memory hierarchy: published energies span 0.16–1.6 pJ/bit (on-die SRAM), 3.9 pJ/bit (HBM2) and 20–40 pJ/bit (off-chip DRAM I/O). Designers trade capacity against link bandwidth, yet offloading results are hard to compare because their operating condition is unreported and common bandwidth ratios reuse the latency they explain.

**What the manuscript contributes.** An operating point has two independently measurable ratios: residency R_C = C_fast/W and overlap R_B = T_comp/T_transfer. Because compute and transfer are timed separately, R_B is non-circular. They also give a service-time lower bound, an energy floor E_move ≥ D_nr·e_bit and a reporting contract (Table 3) that lets a reader recompute both ratios and audit a published speed-up. For a designer the coordinate names the lever: below R_C = 0.5 capacity or compression must grow; above it, with R_B < 1, hiding the transfer needs B* = D/T_comp — for a 70-billion-parameter fp16 model on an H100, 209 GB/s in prefill but 106,758 GB/s in decode (a corrected projection), far above HBM3e.

**What was measured.** A bounded proof of concept: board-level NVML energy telemetry and fixed-policy offloading on an NVIDIA Tesla T4, probes on a host processor and three accelerators of two vendors, disk-streamed decoding, and released checkpoints of four model families (0.35–7.25 billion parameters). On one T4 board the three-constant law predicts held-out step energy with median error 5.8% (90th percentile 46.4%, maximum 131%) and prefill compute time with median 7.6%; tails are reported beside the median. An exploratory post hoc clock term lowers the held-out energy median to 4.0% and 90th percentile to 18.4% but awaits validation on new data. The offload boundary agrees in 59/59 points (a consistency check) and the extended batched grid reaches R_B = 1.34 at B·S = 24,576. Negative results are reported (the disk overlap prediction failed; a second package saved no energy). No device, circuit, silicon, package or HBM interface was fabricated or measured; raw records and code are released under the MIT licence at https://github.com/leemgs/orion.

**Prior submission history.** Earlier this work was submitted to *Nature Machine Intelligence* (`NATMACHINTELL-A26073965`) and declined editorially on 20 July 2026 without review, to *Nature Communications* (`NCOMMS-26-105117`, withdrawn 17 December 2026), and to *Nature Computational Science* (`NATCOMPUTSCI-26-5657`, declined editorially on 24 December 2026 without review). No presubmission enquiry was sent to *Nature*. The manuscript is not under consideration elsewhere.

**Declarations.** Traditional subscription route (no APC; no specific funding; no funder open-access mandate). The author declares no competing interests. AI assistants were used throughout: Anthropic Claude (Claude Code and the earlier claude.ai chat interface for text and reference checking) and OpenAI Codex; they wrote and revised code, analysis and text and ran the processor, disk-tier and T4 sessions through cloud sandboxes and the author's Kaggle account. This is disclosed in Methods; AI tools are not authors and the author is accountable.

Thank you.

Sincerely,

Geunsik Lim, Sungkyunkwan University (SKKU), Suwon, South Korea · leemgs@g.skku.edu · ORCID 0000-0003-1845-7132
