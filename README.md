<p align="center">
  <img src="assets/repo-logo.svg" alt="orion logo" width="100%">
</p>

# ORION

**Separating memory capacity from data movement in neural network inference**

ORION is an analytical formulation and open measurement protocol for describing
hierarchical-memory operating points with two dimensionless ratios:
**R_C** (fast-memory capacity / active working set) and **R_B** (isolated compute
time / compulsory-transfer time). The submitted evidence is deliberately
limited to proof-of-concept measurements on one CPU, three accelerators of two
vendors, a disk-decoding model and board-level energy telemetry on one Tesla
T4 board with cross-device residency probes (fixed-policy comparison on the
same T4). It does not establish
population-level accelerator generality, policy rankings across production
stacks, or sharp regime transitions.

Target journal: **Nature Electronics** (Article, traditional
subscription route: no article processing charge). See
[paper/README.md](paper/README.md) for the build, evidence boundary, and final
author checks.

---

## Repository Structure

The repository is organized into three main areas (code, paper, slides), plus notebooks and CI.

| Directory | Contents | Documentation |
|-----------|----------|---------------|
| [`code/`](code/) | ORION measurement framework and scripts for reproducing the paper's results (Python) | [code/README.md](code/README.md) |
| [`paper/`](paper/) | Nature Electronics manuscript, supplementary information, figures, references, and build scripts | [paper/README.md](paper/README.md) |
| [`ppt/`](ppt/) | Presentation materials (Korean and English slides, including the earlier NCS presentation) | — |
| [`notebooks/`](notebooks/), [`handoff/`](handoff/) | Colab notebook for the preregistered campaign (`orion_prereg_colab.ipynb`) and the Kaggle/Colab/local accelerator hand-off notebook (`Orion_Handoff_Kaggle.ipynb`) | [paper/submission/RUN_STEPS.md](paper/submission/RUN_STEPS.md) |
| [`.github/workflows/desk-reject.yml`](.github/workflows/desk-reject.yml) | CI on push/PR: `paper/check_submission.py`, LaTeX build with `paper/run.sh`, `paper/check_build.py --references`, and `pytest` in `code/` | — |

Root files: `LICENSE` (MIT), `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`, and the
two upload archives written by `paper/submission/build_package.py`
(`NE_upload_files.zip`, `orion_NatureElectronics_submission.zip`). Correction records
(for example the off-chip DRAM 20–40 pJ/bit correction, with the historical
preregistered protocols preserved unmodified) are in
[`paper/submission/ERRATA.md`](paper/submission/ERRATA.md).

---

## Quick Start

- **Visual evidence guide (dashboards, ratio framework, T4 anchor, all figures)** → [docs/README.md](docs/README.md)
- **Paper build instructions, submission strategy, and journal priorities** → [paper/README.md](paper/README.md)
- **Result reproduction and code usage** → [code/README.md](code/README.md)

## Reviewer guide: code and software checklist

This section answers, in the order of the Nature Portfolio *Code and Software
Submission Checklist*, the four items that checklist asks a README to cover.
Every command below except `git clone` and `pip install` runs offline against
the committed records or the released code; none of them needs network access.

### 1. System requirements

| Item | Requirement |
|---|---|
| Operating system | Linux (tested: Ubuntu 24.04 in CI, and a KVM guest with a 6.18 kernel). The CPU and analysis paths use only POSIX file I/O and are expected to work on macOS and Windows; the `O_DIRECT` two-tier harness is Linux-specific. |
| Python | ≥ 3.9; tested with 3.11.18 and 3.12.13 |
| Python packages (`code/requirements.txt`) | numpy ≥ 1.24 (tested 2.4.6, 2.5.2), scipy ≥ 1.11, matplotlib ≥ 3.8 (figures), pytest ≥ 7.4 (tests) |
| Compiler | a C11 compiler available as `cc` for the pointer-chain kernel (tested GCC 13.3) |
| LaTeX (only to rebuild the PDFs) | `pdflatex` and `bibtex` with booktabs, tabularx, lineno, natbib, tikz (TinyTeX is enough) |
| Non-standard hardware | none for the analysis, the figures or the tests. Re-measuring the accelerators needs a CUDA 12.x device (PyTorch ≥ 2.4 — see `code/requirements.txt` for the pinned set) or a TPU with `torch_xla`; `pynvml` and Nsight Compute are needed only for live HBM counters. The GPT-2 medium weights used by the two-tier experiment are a standard public download and are not shipped here. |
| Disk | < 100 MB for the repository and its records; about 1.5 GB if the two-tier experiment is re-measured (model weights plus block files) |

### 2. Installation guide

```bash
git clone https://github.com/leemgs/orion.git
cd orion/code
pip install numpy scipy matplotlib pytest      # or: pip install -e ".[plot]"
python -m pytest tests -q                      # optional, ~40 s, 111 passed, 3 skipped
```

Typical install time on a normal desktop computer: under two minutes with a warm
pip cache, since nothing is compiled; add TeX Live only if the PDFs are rebuilt.

### 3. Demo

Run the analysis of the two committed two-tier sessions and print its criteria:

```bash
cd code
python experiments/analyze_disk_tier.py \
  results/disk_tier/records.jsonl results/disk_tier/records_run2.jsonl \
  --summary results/disk_tier/summary_two_sessions.json
```

Expected output: the JSON summary of criteria E1–E5 for both sessions, ending
with `"criteria_passed"` showing `E1: [true, true]`, `E2: [true, false]`,
`E3: [false, false]`, `E4: [false, false]` — the supported residency prediction
and the unsupported overlap prediction reported in the paper. Expected run
time: about 3 s on a normal desktop computer.

A second, self-contained demo regenerates the analytical regime map (Fig. 1)
from the released constants and needs no data:

```bash
python experiments/reproduce_regime_map.py --output /tmp/regime_map.png
```

Expected output: one line, `wrote /tmp/regime_map.png`, in about 1 s.

A third demo re-analyses the two committed T4 GPU-energy sessions (no GPU
needed) and rewrites the summaries and LaTeX macros:

```bash
python code/experiments/analyze_gpu_energy.py
```

Expected output: four `wrote …` lines (summary JSON, macros, two supplementary
table bodies), in under 1 s.

### 4. Instructions for use

Each number, table and figure in the article is regenerated from the committed
records by one command (all paths from the repository root):

| Output | Command | Run time |
|---|---|---|
| Table 2 (accelerators), text macros, Supplementary Tables 1 and 3 | `python code/experiments/export_paper_results.py` | < 1 s |
| Table 1 (hardware context and the measured T4 anchor), Fig. 2 and macros | `python code/experiments/hardware_context.py` | < 1 s |
| Fig. 1 (measured design law), macros, Supplementary Tables 23–27 | `python code/experiments/analyze_gpu_energy_r6.py` then `python code/experiments/analyze_gpu_energy_r7.py` | ~3 s |
| Table 3 (reporting contract) | typeset directly in `paper/section/025_topical_sections.tex` | — |
| R_B bootstrap uncertainty macros | `python code/experiments/rb_uncertainty.py` | < 1 s |
| Supplementary Table 31 (diagnostic robustness) and macros | `python code/experiments/robustness_diagnostics.py` | ~2 s |
| Fig. 3 and the two-tier macros | `python code/experiments/export_disk_tier.py` (after `analyze_disk_tier.py`, above) | ~1 s |
| Supplementary Table 2 (threshold sensitivity) | `python code/experiments/threshold_sensitivity.py --export` | < 1 s |
| Table 2 Kaggle T4 rows, Supplementary Tables 4–5, GPU-energy macros | `python code/experiments/analyze_gpu_energy.py` then `python code/experiments/export_paper_results.py` | < 1 s |
| Both PDFs | `cd paper && ./run.sh` (needs LaTeX) | ~40 s |

Re-measuring instead of re-analysing:

```bash
python code/experiments/cpu_hierarchy_probe.py --c-fast-mib 48   # pointer chain, one CPU
python code/experiments/colab_regime_measurement.py     # auto-detects CUDA / TPU / CPU
python code/experiments/gpu_energy_probe.py --session s3 --outdir /tmp/gpu_energy   # NVML energy probe, CUDA GPU
```

The first command re-measures the processor over 14 working sets with seven
trials each; its run time is machine-dependent (several minutes on a shared
virtual machine), it needs a C11 compiler as `cc`, and `--c-fast-mib` supplies
the fast-tier size when the Linux sysfs entry is unavailable. Both commands
write new JSON records; exact numbers are machine-dependent, and the two-tier
decoding harness needs the GPT-2 medium weights (see
`code/results/disk_tier/README.md`).

### Additional information

- **Licence**: MIT (`LICENSE`), an OSI-approved licence.
- **Repository and version**: https://github.com/leemgs/orion, tag
  `ne-review-2026-12-31` for the version accompanying the manuscript. No
  archive DOI is claimed at submission. Corrections to analysis constants and
  records are documented in [`paper/submission/ERRATA.md`](paper/submission/ERRATA.md).
- **Description of the code's functionality**: the Online Methods and
  `code/README.md` give the algorithm; the ratio and labelling definitions in
the text are the ones `code/orion/ratios.py` implements, and the bound is
  `code/orion/lower_bound.py`.


## Current submission state

The review package is evidence-aligned: the manuscript reports the committed
CPU pointer-chain and layered-matrix measurements, three legacy accelerator
summary runs, and two preregistered Tesla T4 sessions with raw per-window NVML
energy/power records and a fixed-policy comparison, plus a preregistered Round-3
T4 session (1,020 raw per-window records) with auxiliary counter cross-checks,
T4×2 multi-board concurrency, float16/float32 sensitivity and offloading of the
released OPT-350M checkpoint, and a Round-4 T4 session (416 raw per-window
records) with the GPU0→GPU1 interconnect microbenchmark, a second-package
layer shard against host-DRAM offloading, precision scaling (fp32/fp16/bf16/
weight-only int8), the released OPT-1.3B checkpoint in prefill and decode and
a board DVFS/thermal sweep, and a Round-5 session (516 raw per-window records)
with the host x86 CPU as a second architecture, the released OPT-2.7B and
OPT-6.7B-class checkpoints resident and host-pinned, the two Round-4 protocol
gaps closed, batch and KV-cache sweeps and the idle-power crossover law, and a
Round-6 session pair (a first session whose decode steps ran without a KV cache
— a renamed keyword silently ignored by the runtime — is archived and labelled;
a corrected session on an auto-detected cache path holds the unified design-law
analysis, the batched KV-cache decode grid on OPT-1.3B fp16, Qwen2.5-1.5B as a
second model family, a second-session repeat and the corrected re-measurement
of the Round-5 decode blocks), and a Round-7 pair of kernels (session `r7_z2b`:
batched KV-cache boundary grid on OPT-1.3B fp16 to B·S = 24,576 tokens — two
feasible points, synchronous R_B = 1.34, eight CUDA OOM candidates recorded
verbatim; session `r7_z3d`: SmolLM2-1.7B third model family through the full
six-point layout with an out-of-sample test and Mistral-7B-v0.3 as a larger
resident anchor whose host-pinned offload OOM is recorded) together with an
analysis-only clock-aware dynamic-energy law ($\theta^2$ DVFS term on the
committed Round-4–6 in-window clock series; three failed Round-7 attempts with
zero records are archived), while the hardware-context map and the
interconnect design map are explicitly analytical. Reported values are exported from committed JSON/JSONL
records; the simulated path is used only for software testing. Diagnostics
recomputed from those records (sign-test sensitivity and bootstrap intervals of
the design-law error tail, Supplementary Table 31) and the erratum record
(`paper/submission/ERRATA.md`; historical preregistered protocols preserved
unmodified) accompany the data. The legacy
accelerator summaries are not raw event traces or independent hardware
replicates; the T4 energy probe is board-level telemetry (not a chip-only or
HBM-interface measurement) on one GPU model. A Tesla P100 (HBM2) was requested
and Kaggle retired the shape in favour of T4×2, and host RAPL was absent; no
HBM2 or host-DRAM energy is claimed, no silicon was fabricated, and the board
power limit could not be changed in the container.

The target is *Nature Electronics* (Article, traditional subscription route).
The verified format is within the journal limits (checked against
nature.com/natelectron on 2026-12-24; updated 2026-12-31): 3,487 body words (≤ 3,500, excluding
abstract, Methods, references and legends), a 150-word unreferenced abstract
(≤ 150), 6 display items (≤ 6: Fig. 1 design law, Table 1 hardware context,
Fig. 2 hardware context, Table 2 accelerators, Fig. 3 disk tier, Table 3 reporting
contract) and 50 references (guideline ≤ 50). The rebuilt review package is the
`paper/main.pdf` and the `paper/supplementary.pdf` (Tectonic-XeTeX build; 2026-12-31). Figure
lettering is 5.7-6.5 pt at the printed size (NE asks for 5-7 pt).

The electronics context added for NE is analytical with one clearly labelled
measured anchor: the analytical rows of Table 1 and bars of Fig. 2 are computed
from vendor datasheets (NVIDIA H100/H200, AMD MI300X, NVIDIA Jetson AGX Orin)
and published per-bit/per-operation energy estimates (Horowitz 2014; O'Connor
et al. 2017), with all constants and sources in
`code/results/hardware_context/hardware_tiers.json`. Beside them, Table 1 and
Fig. 2 carry the measured Tesla T4 board anchor from the committed records
(NVML capacity 16.1 GB; 512 MiB stream 277.2 GB/s at 30.8 pJ/bit board gross,
16.2 pJ/bit incremental; host-pinned 410 pJ/bit; PCIe peer copy 943 pJ/bit;
resident checkpoint weight bytes). The measured evidence
boundary is: one CPU, three legacy single-session accelerator summary runs, two
two-tier decoding sessions on one shared virtual machine, and two preregistered
Tesla T4 sessions with board-level NVML energy telemetry and a fixed-policy
comparison (`code/results/gpu_energy/`; protocol
`paper/submission/gpu_energy_protocol.md`), the Round-3 T4 session with
auxiliary counters, two-board concurrency and OPT-350M checkpoint offloading
(`code/results/gpu_energy_r3/`; protocol
`paper/submission/gpu_energy_r3_protocol.md`), and the Round-4 T4 session with
interconnect, second-package, precision, OPT-1.3B prefill/decode and board DVFS
measurements (`code/results/gpu_energy_r4/`; protocol
`paper/submission/gpu_energy_r4_protocol.md`), and the Round-5 session with the
host x86 CPU, OPT-2.7B/OPT-6.7B-class checkpoints, decode gap fill, batch,
KV-cache and idle-power measurements (`code/results/gpu_energy_r5/`; protocol
`paper/submission/gpu_energy_r5_protocol.md`; the TPU v5e-8 capability kernel
stayed queued without allocation, recorded), the Round-6 sessions
(`code/results/gpu_energy_r6/`; protocol
`paper/submission/gpu_energy_r6_protocol.md` with its post-session correction
and amendment: the first session's decode records are archived and excluded
because `transformers` 5.20.2 accepts and ignores `cache=`; the corrected
session records are `records_r6b_t4.jsonl`), and the Round-7 sessions
(`code/results/gpu_energy_r7/`: `records_r7_z2b.jsonl` 40 and
`records_r7_z3d.jsonl` 80; protocol
`paper/submission/gpu_energy_r7_protocol.md` with three pre-re-run amendments;
three failed attempts archived with zero records; the TPU v5e-8 kernel was
still queued after 6 h, recorded).

Run the release checks from the repository root:

```bash
python -m pytest code/tests -q
python paper/check_submission.py
cd paper && ./run.sh
python check_build.py              # post-build audit (overfull boxes, references, citations)
python check_build.py --references # additionally checks DOI/arXiv registration (needs network)
python check_aip.py                # dry run of the single-file (AIP-stage) TeX conversion
```

`./run.sh --submission` builds the same PDFs with the `url={...}` fields stripped
from `reference-data.bib` (the file is restored afterwards).

The build produces the line-numbered review manuscript (`paper/main.pdf`) and
standalone Supplementary Information (`paper/supplementary.pdf`). Exact CPU
timings are machine-dependent; regenerating the checked-in numerical macros is
only appropriate after intentionally replacing the corresponding measurement
records.

To assemble the upload archives from the built PDFs (run `paper/run.sh` first):

```bash
python paper/submission/build_package.py
```

This writes `NE_upload_files.zip` (flat portal upload set) and
`orion_NatureElectronics_submission.zip` (review package with sources) at the
repository root.

## Evidence and availability

Raw records and machine-readable summaries are version controlled in
`code/results/cpu_probe/`, `code/results/colab_probe/`,
`code/results/disk_tier/` and `code/results/gpu_energy/` (raw per-window NVML
energy/power records of the two T4 sessions). Archive metadata
(`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`) is included at the root for
a persistent deposit. The last directory also holds the θ_C threshold
sensitivity recomputation (`threshold_sensitivity.json`), regenerated from the
committed two-tier records by `code/experiments/threshold_sensitivity.py`
(Supplementary Table 2); it is a re-analysis, not a new measurement. The
diagnostic robustness summary (`code/results/diagnostics/robustness_diagnostics.json;
Supplementary Table 31) is likewise a re-analysis of the committed records
(`code/experiments/robustness_diagnostics.py`). The public
repository is the review-time data and code location; no unassigned archive DOI
is claimed. Before journal upload, the corresponding author should archive the
exact submitted commit in a persistent repository if required and add the
resulting DOI consistently to the manuscript and documentation. Records were
not altered to fit a claim; corrections are listed in
[`paper/submission/ERRATA.md`](paper/submission/ERRATA.md).

The repository is released under the MIT License (see [`LICENSE`](LICENSE)).
At acceptance, select the **Traditional subscription** publishing route (₩0
article processing charge) rather than Gold open access.

## Submission responsibility

Automated checks cannot establish novelty or guarantee acceptance. The
corresponding author must verify author metadata, declarations, article type,
and the journal's current portal requirements, and must visually inspect both
PDFs before submission. The principal known limitation remains the deliberately
stated small, synthetic, non-replicated evidence boundary.
