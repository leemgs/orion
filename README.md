# ORION

**Separating memory capacity from data movement in neural network inference**

ORION is an analytical formulation and open measurement protocol for describing
hierarchical-memory operating points with two dimensionless ratios:
**R_C** (fast-memory capacity / active working set) and **R_B** (isolated compute
time / compulsory-transfer time). The submitted evidence is deliberately
limited to synthetic proof-of-concept measurements on one CPU and three
accelerators of two vendors. It does not establish population-level accelerator
generality, policy rankings, or sharp regime transitions.

Target journal: **Nature Electronics** (Article, traditional
subscription route: no article processing charge). See
[paper/README.md](paper/README.md) for the build, evidence boundary, and final
author checks.

---

## Repository Structure

The repository is organized into three areas for easier maintenance.

| Directory | Contents | Documentation |
|-----------|----------|---------------|
| [`code/`](code/) | ORION measurement framework and scripts for reproducing the paper's results (Python) | [code/README.md](code/README.md) |
| [`paper/`](paper/) | Nature Electronics manuscript, supplementary information, figures, references, and build scripts | [paper/README.md](paper/README.md) |
| [`ppt/`](ppt/) | Presentation materials (Korean and English slides, including the earlier NCS presentation) | — |

---

## Quick Start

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
python -m pytest tests -q                      # optional, 10 s, 50 passed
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

### 4. Instructions for use

Each number, table and figure in the article is regenerated from the committed
records by one command (all paths from the repository root):

| Output | Command | Run time |
|---|---|---|
| Table 1 (accelerator comparison) and the macros quoted in the text | `python code/experiments/export_paper_results.py` | < 1 s |
| Table 2 (reporting contract) | typeset directly in `paper/section/060_discussion.tex` | — |
| Fig. 1 (analytical regime map) | `python code/experiments/reproduce_regime_map.py` | ~1 s |
| Table 1 (hardware context) and Fig. 2 (analytical) | `python code/experiments/hardware_context.py` | < 1 s |
| R_B bootstrap uncertainty macros | `python code/experiments/rb_uncertainty.py` | < 1 s |
| Fig. 2 and the two-tier macros | `python code/experiments/export_disk_tier.py` (after `analyze_disk_tier.py`, above) | ~1 s |
| Supplementary Table 2 (threshold sensitivity) | `python code/experiments/threshold_sensitivity.py --export` | < 1 s |
| Supplementary Table 1 (processor points) | `python code/experiments/export_paper_results.py` | < 1 s |
| Supplementary Table 3 (per-point accelerator values) | `python code/experiments/export_paper_results.py` | < 1 s |
| Both PDFs | `cd paper && ./run.sh` (needs LaTeX) | ~40 s |

Re-measuring instead of re-analysing:

```bash
python code/experiments/cpu_hierarchy_probe.py --c-fast-mib 48   # pointer chain, one CPU
python code/experiments/colab_regime_measurement.py     # auto-detects CUDA / TPU / CPU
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
  `ne-review-2026-12-24` for the version accompanying the manuscript. No
  archive DOI is claimed at submission.
- **Description of the code's functionality**: the Online Methods and
  `code/README.md` give the algorithm; the ratio and labelling definitions in
the text are the ones `code/orion/ratios.py` implements, and the bound is
  `code/orion/lower_bound.py`.


## Current submission state

The review package is evidence-aligned: the manuscript reports the committed
CPU pointer-chain and layered-matrix measurements and three accelerator summary
runs, while the regime map is explicitly analytical. Reported values are
exported from committed JSON/JSONL records; the simulated path is used only for
software testing. Accelerator summaries are not raw event traces or independent
hardware replicates.

The target is *Nature Electronics* (Article, traditional subscription route).
The verified format is within the journal limits (checked against
nature.com/natelectron on 2026-12-24): 3,472 body words (≤ 3,500, excluding
abstract, Methods, references and legends), a 149-word unreferenced abstract
(≤ 150), 6 display items (≤ 6: Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3,
Table 3) and 50 references (guideline ≤ 50). The built review package is the
32-page `paper/main.pdf` and the 6-page `paper/supplementary.pdf`. Figure
lettering is 5.7-6.5 pt at the printed size (NE asks for 5-7 pt).

The electronics context added for NE is explicitly analytical, not measured:
Table 1 and Fig. 2 are computed from vendor datasheets (NVIDIA H100/H200,
AMD MI300X, NVIDIA Jetson AGX Orin) and published per-bit/per-operation energy
estimates (Horowitz 2014; O'Connor et al. 2017), with all constants and sources
in `code/results/hardware_context/hardware_tiers.json`. The measured evidence
boundary is unchanged: one CPU, three single-session accelerator summary runs,
and two two-tier decoding sessions on one shared virtual machine.

Run the release checks from the repository root:

```bash
python -m pytest code/tests -q
python paper/check_submission.py
cd paper && ./run.sh
```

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
`code/results/cpu_probe/`, `code/results/colab_probe/` and
`code/results/disk_tier/`. The last directory also holds the θ_C threshold
sensitivity recomputation (`threshold_sensitivity.json`), regenerated from the
committed two-tier records by `code/experiments/threshold_sensitivity.py`
(Supplementary Table 2); it is a re-analysis, not a new measurement. The public
repository is the review-time data and code location; no unassigned archive DOI
is claimed. Before journal upload, the corresponding author should archive the
exact submitted commit in a persistent repository if required and add the
resulting DOI consistently to the manuscript and documentation.

The repository is released under the MIT License (see [`LICENSE`](LICENSE)).
At acceptance, select the **Traditional subscription** publishing route (₩0
article processing charge) rather than Gold open access.

## Submission responsibility

Automated checks cannot establish novelty or guarantee acceptance. The
corresponding author must verify author metadata, declarations, article type,
and the journal's current portal requirements, and must visually inspect both
PDFs before submission. The principal known limitation remains the deliberately
stated small, synthetic, non-replicated evidence boundary.
