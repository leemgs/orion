# ORION

**Separating memory capacity from data movement in neural network inference**

ORION is an analytical formulation and open measurement protocol for describing
hierarchical-memory operating points with two dimensionless ratios:
**R_C** (fast-memory capacity / active working set) and **R_B** (isolated compute
time / compulsory-transfer time). The submitted evidence is deliberately
limited to synthetic proof-of-concept measurements on one CPU and three
accelerators of two vendors. It does not establish population-level accelerator
generality, policy rankings, or sharp regime transitions.

Target journal: **Nature Computational Science** (Article, traditional
subscription route: no article processing charge). See
[paper/README.md](paper/README.md) for the build, evidence boundary, and final
author checks.

---

## Repository Structure

The repository is organized into three areas for easier maintenance.

| Directory | Contents | Documentation |
|-----------|----------|---------------|
| [`code/`](code/) | ORION measurement framework and scripts for reproducing the paper's results (Python) | [code/README.md](code/README.md) |
| [`paper/`](paper/) | Nature Computational Science manuscript, supplementary information, figures, references, and build scripts | [paper/README.md](paper/README.md) |
| [`ppt/`](ppt/) | Presentation materials (Korean and English slides, including the NCS presentation) | — |

---

## Quick Start

- **Paper build instructions, submission strategy, and journal priorities** → [paper/README.md](paper/README.md)
- **Result reproduction and code usage** → [code/README.md](code/README.md)

## Current submission state

The review package is evidence-aligned: the manuscript reports the committed
CPU pointer-chain and layered-matrix measurements and three accelerator summary
runs, while the regime map is explicitly analytical. Reported values are
exported from committed JSON/JSONL records; the simulated path is used only for
software testing. Accelerator summaries are not raw event traces or independent
hardware replicates.

The target is *Nature Computational Science* (Article, traditional
subscription route). The verified format is within the journal limits:
2,599 body words (≤ 3,500, excluding abstract, Methods, references and
legends), a 150-word unreferenced abstract (≤ 150), 4 display items (≤ 6) and
46 references (guideline ≤ 50). The built review package is the 27-page
`paper/main.pdf` and the 4-page `paper/supplementary.pdf`.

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

This writes `NCS_upload_files.zip` (flat portal upload set) and
`orion_NatureComputationalScience_submission.zip` (review package with
sources) at the repository root.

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
