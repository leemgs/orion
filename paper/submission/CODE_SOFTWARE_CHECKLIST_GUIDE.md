# Code and Software Submission Checklist — answer sheet

This file holds the text to enter into the Nature Portfolio *Code and Software
Submission Checklist* (a smart PDF completed in Adobe Reader) for
"Separating memory capacity from data movement in neural network inference".
It mirrors the checklist's own fields, so each box can be filled by copying the
matching block. Everything below is verifiable in the repository; nothing is a
promise about future work.

Checklist version referenced: *Code and Software Submission Checklist*, Nature
Research, June 2017 (the version Nature Computational Science sends with
code-central submissions, as described in its 2022 editorial "Cracking the code
review process").

## Required content

| Checklist item | How it is satisfied | Where |
|---|---|---|
| Compiled standalone software and/or source code with version details | Python package `orion` plus the experiment scripts, tagged `ncs-review-2026-12-17`; the tag is the version of record for review | https://github.com/leemgs/orion |
| A small (simulated or real) dataset to demo the software | The committed measured records are themselves the demo data: 98 processor records, 360 two-tier decoding records, three per-point accelerator summaries, and the computed summaries | `code/results/cpu_probe/`, `code/results/disk_tier/`, `code/results/colab_probe/` |
| README with system requirements | Requirements table: Linux (tested Ubuntu 24.04, KVM guest); Python ≥ 3.9 (tested 3.11.18, 3.12.13); numpy ≥ 1.24 (tested 2.4.6 and 2.5.2), scipy ≥ 1.11, matplotlib ≥ 3.8, pytest ≥ 7.4; C11 compiler (`cc`, tested GCC 13.3) for the pointer-chain kernel; pdflatex + bibtex only to rebuild the PDFs; no non-standard hardware for analysis, figures or tests; a CUDA 12.x device (PyTorch ≥ 2.4) or TPU (`torch_xla`) only for re-measurement | `README.md` § "Reviewer guide: code and software checklist", item 1 |
| README with installation guide and typical install time | `pip install numpy scipy matplotlib pytest` (or `pip install -e ".[plot]"`); under two minutes with a warm pip cache, nothing is compiled | `README.md`, item 2 |
| README with a demo, its expected output and run time | `python experiments/analyze_disk_tier.py results/disk_tier/records.jsonl results/disk_tier/records_run2.jsonl --summary results/disk_tier/summary_two_sessions.json`; prints the E1–E5 JSON ending in `criteria_passed` (`E1 [true,true]`, `E2 [true,false]`, `E3 [false,false]`, `E4 [false,false]`); about 3 s. Second demo: `python experiments/reproduce_regime_map.py --output /tmp/regime_map.png`, prints `wrote /tmp/regime_map.png`, about 1 s | `README.md`, item 3 |
| README with instructions for use and reproduction | One command per manuscript output (Table 1, Fig. 1, Fig. 2, Supplementary Tables 1–3, both PDFs) with run times; re-measurement commands and their hardware requirements | `README.md`, item 4 |

## Additional information

| Checklist item | Entry |
|---|---|
| Licence | MIT (OSI-approved), file `LICENSE` in the repository root; also named in the manuscript's Code availability statement |
| Link to the code in an open-source repository | https://github.com/leemgs/orion (`ncs-review-2026-12-17`) |
| Digital object identifier | None yet. The exact reviewed commit is identifiable by that tag; a Zenodo deposit of the same tag is the author's next step and would be cited in Code availability |
| Where the code's functionality (pseudocode) is described | **Online Methods** of the manuscript (definitions, classifier rule, bound, timing procedures) and `code/README.md`; the executable definitions are `code/orion/ratios.py` (R_C, R_B, labelling) and `code/orion/lower_bound.py` (service-time bound) |

## Notes for the editor, if a comments box is available

- The simulated backend (`code/experiments/simulated_backend.py`) exists only to
  test the analysis pipeline; every number in the manuscript comes from measured
  records, and the simulated path is labelled wherever it can be run.
- Accelerator raw per-window records were not retained; the per-point summaries
  that are retained are listed in Supplementary Table 3, and the harness that
  produced them is released so the runs can be repeated on review hardware.
- The two-tier decoding experiment can be repeated only with the GPT-2 medium
  weights downloaded separately (public checkpoint, not redistributed here).

## Files to attach when the checklist asks for a zip

`python paper/submission/build_package.py` writes
`orion_NatureComputationalScience_submission.zip`, which already contains the
LaTeX sources, the compiled manuscript and Supplementary Information, the cover
letter and both figures. The code itself is best pointed to by repository URL
and tag rather than re-zipped, because the checklist allows a link where
reviewers can reach all required content.
