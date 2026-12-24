# ORION manuscript

This directory contains the **Nature Electronics** (Article)
submission sources for **“Separating memory capacity from data movement in
neural network inference.”** The submission is intentionally scoped to an
analytical formulation plus a proof of concept measured on one CPU and three
accelerators of two vendors (NVIDIA Tesla T4, NVIDIA A100, Google TPU v5e). It
does not claim per-device boundary values or cross-workload validation.

Publishing route: **traditional subscription** — no article processing charge.
(The Gold open-access option costs £9,390/$12,850/€10,850 and is not selected:
the author's constraint is zero cost at acceptance.)

## What the target journal requires (verified 2026-12-24)

From `nature.com/natelectron/content`, `.../submission-guidelines`,
`.../submission-guidelines/initial-formatting`,
`.../submission-guidelines/aip-and-formatting`,
`.../submission-guidelines/publishing-options` and
`.../editorial-policies` and `.../editorial-policies/ai`:

| Item | Nature Electronics, Article | This manuscript |
|---|---|---|
| Main text | typically up to 3,500 words, excluding abstract, Methods, references, figure legends | 3,497 words |
| Abstract | approximately 150 words, unreferenced | 147 words |
| Display items | up to 6 figures and/or tables | 6 (Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3, Table 3) |
| Structure | Introduction (without heading) → a few short topical headings → Conclusions → Methods (subheadings) | as required |
| References | typically up to 50; titles required for Articles; website URLs parenthetical in text | 50 (`reference-data.bib`) |
| Data availability | standalone section after Methods | `section/080_data_availability.tex` |
| Code availability | standalone section, after Data availability and before the references | `section/085_code_availability.tex` |
| Extended Data | optional, up to 10 items | none; supplementary derivations in the standalone SI (`supplementary.pdf`, 9 pp.) |
| Initial submission | needs no special formatting; PDF accepted; TeX submitted as compiled PDF | `main.pdf`, `supplementary.pdf` |
| Reporting summary | only for specified physical-science claims / life, clinical, social, ecology | not applicable |
| Code peer review | Software submission checklist for new code central to the claims | public repository + `NE_SUBMISSION_CHECKLIST.md` |
| AI use | transparent declaration; AI tools are not authors | `070_methods.tex` ("Use of AI tools and data provenance") |
| Publishing route | Traditional subscription (₩0 APC) available for Articles | traditional subscription |

Run `python check_submission.py` to re-verify the numeric limits and the section
order; it fails if any of them drifts.

## Submission files

- `main.tex` — main manuscript entry point.
- `supplementary.tex` — standalone Supplementary Information.
- `section/001_title.tex`, `005_author_nature.tex`,
  `006_abstract_nature.tex`, `010_introduction.tex`,
  `025_topical_sections.tex`, `060_conclusions.tex`, `070_methods.tex`,
  `080_data_availability.tex`, `085_code_availability.tex`,
  `090_ack.tex`, and `095_reference_nature.tex` — main-manuscript components
  (NE order: Introduction without heading → short topical headings →
  Conclusions → Methods → availability statements → references).
- `section/900_appendix.tex` — supplementary derivations, assumptions,
  threshold-sensitivity table and reproduction instructions.
- `figures/orion_regime_map.png` — Fig. 1, analytical regime map (not empirical).
- `figures/orion_hardware_context.png` — Fig. 2, analytical memory-hierarchy
  context computed from vendor datasheets and published energy estimates
  (not measured).
- `figures/orion_disk_tier.png` — Fig. 3, two-tier decoding results.

All three figures are drawn at (very nearly) their printed width, with type at
about 5.7–6.5 pt in the PDF (NE asks for 5–7 pt). Regenerate them with
`code/experiments/reproduce_regime_map.py`,
`code/experiments/hardware_context.py` and
`code/experiments/export_disk_tier.py`; do not rescale any PNG in LaTeX, or
the lettering leaves that range.
- `generated_accel_points.tex` — per-point accelerator values, the body of
  Supplementary Table 3, exported from the committed JSON summaries so that
  Table 2 can be reconstructed without the raw session outputs.
- `generated_hardware_context.tex` / `generated_hardware_table.tex` — macros
  and Table 1 body for the analytical datasheet context.
- `generated_cpu_table.tex` — all 14 processor points with mean ± s.d. and
  95% bootstrap CI (Supplementary Table 1).
- `generated_rb_uncertainty.tex` — macros for the cell-level R_B bootstrap.
- `generated_gpu_energy.tex`, `generated_gpu_energy_table.tex`,
  `generated_gpu_energy_policy_table.tex` — macros and Supplementary Tables 4–5
  for the Tesla T4 board-level energy and fixed-policy probe
  (`code/experiments/analyze_gpu_energy.py`).
- `generated_gpu_energy_r3.tex`,
  `generated_gpu_energy_r3_device_table.tex`,
  `generated_gpu_energy_r3_model_table.tex`,
  `generated_gpu_energy_r3_transfer_table.tex` — macros and Supplementary
  Tables 6–8 for the Round-3 decomposition, multi-board, OPT-350M checkpoint
  and coordinate-transfer analysis (`code/experiments/analyze_gpu_energy_r3.py`).
- `generated_gpu_energy_r4.tex` and the seven
  `generated_gpu_energy_r4_*_table.tex` files (interconnect, package, precision,
  large_model, dvfs, links, map) — macros and Supplementary Tables 9–15 for the
  Round-4 interconnect, second-package, precision, OPT-1.3B prefill/decode, board
  DVFS and analytical design-map analysis (`code/experiments/analyze_gpu_energy_r4.py`).
- `generated_gpu_energy_r5.tex` and the seven
  `generated_gpu_energy_r5_*_table.tex` files (cpu, scale, gap, batch, kv,
  crossover, boundary) — macros and Supplementary Tables 16–22 for the Round-5
  host-CPU, OPT-2.7B/6.7B-class, gap-fill, batch/KV, idle-power crossover and
  energy-versus-bandwidth boundary analysis (`code/experiments/analyze_gpu_energy_r5.py`).
- `generated_*.tex` — numerical macros and table bodies exported from the
  committed records (never hand-edited).
- `check_submission.py` — Nature Electronics rule and structure audit
  (abstract ≤150 words, main text ≤3,500 words, ≤6 display items, ≤50
  references with titles, NE section order; earlier journal limits are in git
  history).
- `check_build.py` — post-build audit: no overfull boxes (tables/figures within
  the page width) in the manuscript or SI, no undefined references or
  citations, cited keys all printed, and (`--references`) every DOI/arXiv id
  registered in the DOI registry.
- `check_aip.py` — dry-run conversion of the manuscript into a single TeX file
  with the `.bbl` inlined (AIP-style submission); `--compile` also builds it.

### Continuous integration

`.github/workflows/desk-reject.yml` runs on every push to `main` or `claude/**`
and on pull requests: `check_submission.py`, `./run.sh`, `check_build.py
--references`, a warning if the committed PDFs are stale, and the code tests.
`check_aip.py` is run locally (the repository's GitHub App connection cannot
edit workflow files, so the CI step is documented instead of wired in):
`cd paper && python check_aip.py --compile`.
Reproduce locally with:

```bash
cd paper && python check_submission.py && ./run.sh && python check_build.py --references
```

A DOI the registry reports as not registered fails the build; an unreachable
registry is only a warning. Built PDFs and LaTeX logs are uploaded as the
`manuscript-pdfs` artifact.
- `submission/` — reconciliation, pre-submission audit for the current target
  (`ne_compliance_report.md`, `NE_SUBMISSION_CHECKLIST.md`), the NE cover
  letter (`cover_letter_NE.md`), the earlier NCS audit and cover letter
  (`ncs_compliance_report.md`, `cover_letter.md`), the
  pre-submission enquiry (`presubmission_enquiry_ncs.md`), the fill-in answer
  sheet for the journal's Code and Software Submission Checklist
  (`CODE_SOFTWARE_CHECKLIST_GUIDE.md`), the simulated referee
  panel, the disk-tier protocol, and the preregistration for the decisive
  confirmatory experiment (`preregistration.md`). Documents whose names contain
  `nc_`/`ncomms`/`_nature`/`ncs` describe the earlier Nature Communications and
  Nature Computational Science targets and are kept as history. The preregistered analysis is locked
  in `../code/experiments/analyze_prereg.py` and the data-collection plumbing in
  `../code/experiments/prereg_harvest.py` (tests in
  `../code/tests/test_analyze_prereg.py` and
  `../code/tests/test_prereg_harvest.py`); the experiment itself is planned,
  not yet run, and no result is claimed in the manuscript. The harvest tool has
  no path that labels synthetic numbers as measured; `--dry-run` validates the
  pipeline without hardware. What the author must produce and hand back is
  spelled out in `submission/handoff_checklist.md`, with a filled example file
  and field dictionary under `../code/results/prereg_example/`. Per-framework
  measurement skeletons (vLLM / DeepSpeed / FlexGen / torch-cuda) are in
  `../code/experiments/prereg_backends.py`; each refuses until its real-run TODO
  is filled, and reusable CUDA-event timing is provided. A runnable
  `torch-reference` backend produces real GPU measurements with no code to
  write; `submission/RUN_STEPS.md` is the copy/paste run order and
  `../notebooks/orion_prereg_colab.ipynb` runs STEP 0-5 in one Google Colab
  notebook (GPU runtime).

The CPU data and code live under `../code/`. In particular:

- `../code/results/cpu_probe/` contains the pointer-chain records and summary;
- `../code/results/colab_probe/` contains the layered-matrix CPU records and
  summary;
- `../code/results/disk_tier/` contains the two-tier decoding records, the
  two-session summary and the threshold-sensitivity counts; and
- `../code/experiments/reproduce_regime_map.py` regenerates the analytical map.

## Build

A TeX distribution with `pdflatex` and `bibtex` is required.

```bash
cd paper
python check_submission.py
./run.sh
```

`./run.sh --submission` removes ordinary bibliography URL fields for the
submission rendering and restores the bibliography afterward. It builds both
`main.pdf` and `supplementary.pdf`.

## Reproduce reported results

From the repository root:

```bash
python code/experiments/cpu_hierarchy_probe.py
python code/experiments/colab_regime_measurement.py --backend numpy --quick
python code/experiments/export_paper_results.py
python code/experiments/reproduce_regime_map.py
python code/experiments/threshold_sensitivity.py --export
python code/experiments/analyze_gpu_energy.py
```

The first two commands execute real CPU measurements. Exact timings vary by
machine. The third exports reported values from JSON into LaTeX macros. The
fourth generates an analytical schematic and does not execute an experiment.
The fifth recounts labels from the committed two-tier records and regenerates
Supplementary Table 2; the sixth re-analyses the committed T4 GPU-energy
records into `code/results/gpu_energy/summary.json` and Supplementary
Tables 4–5; neither measures anything. Re-measuring the T4 energy probe needs a
CUDA GPU with NVML (`python code/experiments/gpu_energy_probe.py`, protocol
`submission/gpu_energy_protocol.md`).

## Evidence boundary

The repository also includes a separately labelled simulated analysis path,
which is useful for software testing but is not evidence for claims in the
submitted manuscript. The committed CUDA/XLA summaries support only the
accelerator proof-of-concept reported in the paper. Do not reintroduce earlier
draft claims about five-platform calibration, strategy inversion, or classifier
accuracy. The T4 board-level energy results are supported only at the scope
reported (one GPU model, board-level NVML counter, two independent sessions,
fixed policies on a synthetic layered probe); they must not be extended to
chip-level, DRAM-interface or other-GPU claims without new records.

## Final author checks

Before uploading to the journal portal:

1. Run `python check_submission.py` and build both PDFs from a clean checkout.
2. Inspect every PDF page for unresolved references, overfull content, and
   author metadata.
3. Verify the title, author name, ORCID, affiliation, email, contributions,
   acknowledgements, and competing-interest declaration.
4. **Licence** — done: `LICENSE` (MIT, © 2026 Geunsik Lim) is in the repository
   root and the Code availability statement names it. Nature Computational
   Science expects released code to be reusable; revisit only if the licence
   changes.
5. Confirm current article-type, formatting, data-repository, and reporting
   requirements in the live submission portal.
6. Select the **traditional subscription** publishing route at acceptance (no
   APC) and decline the Gold open-access option.
7. Archive the exact code/data release in a persistent repository and add its
   DOI to the Data availability statement: `CITATION.cff`, `.zenodo.json` and
   `SHA256SUMS.txt` are prepared at the repository root for a one-step deposit
   of the release tag.

No checklist can guarantee editorial acceptance. The manuscript states its
small synthetic, non-replicated scope so that editors and reviewers can
evaluate the evidence actually available.
