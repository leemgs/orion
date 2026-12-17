# ORION manuscript

This directory contains the **Nature Computational Science** (Article)
submission sources for **“Separating memory capacity from data movement in
neural network inference.”** The submission is intentionally scoped to an
analytical formulation plus a proof of concept measured on one CPU and three
accelerators of two vendors (NVIDIA Tesla T4, NVIDIA A100, Google TPU v5e). It
does not claim per-device boundary values or cross-workload validation.

Publishing route: **traditional subscription** — no article processing charge.
(The Gold open-access option costs £9,390/$12,850/€10,850 and is not selected:
the author's constraint is zero cost at acceptance.)

## What the target journal requires (verified 2026-12-17)

From `nature.com/natcomputsci/content`, `.../submission-guidelines`,
`.../submission-guidelines/aip-and-formatting`,
`.../submission-guidelines/publishing-options` and
`.../editorial-policies/reporting-standards`:

| Item | Nature Computational Science, Article | This manuscript |
|---|---|---|
| Main text | ≤ 3,500 words, excluding abstract, Methods, references, figure legends | 2,941 words |
| Abstract | ≤ 150 words, unreferenced | 150 words |
| Display items | ≤ 6 figures and/or tables | 4 |
| Structure | Introduction (no heading) → Results → Discussion → Online Methods; topical subheadings in Results and Methods; none in the Discussion | as required |
| References | typically ≤ 50 | 46 |
| Data availability | mandatory, standalone section | `section/080_data_availability.tex` |
| Code availability | standalone section, **after Data availability and before the references** | `section/085_code_availability.tex` |
| Initial submission | free format; PDF accepted; TeX should be submitted as a compiled PDF | `main.pdf`, `supplementary.pdf` |
| Reporting summary | required only for life/clinical/social/ecology and for solar-cell or lasing claims — **not** for this paper | not needed |
| Code peer review | custom code central to the claims must be available to referees | public repository |
| AI use | documented in the Methods; AI tools are not authors | `070_methods.tex` |

Run `python check_submission.py` to re-verify the numeric limits and the section
order; it fails if any of them drifts.

## Submission files

- `main.tex` — main manuscript entry point.
- `supplementary.tex` — standalone Supplementary Information.
- `section/001_title.tex`, `005_author_nature.tex`,
  `006_abstract_nature.tex`, `010_introduction.tex`,
  `025_results_ncs.tex`, `060_discussion.tex`, `070_methods.tex`,
  `080_data_availability.tex`, `085_code_availability.tex`,
  `090_ack.tex`, and `095_reference_nature.tex` — main-manuscript components.
- `section/900_appendix.tex` — supplementary derivations, assumptions,
  threshold-sensitivity table and reproduction instructions.
- `figures/orion_regime_map.png` — analytical, not empirical, regime map.
- `figures/orion_disk_tier.png` — two-tier decoding results.

Both figures are drawn at (very nearly) their printed width — 0.95`\textwidth`
and `\textwidth` — so their type is 6–7 pt in the PDF, inside the 5–7 pt range
Nature Computational Science asks for. Regenerate them with
`code/experiments/reproduce_regime_map.py` and
`code/experiments/export_disk_tier.py`; do not rescale either PNG in LaTeX, or
the lettering leaves that range.
- `generated_accel_points.tex` — per-point accelerator values, the body of
  Supplementary Table 3, exported from the committed JSON summaries so that
  Table 1 can be reconstructed without the raw session outputs.
- `generated_*.tex` — numerical macros and table bodies exported from the
  committed records (never hand-edited).
- `check_submission.py` — journal-rule and structure audit (default target
  `ncs`; `--journal ncomms` reproduces the withdrawn Nature Communications
  limits, and the earlier Nature-target rules are in git history).
- `check_build.py` — post-build audit: no overfull boxes (tables/figures within
  the page width) in the manuscript or SI, no undefined references or
  citations, cited keys all printed, and (`--references`) every DOI/arXiv id
  registered in the DOI registry.

### Continuous integration

`.github/workflows/desk-reject.yml` runs on every push to `main` or `claude/**`
and on pull requests: `check_submission.py`, `./run.sh`, `check_build.py
--references`, a warning if the committed PDFs are stale, and the code tests.
Reproduce locally with:

```bash
cd paper && python check_submission.py && ./run.sh && python check_build.py --references
```

A DOI the registry reports as not registered fails the build; an unreachable
registry is only a warning. Built PDFs and LaTeX logs are uploaded as the
`manuscript-pdfs` artifact.
- `submission/` — reconciliation, pre-submission audit for the current target
  (`ncs_compliance_report.md`), the NCS cover letter (`cover_letter.md`), the
  pre-submission enquiry (`presubmission_enquiry_ncs.md`), the fill-in answer
  sheet for the journal's Code and Software Submission Checklist
  (`CODE_SOFTWARE_CHECKLIST_GUIDE.md`), the simulated referee
  panel, the disk-tier protocol, and the preregistration for the decisive
  confirmatory experiment (`preregistration.md`). Documents whose names contain
  `nc_`/`ncomms`/`_nature` describe the earlier Nature Communications and
  Nature targets and are kept as history. The preregistered analysis is locked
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
```

The first two commands execute real CPU measurements. Exact timings vary by
machine. The third exports reported values from JSON into LaTeX macros. The
fourth generates an analytical schematic and does not execute an experiment.
The fifth recounts labels from the committed two-tier records and regenerates
Supplementary Table 2; it measures nothing.

## Evidence boundary

The repository also includes a separately labelled simulated analysis path,
which is useful for software testing but is not evidence for claims in the
submitted manuscript. The committed CUDA/XLA summaries support only the
accelerator proof-of-concept reported in the paper. Do not reintroduce earlier
draft claims about five-platform calibration, strategy inversion, classifier
accuracy, or accelerator energy unless the corresponding raw traces, analysis,
and Methods are added and independently checked.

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
7. Preferably archive the exact code/data release in a persistent repository and
   add its DOI to the Data availability statement.

No checklist can guarantee editorial acceptance. The manuscript states its
small synthetic, non-replicated scope so that editors and reviewers can
evaluate the evidence actually available.
