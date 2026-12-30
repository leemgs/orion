# Submission folder — what is current, what is history

**Current target: *Nature Electronics*, Article, traditional subscription route
(no APC).** The review package is `../../orion_NatureElectronics_submission.zip`
and the flat portal upload set is `../../NE_upload_files.zip`; both are rebuilt
from the current sources by `build_package.py` (run `paper/run.sh` first).
Upload checklist: `NE_SUBMISSION_CHECKLIST.md`; portal copy-paste guide:
`portal_submission_guide_NE.md`. Version of record for review: repository tag
`ne-review-2026-12-31`.

## Current documents

| File | Use |
|---|---|
| `cover_letter_NE.md` / `cover_letter_NE.pdf` | Cover letter for *Nature Electronics* (problem, contributions, measured evidence and limits, full prior-submission history, declarations). |
| `NE_SUBMISSION_CHECKLIST.md` | Pre-submission audit and readiness checklist against the Nature Electronics Article rules. |
| `portal_submission_guide_NE.md` | Korean copy-paste guide for the portal fields (title, abstract, authors, declarations, data/code availability, upload order). |
| `ne_compliance_report.md` | NE compliance report (2026-12-24 round-7 state with the 2026-12-30 hardening header). |
| `hardening_audit_2026-12-30.md` | Point-by-point record of the 2026-12-30 mock-review hardening (W1–W10) and the 2026-12-31 postscript. |
| `ERRATA.md` | Correction record (off-chip DRAM 20–40 pJ/bit, KV-cache decode-path correction, hardening notes); historical preregistered protocols are preserved unmodified. |
| `CODE_SOFTWARE_CHECKLIST_GUIDE.md` | Answer sheet for the journal's Code and Software Submission Checklist (system requirements, installation, demo with run time, reproduction, licence, repository/tag). |
| `abstract_NE.txt` | Plain-text 150-word abstract. |
| `build_package.py` | Rebuilds both upload archives from the built PDFs, the cover letter and the figures. |
| `path_to_accept.md` | Top section is the current state and the author's remaining decisions; the rest is submission history. |
| `disk_tier_protocol.md` | Pre-registered protocol of the two-tier decoding experiment (criteria E1–E5). |
| `gpu_energy_protocol.md`, `gpu_energy_r3_protocol.md` … `gpu_energy_r7_protocol.md` | Preregistered protocols of the Tesla T4 sessions; immutable records, preserved unmodified (see `ERRATA.md` for later corrections). |
| `preregistration.md`, `strategy_inversion_protocol.md` | Locked plan for the decisive confirmatory experiment; no result is claimed. |
| `RUN_STEPS.md` | Copy/paste run order for the preregistered experiment. |
| `handoff_checklist.md` | What the author must supply for that experiment. |
| `accelerator_validation_plan.md`, `code_paper_reconciliation.md` | Reconciliation of code and manuscript claims. |

## Historical (superseded targets — kept for reference)

| File | Target |
|---|---|
| `cover_letter_ncomms.md`, `ncomms_compliance_report.md` | Nature Communications (submission NCOMMS-26-105117, withdrawn 2026-12-17) |
| `cover_letter.md`, `ncs_compliance_report.md` | Nature Computational Science (submission NATCOMPUTSCI-26-5657, declined 2026-12-24) |
| `cover_letter_nature.md`, `presubmission_enquiry.md` | Nature (before 2026-12-13) |
| `nc_referee_report.md`, `nc_external_referee_simulation.md`, `nc_revision_plan.md`, `reviewer_readiness_plan.md` | Nature Communications self-review and revision plan; the objections and experiments remain relevant |

Each historical document opens with a note saying so.
