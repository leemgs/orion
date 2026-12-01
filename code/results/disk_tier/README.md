# Two-tier decode experiment (exploratory)

Measured records of GPT-2 medium decoded with blocks pinned in RAM or streamed
from disk (`O_DIRECT`). Protocol and criteria were fixed before measurement:
`paper/submission/disk_tier_protocol.md`.

- `records.jsonl`, `records_run2.jsonl` — two independent sessions (180 records each).
- `summary_two_sessions.json` — E1–E5 and the between-session comparison.
- `contention_posthoc.jsonl`, `gil_check_posthoc.json` — post-hoc diagnostics (not part of E1–E5).

Regenerate: `python experiments/analyze_disk_tier.py results/disk_tier/records.jsonl results/disk_tier/records_run2.jsonl --summary results/disk_tier/summary_two_sessions.json`, then `python experiments/export_disk_tier.py`.

One machine, one model, small tier gap: this does not replace the multi-machine,
production-stack campaign in `preregistration.md`. The overlap prediction was not
confirmed and was not reproducible between sessions; see the manuscript.
