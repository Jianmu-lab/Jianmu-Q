# SCHWINGER token-usage supplementary run

Execution model: `gpt-6-sol`. Source run: `20261026T052115Z_7ce571e4`.

This snapshot measures workflow token consumption and timing. It is separate
from the main physics benchmarks in `benchmarks/{njl,schwinger,z2}`.
A completed final report is not a claim that every numerical check passed;
the recorded cross-check status is `not_approved`.

- Final report: [PDF](reports/Final_Academic_Report_TokenUsage_20261026T052115Z_7ce571e4.pdf), [Markdown](reports/Final_Academic_Report_TokenUsage_20261026T052115Z_7ce571e4.md).
- [Token summary](token_usage_summary.json).
- [Stage resource totals](audit/resource_usage.json).
- [Individual resource events](audit/resource_events.jsonl).
- [Original input length](audit/original_user_input_metrics.json).
- [Saved submitted configuration](inputs/submitted_config_token_usage.json).

Input length uses fixed `o200k_base` tokenization, separately from provider-reported
LLM usage. The NJL input count is a retrospective estimate from the saved config.
Resource totals include recorded retries and failed attempts. Historical missing
measurements are not inferred. Completed-stage wall time may exceed the snapshot
in the final report, which was generated before PDF conversion finished.

Original generated programs and PDF bytes are retained. Text artifact paths are
normalized to the repository root, and IBM instance CRNs are redacted. This is
a historical archive, not a ready-to-resume or hardware-submission directory.
Raw model transcripts, stage logs, bytecode and compilation intermediates are
omitted. Original runs remain in `workflow/runs/`.
