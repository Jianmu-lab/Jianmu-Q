# Supplementary token-usage benchmarks

These three completed `gpt-6-sol` runs document input length, LLM token usage,
and runtime. They are separate from the main `gpt-5.6-sol` physics benchmark snapshots.

| Model | Original input tokens | Clarification tokens | LLM calls | LLM input tokens | LLM output tokens | Total LLM tokens |
|---|---:|---:|---:|---:|---:|---:|
| [NJL](njl_token_usage_gpt6_sol_20261025T171529Z_2c7c3494/README.md) | 374 | 0 | 21 | 578614 | 131530 | 710144 |
| [SCHWINGER](schwinger_token_usage_gpt6_sol_20261026T052115Z_7ce571e4/README.md) | 316 | 0 | 17 | 405844 | 98595 | 504439 |
| [Z2](z2_token_usage_gpt6_sol_20261027T072159Z_0adb4dce/README.md) | 181 | 16 | 16 | 239284 | 62615 | 301899 |

See [CSV](token_usage_summary.csv) or [JSON](token_usage_summary.json) for machine-readable totals.

Original-input counts use the fixed `o200k_base` tokenizer on standardized scientific
input JSON; they are estimates, not API-billed tokens. NJL is reconstructed from its
saved config; Schwinger and Z2 use their recorded input metrics. Clarification answers
are counted separately. LLM consumption is provider-reported cumulative usage, including
recorded retries; reasoning tokens are already part of output tokens. Stage wall time
includes LLM request time, so the two durations must not be added together.

The original run directories are preserved. Reports retain the numerical verdicts
of each run; completing a report does not imply all physical checks passed.
Use `python benchmarks/verify.py` to verify archive hashes.
