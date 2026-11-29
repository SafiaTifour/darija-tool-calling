# Per-request records

The nine JSONL files that back the paper are not stored in git; they are
attached to release
[v1.0.0](https://github.com/SafiaTifour/darija-tool-calling/releases/tag/v1.0.0)
as `runs-evaluated-2026-11-29.tar.gz` (7.2 MB, 94 MB unpacked):

```
runs/evaluated/command-r7b-12-2024-openrouter_direct.jsonl
runs/evaluated/command-r7b-12-2024-openrouter_normalize.jsonl
runs/evaluated/command-r7b-12-2024-openrouter_english_normalize.jsonl
runs/evaluated/mistral-nemo-12b-openrouter_direct.jsonl
runs/evaluated/mistral-nemo-12b-openrouter_normalize.jsonl
runs/evaluated/mistral-nemo-12b-openrouter_english_normalize.jsonl
runs/evaluated/qwen3-coder-30b-a3b-openrouter_direct.jsonl
runs/evaluated/qwen3-coder-30b-a3b-openrouter_normalize.jsonl
runs/evaluated/qwen3-coder-30b-a3b-openrouter_english_normalize.jsonl
```

Download and verify with `make data`; `make verify-runs` alone re-checks an
existing download. The archive hash is
`75cda72f1e571f5ff1c86579270aef4a7b7b90fc698e8f809930aa1879279c5b`, and
`SHA256SUMS` in this directory lists the hash of every uncompressed file.

Each model contributes 4,700 direct rows, 4,700 normalize rows and 200 English
control rows, for 28,800 rows in total. Rows are keyed by `(model_id, base_id,
condition)`. The verdict fields (`correct`, `taxonomy`, `official_error_type`)
come from the official BFCL AST checker at commit `6ea5797`; `raw_response`
holds the response as returned by the API.

Provisional, pre-audit runs are deliberately excluded from the archive and from
the checksums.