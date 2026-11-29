# Dataset card (frozen)

- frozen: 2026-11-29T00:46:04.264873+00:00
- items: 940 (excluded 10 of 950)
- conditions: english, msa, darija_ar, arabizi, fr_darija
- by category: {'multiple': 189, 'parallel': 190, 'parallel_multiple': 185, 'simple': 376}
- audit: 360 items, Cohen's kappa 0.1832
- English normalisation control: 200 items
- models: gemma-3-27b, gpt-oss-20b, mistral-small-3-24b, qwen3-8b, qwen3-coder-30b-a3b
- dataset sha256: `a174df81c100c47743683fcb4e677b8c18720008b2a10edee193d6a7e72a3c8b`

## Exclusion rule

An item was dropped (all five conditions) if any reviewer labelled any variant
`unusable`, if both reviewers labelled the same variant `needs_edit`, or if it
was entered in `data/manifests/manual_exclusions.jsonl` before any model saw it.

## Files

| role | path | sha256 |
|---|---|---|
| dataset | `data/validated/aligned_final.jsonl` | `a174df81c100c477…` |
| source_questions | `data/source/BFCL_v3_simple.json` | `fbc37b2ad252bf9a…` |
| source_gold | `data/source/gold/BFCL_v3_simple.json` | `2911a2bc00df82c4…` |
| source_questions | `data/source/BFCL_v3_multiple.json` | `aef168155ebd74b7…` |
| source_gold | `data/source/gold/BFCL_v3_multiple.json` | `244e00ce9395df94…` |
| source_questions | `data/source/BFCL_v3_parallel.json` | `fad375d68295776e…` |
| source_gold | `data/source/gold/BFCL_v3_parallel.json` | `3af54bf04e5b7640…` |
| source_questions | `data/source/BFCL_v3_parallel_multiple.json` | `8863ea8433239f55…` |
| source_gold | `data/source/gold/BFCL_v3_parallel_multiple.json` | `df4d2c16238c1465…` |
| prompt | `prompts/system_prompt_v1.txt` | `5119bb5f95129ade…` |
| prompt | `prompts/normalizer_prompt_v1.txt` | `86c04b162d812c7d…` |
| prompt | `prompts/retry_prompt_v1.txt` | `f4e5136aa5f8f415…` |
| decoding | `configs/decoding.yaml` | `39eb116de2650c30…` |
| analysis_plan | `configs/analysis_plan_frozen.yaml` | `bef7465dd58c16f6…` |
| english_control_ids | `data/validated/english_control_ids.txt` | `d7ccb26a3c8b52e6…` |
| english_control_ids_json | `configs/english_normalization_subset_ids.json` | `896a13d07a4a4f1c…` |
| model_configs | `configs/models/README.md` | `bcf1a1c5c427d5ac…` |
| model_config | `configs/models/gemma_3_27b.yaml` | `019eb2c3c290cd88…` |
| model_config | `configs/models/gpt_oss_20b.yaml` | `1ef12c5f9c5728b3…` |
| model_config | `configs/models/mistral_small_3_24b.yaml` | `704ab84e8e44fded…` |
| model_config | `configs/models/qwen3_8b.yaml` | `31e2f95a4993f794…` |
| model_config | `configs/models/qwen3_coder_30b_a3b.yaml` | `14dfe332ca4857d8…` |
| pool_manifest | `data/manifests/pool_manifest.jsonl` | `c85973d540515217…` |
| exclusions | `data/manifests/exclusions.jsonl` | `f70a9394b92e8198…` |
| audit_labels | `data/manifests/audit_labels.jsonl` | `4da942807fa8a5e9…` |
| audit_sample | `data/audit/audit_sample.jsonl` | `eb5050d34ecc73ff…` |

## Evaluated models in the paper

The freeze above pins the dataset and the five canonical GPU-served configs
that were planned for the canonical run. The paper reports a different set:
three API-served models whose provider-managed weights cannot be pinned.

| model id | API model | licence |
|---|---|---|
| `qwen3-coder-30b-a3b-openrouter` | `qwen/qwen3-coder-30b-a3b-instruct` | Apache-2.0 |
| `command-r7b-12-2024-openrouter` | `cohere/command-r7b-12-2024` | CC-BY-NC-4.0 |
| `mistral-nemo-12b-openrouter` | `mistralai/mistral-nemo` | Apache-2.0 |

Their configurations are in `configs/models/*_openrouter.yaml`, and every run
row records `model_revision: openrouter-managed-2026-11-29`. The dataset and
its hashes are unchanged by this choice; the analysis scope is recorded in
`analysis/api/main_results.json`.
