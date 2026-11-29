# Reproducing the paper

This guide covers three levels of reproduction, from cheapest to most
expensive: verifying the frozen data, recomputing every number from the
archived model outputs, and re-running the models themselves.

## Environment

- Python 3.11 (the reported runs used 3.11); `pip install -r requirements.txt`
- `tectonic` 0.17.0 or a TeX Live installation, to rebuild `paper/main.pdf`
- `gh` for the release download (`make data`), or download the archive from the
  releases page by hand
- Disk: about 200 MB with the unpacked run archive

The analysis code uses only the standard library plus PyYAML, NumPy and
Matplotlib. The runner additionally uses `requests`.

## 1. Verify the frozen dataset

```bash
make freeze
```

`scripts/verify_freeze.py` hashes all 26 files listed in
`data/validated/FREEZE.json` and compares them with the recorded SHA-256. The
expected output ends with `OK: every frozen file matches its recorded SHA-256`.
The dataset itself hashes to
`a174df81c100c47743683fcb4e677b8c18720008b2a10edee193d6a7e72a3c8b` and the
analysis plan to `bef7465dd58c16f6178fc5782f00ce981141f1e5e099da41a97426c709ca2a8c`.

The freeze covers the dataset, source questions, prompts, decoding
configuration, analysis plan, English control ids, the five canonical
GPU-served model configs, the pool manifest, audit labels, exclusions and the
audit sample. It does not cover the model weights, which are not distributed here.

## 2. Fetch the per-request records

```bash
make data
```

This downloads `runs-evaluated-2026-11-29.tar.gz` (7.2 MB) from release
`v1.0.0`, unpacks it into `runs/evaluated/`, and runs
`make verify-runs`, which checks every file against
`runs/evaluated/SHA256SUMS`. The archive itself hashes to
`75cda72f1e571f5ff1c86579270aef4a7b7b90fc698e8f809930aa1879279c5b`.

You should end up with nine JSONL files, three per model:

| file pattern | rows | contents |
|---|---:|---|
| `<model>_direct.jsonl` | 4,700 | one row per item and condition, request sent as-is |
| `<model>_normalize.jsonl` | 4,700 | request rewritten by the model first, then called |
| `<model>_english_normalize.jsonl` | 200 | English control items through the same wrapper |

Each row records `run_id`, `model_id`, `model_repo`, `model_revision`, `mode`,
`base_id`, `condition`, `user_text`, `normalized_text`, `prompt_text`,
`raw_response`, `parsed_calls`, `correct`, `taxonomy`, `official_error_type`,
`parse_ok`, token counts, latency and `failure_status`.

## 3. Recompute the analysis, tables and figures

```bash
make audit      # scripts/24_normalization_audit.py; run it before analysis
make analysis   # scripts/20_analyze.py
make figures    # scripts/21_figures.py
make tables     # scripts/22_tables.py
make nocall     # scripts/25_no_call_breakdown.py
```

`make all` runs the five targets in that order. The audit goes first because
the analysis reads `normalization_audit.json` from its output directory to
evaluate the corruption half of H3. The analysis refuses models whose direct,
normalize and control rows are incomplete, and refuses runs outside the
declared scope. On the development laptop the analysis takes about nine minutes
(mostly the 10,000-resample bootstrap), and the other four steps take seconds.
The commands in full:

```bash
python scripts/20_analyze.py --runs runs/evaluated/*.jsonl \
  --models qwen3-coder-30b-a3b-openrouter,command-r7b-12-2024-openrouter,mistral-nemo-12b-openrouter \
  --out-dir analysis/api
python scripts/21_figures.py --results analysis/api/main_results.json \
  --out-dir analysis/api/figures
python scripts/22_tables.py --results analysis/api/main_results.json \
  --audit analysis/api/normalization_audit.json --out-dir analysis/api/tables
python scripts/24_normalization_audit.py --runs runs/evaluated/*.jsonl --out-dir analysis/api
python scripts/25_no_call_breakdown.py --runs runs/evaluated/*.jsonl --out-dir analysis/api
```

Outputs and their place in the paper:

| output | paper element |
|---|---|
| `analysis/api/main_results.json` | every number quoted in the text |
| `analysis/api/report.md` | human-readable results report |
| `analysis/api/tables/table1_dataset.tex` | Table 1, dataset composition |
| `analysis/api/tables/table2_accuracy_direct.tex` | Table 2, direct accuracy |
| `analysis/api/tables/table2b_accuracy_normalize.tex` | Table 3, normalize accuracy |
| `analysis/api/tables/table3_paired.tex` | Table 4, paired comparisons against English |
| `analysis/api/tables/table4_normalize.tex` | Table 5, normalize versus direct |
| `analysis/api/tables/table7_corruption.tex` | Table 6, normalizer corruption |
| `analysis/api/tables/table5_english_control.tex` | Table 7, English control |
| `analysis/api/tables/table6_taxonomy.tex` | Table 8, checker outcome distribution |
| `analysis/api/figures/fig_accuracy_heatmap.pdf` | Figure 1, direct accuracy |
| `analysis/api/figures/fig_sensitivity_category.pdf` | Figure 2, category sensitivity |
| `analysis/api/figures/fig_forest_primary.pdf` | Figure 3, all paired comparisons |
| `analysis/api/figures/fig_normalize_effect.pdf` | Figure 4, direct versus normalize |
| `analysis/api/figures/fig_normalization_corruption.pdf` | Figure 5, corruption flags |
| `analysis/api/normalization_audit.json` / `.csv` | Table 6 and the audit discussion |
| `analysis/api/no_call_breakdown.json` | empty-call breakdown in Section 6 |

Two figure files are generated but not included in the paper:
`fig_error_taxonomy` and `fig_english_control`.

The analysis is deterministic. The bootstrap draws 10,000 category-stratified
resamples with seed 20261029, and the tests are exact. Re-running it reproduces
the JSON and CSV values. PNG and PDF files may differ byte-for-byte across
Matplotlib versions, and `generated_utc` changes with the clock; the plotted
values do not.

## 4. Rebuild the PDF

```bash
make pdf     # cd paper && tectonic -X compile main.tex
```

With TeX Live the equivalent is:

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

The paper reads the generated tables and figures from `analysis/api/`
directly, through `\includetable` and `\includefigure`. If a generated file is
missing, the macro prints a red placeholder, so a fresh clone still compiles.

## 5. Re-run the models (optional)

The reported runs used an OpenAI-compatible endpoint. The runner is the same
one used for the paper: it sends the frozen requests, parses native tool calls,
scores them with the official BFCL checker, and is resumable.

```bash
export BFCL_API_KEY=...          # read from the environment, never from argv
python scripts/12_run_experiment.py \
  --config configs/models/qwen3_coder_30b_a3b_openrouter.yaml \
  --base-url https://your-endpoint/v1 \
  --modes direct,normalize --english-control \
  --allow-unfrozen-model
```

`--allow-unfrozen-model` is required because the three reported models are
API-served and are not part of the dataset freeze; the dataset hashes are still
enforced. Then re-score the raw outputs with the official checker and rerun the
analysis:

```bash
make checker    # clone BFCL at 6ea5797 into third_party/gorilla
python scripts/11_reevaluate.py --runs runs/raw/<run>.jsonl --out-dir runs/evaluated
```

A rerun may reach different provider-managed weights even with identical
requests, so expect small differences from the archived numbers. The archived
records are the evidence for the paper.

## Limits worth restating

- The three models were served by a provider that chooses its own weights; the
  Hugging Face revision is not exposed and the serving provider was not
  recorded per request. The runs are labelled `openrouter-managed-2026-11-29`
  for that reason.
- The normalizer prompt asks for "clear English", so normalize-then-call is
  partly a language switch. The English control bounds the second-attempt
  effect, not the translation effect.
- Corruption flags are heuristic upper bounds: they catch protected-span,
  number and negation changes, not every semantic error.
- `no_call_refusal` means an empty parsed call list, not a safety refusal; most
  such rows are plans, clarifying questions or prose answers.
- The translations come from one translator model under one prompt, with a
  second model repairing a subset, and 37.9% of items were audited.