# Darija Tool Calling

[![verify](https://github.com/SafiaTifour/darija-tool-calling/actions/workflows/verify.yml/badge.svg)](https://github.com/SafiaTifour/darija-tool-calling/actions/workflows/verify.yml)
[![DOI](https://img.shields.io/badge/DOI-10.20944%2Fpreprints202612.0855.v1-blue)](https://doi.org/10.20944/preprints202612.0855.v1)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-lightgrey)](LICENSE-DATA)

**Tool Calling under Algerian Darija, Arabizi, and French–Darija Code-Switching: A Five-Condition BFCL Study**

Safia Tifour and Safia Bokreta, National School of Artificial Intelligence, Algiers, Algeria.

This repository is the artifact of the paper: the manuscript source, the frozen
benchmark, the per-request records of the three evaluated models, and the code
that regenerates every number, table and figure in the paper. The preprint is
posted on Preprints (MDPI), DOI
[10.20944/preprints202612.0855.v1](https://doi.org/10.20944/preprints202612.0855.v1)
(2026-12-08), and has not yet been peer reviewed. The compiled paper is
[paper/main.pdf](paper/main.pdf).

## The study

Tool-calling agents are evaluated almost entirely on English requests, while
Algerian users write Darija in Arabic script, in Arabizi, or as French–Darija
code-switching. We ask two questions. Does the surface form of a request change
which function an agent calls and which arguments it produces? And does
rewriting the request into English before calling — normalize-then-call — repair
the damage, or introduce new errors?

The benchmark is the single-turn AST split of BFCL v4, pinned at commit
`6ea5797`. Of 950 main items, 940 survived a two-reviewer audit; each exists in
five conditions: `english`, `msa` (Modern Standard Arabic), `darija_ar`
(Algerian Darija in Arabic script), `arabizi` (the same Darija in Latin script),
and `fr_darija` (French-matrix code-switching with Darija insertions). Three
models served through one API answered all five conditions in two modes, plus a
200-item English normalisation control: 28,800 requests in total. Scoring is
the official BFCL AST checker.

## Headline results

Direct-call accuracy, percent of ok requests:

| model | english | msa | darija_ar | arabizi | fr_darija |
|---|---:|---:|---:|---:|---:|
| Qwen3-Coder-30B-A3B | 90.2 | 83.4 | 80.7 | 71.7 | 83.2 |
| Command R7B 12-2024 | 89.3 | 79.5 | 74.1 | 35.1 | 76.3 |
| Mistral NeMo 12B | 90.9 | 42.6 | 47.7 | 61.8 | 61.5 |

- **H1 supported for all three models.** Every Algerian condition is below
  English in direct mode; all 24 English-versus-variant comparisons are negative
  and significant after Holm correction.
- **H2 supported for all three models, with one reversal.** Arabic-script Darija
  beats Arabizi for Qwen3-Coder (9.0 points) and Command R7B (39.0 points), but
  Mistral NeMo is 14.1 points better on Arabizi.
- **H3 supported for two of three models.** Normalize-then-call gains 6.6 points
  for Command R7B on `fr_darija`, and 42.4, 27.1 and 22.8 points for Mistral NeMo
  on `msa`, `darija_ar` and `fr_darija`. Qwen3-Coder gains nothing, and Arabizi
  collapses for every model.

Three caveats belong with these numbers. The models were served by an API that
manages its own weights, so the runs are "API-served" rather than pinned
checkpoints. The normalizer prompt asks for clear English, so the large gains
are a language switch as much as a repair. And an empty tool-call list is chat
behaviour, not a safety refusal: most of those replies are plans, clarifying
questions or prose answers.

## Repository layout

| path | contents |
|---|---|
| `paper/` | `main.tex`, `references.bib`, compiled `main.pdf` |
| `analysis/api/` | `main_results.json`, `report.md`, paired tests, eight tables, seven figures, normalisation audit, empty-call breakdown |
| `data/validated/` | frozen dataset (`aligned_final.jsonl`), `FREEZE.json`, dataset card, English control ids |
| `data/source/` | BFCL v4 questions and gold answers at the pinned commit |
| `data/manifests/` | pool manifest, audit labels, exclusions, protected spans |
| `data/audit/` | the 360-item audit sample |
| `prompts/` | system, normalizer and retry prompts |
| `configs/` | decoding, frozen analysis plan, English control ids, model configurations |
| `scripts/` | analysis pipeline (`20`–`25`), evaluation runner (`11`, `12`, `run_eval`), freeze verifier |
| `runs/evaluated/` | SHA-256 checksums of the released per-request records |
| `docs/` | reproduction guide |

## Data

`data/validated/aligned_final.jsonl` holds 4,700 records: 940 items × 5
conditions, one JSON object per line, with the item id, source category,
condition, English text, the condition text, translator metadata, QA flags and
review status. `FREEZE.json` records the SHA-256 of the dataset and of every
file the results depend on; `make freeze` re-checks all 26 hashes.

The translations were produced by Gemini 3.8 Flash (and a repair model, Gemini 4
Hydrogen, for a subset), never by the evaluated models. Two reviewers labelled
a 360-item stratified sample (37.9%) before the freeze; agreement was 0.955 and
Cohen's κ 0.183, and the preregistered exclusion rule removed 10 items. Both
labelled sheets are included (`data/audit/preaudit_tifour.csv` and
`preaudit_bokreta.csv`); their hashes match the `sheet_sources` recorded in
`analysis/audit_agreement.json`. The labels, the exclusions and the
per-condition agreement are in `data/manifests/` and
`analysis/audit_agreement.json`.

The dataset card `data/validated/DATASET_CARD.md` documents composition and
exclusions. Translations and manifests are released under CC-BY-4.0; the BFCL
source questions remain Apache-2.0 (see `NOTICE`).

## Runs

| model id | API model | licence | requests |
|---|---|---|---:|
| `qwen3-coder-30b-a3b-openrouter` | `qwen/qwen3-coder-30b-a3b-instruct` | Apache-2.0 | 9,600 |
| `command-r7b-12-2024-openrouter` | `cohere/command-r7b-12-2024` | CC-BY-NC-4.0 | 9,600 |
| `mistral-nemo-12b-openrouter` | `mistralai/mistral-nemo` | Apache-2.0 | 9,600 |

For each model there are three files: 4,700 direct rows, 4,700 normalize rows
and 200 English-control rows, all with `failure_status: ok`. The records carry
the prompt actually sent, the raw response, parsed calls, the official-checker
verdict, the error class, token counts and latency. The 7.2 MB compressed archive is attached to release
[v1.0.0](https://github.com/SafiaTifour/darija-tool-calling/releases/tag/v1.0.0);
`runs/evaluated/SHA256SUMS` lists the hash of every uncompressed file, and the
archive itself hashes to
`75cda72f1e571f5ff1c86579270aef4a7b7b90fc698e8f809930aa1879279c5b`.

Command R7B is CC-BY-NC-4.0: its outputs are included for non-commercial
research use. The other two models are served under their own licences; no
weights are redistributed.

## Reproduce

Requirements: Python 3.11, the packages in `requirements.txt`, and either
`tectonic` or a TeX Live installation for the PDF. `gh` (or a manual download)
fetches the run archive.

```bash
git clone https://github.com/SafiaTifour/darija-tool-calling.git
cd darija-tool-calling
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make freeze        # verify the 26 frozen hashes
make data          # download the run archive and check its per-file hashes
make all           # analyse, then rebuild tables, figures and audits
make pdf           # rebuild paper/main.pdf
```

The analysis is deterministic: the bootstrap uses seed 20261029 and 10,000
stratified resamples. `docs/REPRODUCIBILITY.md` gives the individual commands,
the outputs each one writes, and the mapping from outputs to paper tables and
figures. Re-running the models themselves needs an OpenAI-compatible endpoint
and the configurations in `configs/models/`; see the same guide.

## Artifact integrity

- Dataset: `a174df81c100c47743683fcb4e677b8c18720008b2a10edee193d6a7e72a3c8b`
- Analysis plan: `bef7465dd58c16f6178fc5782f00ce981141f1e5e099da41a97426c709ca2a8c`
- Run archive: `75cda72f1e571f5ff1c86579270aef4a7b7b90fc698e8f809930aa1879279c5b`

`python scripts/verify_freeze.py` checks the first two against the working tree,
and `make verify-runs` checks the per-request files against
`runs/evaluated/SHA256SUMS`. `data/validated/FREEZE.json` is the freeze record as
written during the run, so its `audit.report_path` still names the authors'
original workspace (and `main_results.json` embeds the freeze verbatim); the
same report is included here at `analysis/audit_agreement.json` and matches the
recorded SHA-256. Continuous integration runs the freeze check and builds the
paper on every push.

## Citing

```bibtex
@misc{tifour2026darijatoolcalling,
  title        = {Tool Calling under Algerian Darija, Arabizi, and French--Darija
                  Code-Switching: A Five-Condition BFCL Study},
  author       = {Tifour, Safia and Bokreta, Safia},
  year         = {2026},
  howpublished = {Preprint, Preprints (MDPI)},
  doi          = {10.20944/preprints202612.0855.v1},
  url          = {https://github.com/SafiaTifour/darija-tool-calling},
  note         = {Code and data artifact}
}
```

`CITATION.cff` carries the same metadata, including the DOI, for GitHub's
citation button.

## License

Code is licensed under Apache-2.0 (`LICENSE`). Translated data, manifests and
audit records are licensed under CC-BY-4.0 (`LICENSE-DATA`). BFCL-derived
source files keep their Apache-2.0 terms; see `NOTICE` for attribution and for
the model-licence notes.

## Contact

Open an issue for questions about the data or the code.