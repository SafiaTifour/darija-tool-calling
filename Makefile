PYTHON ?= python
RELEASE ?= v1.0.0
RUNS_ARCHIVE ?= runs-evaluated-2026-11-29.tar.gz
RUNS ?= $(sort $(wildcard runs/evaluated/*.jsonl))
MODELS ?= qwen3-coder-30b-a3b-openrouter,command-r7b-12-2024-openrouter,mistral-nemo-12b-openrouter
BFCL_COMMIT ?= 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8

.PHONY: all setup data verify-runs freeze analysis figures tables audit nocall pdf vardial checker clean

all: freeze audit analysis figures tables nocall

setup:
	$(PYTHON) -m pip install -r requirements.txt

# Download the per-request records from the release and check their hashes.
data:
	gh release download $(RELEASE) --pattern $(RUNS_ARCHIVE) --dir .
	tar -xzf $(RUNS_ARCHIVE)
	$(MAKE) verify-runs

verify-runs:
	cd runs/evaluated && sha256sum --check --strict SHA256SUMS

freeze:
	$(PYTHON) scripts/verify_freeze.py

analysis:
	$(PYTHON) scripts/20_analyze.py --runs $(RUNS) --models $(MODELS) --out-dir analysis/api

figures:
	$(PYTHON) scripts/21_figures.py --results analysis/api/main_results.json --out-dir analysis/api/figures

tables:
	$(PYTHON) scripts/22_tables.py --results analysis/api/main_results.json \
	  --audit analysis/api/normalization_audit.json --out-dir analysis/api/tables

audit:
	$(PYTHON) scripts/24_normalization_audit.py --runs $(RUNS) --out-dir analysis/api

nocall:
	$(PYTHON) scripts/25_no_call_breakdown.py --runs $(RUNS) --out-dir analysis/api

pdf:
	cd paper && tectonic -X compile main.tex

# Eight-page anonymised submission build (official ACL review template).
vardial:
	$(PYTHON) scripts/22_tables.py --layout acl --results analysis/api/main_results.json \
	  --audit analysis/api/normalization_audit.json --out-dir analysis/api/tables_acl
	cd paper/vardial2027 && tectonic -X compile main.tex

# Official BFCL checker at the pinned commit, needed only to re-score calls.
checker:
	rm -rf build/gorilla third_party/gorilla
	git clone https://github.com/ShishirPatil/gorilla.git build/gorilla
	git -C build/gorilla checkout $(BFCL_COMMIT)
	mkdir -p third_party
	cp -r build/gorilla/berkeley-function-call-leaderboard third_party/gorilla
	$(PYTHON) -m pip install -e third_party/gorilla

clean:
	rm -rf build paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.toc