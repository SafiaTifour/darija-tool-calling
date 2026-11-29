#!/usr/bin/env python3
"""Preregistered analysis of the Darija tool-calling experiment.

Everything in analysis/report.md, analysis/summary_all.csv and
analysis/main_results.json is computed here from saved run files.  No number is
typed by hand.

    python scripts/20_analyze.py                       # all runs/raw/*.jsonl
    python scripts/20_analyze.py --runs runs/evaluated/*.jsonl
    python scripts/20_analyze.py --allow-unfrozen --out-dir /tmp/analysis

Statistical commitments (configs/analysis_plan.yaml):
  * paired accuracy difference against English,
  * category-stratified percentile bootstrap, 10,000 resamples, seed 20261029,
  * exact two-sided McNemar on discordant pairs,
  * Holm correction over the four English-vs-variant comparisons per model/mode,
  * secondary darija_ar-vs-arabizi with its own correction,
  * direct-vs-normalize and the English-normalisation control reported separately.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import (  # noqa: E402
    CONDITIONS,
    PRIMARY_COMPARISONS,
    ROOT,
    fmt_float,
    load_source,
    load_yaml,
    read_json,
    read_jsonl,
    sha256_file,
    utc_now,
    write_json,
)

ALGERIAN = ["darija_ar", "arabizi", "fr_darija"]
VARIANTS = ["msa", "darija_ar", "arabizi", "fr_darija"]
DEFAULT_SEED = 20261029
DEFAULT_RESAMPLES = 10000
DEFAULT_ALPHA = 0.05
MIN_STRATUM = 10


# --------------------------------------------------------------------------- #
# small statistics helpers (pure python: the local machine has no numpy)
# --------------------------------------------------------------------------- #
def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    return result


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def holm(entries: list[tuple[str, float]]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of (label, p) entries."""
    ordered = sorted(entries, key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    previous = 0.0
    for index, (label, p) in enumerate(ordered):
        value = min(1.0, max(previous, (m - index) * p))
        adjusted[label] = value
        previous = value
    return adjusted


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    index = int(round(q * (len(sorted_values) - 1)))
    return sorted_values[min(max(index, 0), len(sorted_values) - 1)]


def bootstrap_diff(
    ids: list[str],
    first: dict[str, bool],
    second: dict[str, bool],
    categories: dict[str, str],
    resamples: int,
    seed: int,
    label: str,
) -> tuple[float, float]:
    """Stratified paired bootstrap CI for accuracy(second) - accuracy(first)."""
    if not ids:
        return float("nan"), float("nan")
    rng = random.Random("{}:{}".format(seed, label))
    groups: dict[str, list[int]] = defaultdict(list)
    for base_id in ids:
        groups[categories.get(base_id, "unknown")].append(
            int(bool(second.get(base_id))) - int(bool(first.get(base_id)))
        )
    group_values = list(groups.values())
    total = len(ids)
    samples: list[float] = []
    for _ in range(resamples):
        draw = 0
        for values in group_values:
            size = len(values)
            for _ in range(size):
                draw += values[rng.randrange(size)]
        samples.append(draw / total)
    samples.sort()
    return percentile(samples, 0.025), percentile(samples, 0.975)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def paired_stats(
    ids: list[str],
    first: dict[str, bool],
    second: dict[str, bool],
    categories: dict[str, str],
    resamples: int,
    seed: int,
    label: str,
) -> dict:
    """Paired accuracy comparison; `second` is the condition being tested."""
    n = len(ids)
    if n == 0:
        return {
            "n": 0,
            "accuracy_first": float("nan"),
            "accuracy_second": float("nan"),
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "b_first_correct_second_wrong": 0,
            "c_first_wrong_second_correct": 0,
            "mcnemar_p": float("nan"),
        }
    first_correct = sum(1 for base_id in ids if first.get(base_id))
    second_correct = sum(1 for base_id in ids if second.get(base_id))
    b = sum(1 for base_id in ids if first.get(base_id) and not second.get(base_id))
    c = sum(1 for base_id in ids if not first.get(base_id) and second.get(base_id))
    low, high = bootstrap_diff(ids, first, second, categories, resamples, seed, label)
    return {
        "n": n,
        "accuracy_first": first_correct / n,
        "accuracy_second": second_correct / n,
        "diff": (second_correct - first_correct) / n,
        "ci_low": low,
        "ci_high": high,
        "b_first_correct_second_wrong": b,
        "c_first_wrong_second_correct": c,
        "mcnemar_p": mcnemar_exact(b, c),
    }


# --------------------------------------------------------------------------- #
# loading and validation
# --------------------------------------------------------------------------- #
def load_run_rows(raw_path: Path, evaluated_dir: Path) -> tuple[list[dict], str]:
    evaluated = evaluated_dir / raw_path.name
    raw_rows = read_jsonl(raw_path)
    if evaluated.exists() and evaluated != raw_path:
        eval_rows = read_jsonl(evaluated)
        raw_keys = {(row.get("base_id"), row.get("condition")) for row in raw_rows}
        eval_keys = {(row.get("base_id"), row.get("condition")) for row in eval_rows}
        if raw_keys == eval_keys:
            return eval_rows, "evaluated"
        print("!! {}: evaluated copy has different rows; using raw".format(raw_path))
    return raw_rows, "raw"


def collect_runs(paths: list[Path], evaluated_dir: Path) -> list[dict]:
    runs = []
    for path in paths:
        rows, source_kind = load_run_rows(path, evaluated_dir)
        if not rows:
            continue
        model_ids = {row.get("model_id") for row in rows if row.get("model_id")}
        modes = {row.get("mode") for row in rows if row.get("mode")}
        run_ids = {row.get("run_id") for row in rows if row.get("run_id")}
        fingerprints = {row.get("fingerprint") for row in rows if row.get("fingerprint")}
        if len(model_ids) != 1 or len(modes) != 1:
            raise SystemExit(
                "{}: mixed model_id {} or mode {} in one file".format(path, model_ids, modes)
            )
        if len(fingerprints) > 1:
            raise SystemExit("{}: mixed fingerprints; split the file".format(path))
        model_id = next(iter(model_ids))
        mode = next(iter(modes))
        run_id = next(iter(run_ids)) if len(run_ids) == 1 else path.stem
        keys = [(row.get("base_id"), row.get("condition")) for row in rows]
        duplicates = [key for key, count in Counter(keys).items() if count > 1]
        if duplicates:
            raise SystemExit("{}: duplicate (base_id, condition) rows {}".format(path, duplicates[:5]))
        runs.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "source": source_kind,
                "model_id": model_id,
                "mode": mode,
                "run_id": run_id,
                "conditions": sorted({row.get("condition") for row in rows}),
                "rows": rows,
            }
        )
    return runs


def assign_roles(runs: list[dict]) -> tuple[dict, dict]:
    """Pick the main run per (model, mode) and the English-control runs.

    The English-normalisation control is identified by the `_english_normalize`
    run id written by scripts/12_run_experiment.py.  It is never mistaken for a
    partially completed main run.
    """
    controls: dict[str, dict] = {}
    normal_runs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for run in runs:
        if "english_normalize" in run["run_id"]:
            if set(run["conditions"]) != {"english"}:
                raise SystemExit(
                    "{}: an English-control run must contain only English rows".format(run["path"])
                )
            if run["model_id"] in controls:
                raise SystemExit(
                    "more than one English-control run for {}".format(run["model_id"])
                )
            controls[run["model_id"]] = run
        else:
            normal_runs[(run["model_id"], run["mode"])].append(run)

    main: dict[tuple[str, str], dict] = {}
    for key, group in normal_runs.items():
        if len(group) > 1:
            raise SystemExit(
                "{}: multiple runs for the same model/mode ({}); pass --runs explicitly".format(
                    key, ", ".join(run["path"] for run in group)
                )
            )
        main[key] = group[0]
    return main, controls


def expected_ids(freeze: dict) -> tuple[dict[str, set[str]], set[str]]:
    """Base ids per condition from the frozen dataset, and the frozen control ids."""
    dataset = freeze.get("dataset") or {}
    data_path = Path(dataset.get("path") or "")
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise SystemExit("frozen dataset {} is missing".format(data_path))
    if dataset.get("sha256") and sha256_file(data_path) != dataset["sha256"]:
        raise SystemExit("{} changed since freeze; re-freeze before analysing".format(data_path))
    by_condition: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(data_path):
        by_condition[row["condition"]].add(row["base_id"])

    control = freeze.get("english_control") or {}
    control_path = Path(control.get("path") or "")
    if not control_path.is_absolute():
        control_path = ROOT / control_path
    if not control_path.exists():
        raise SystemExit("frozen English-control list {} is missing".format(control_path))
    if control.get("sha256") and sha256_file(control_path) != control["sha256"]:
        raise SystemExit("{} changed since freeze; re-freeze before analysing".format(control_path))
    control_ids = {
        line.strip() for line in control_path.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    return by_condition, control_ids


def check_coverage(
    main_runs: dict,
    controls: dict,
    freeze: dict,
    allow: bool,
    models: list[str] | None = None,
) -> None:
    """Refuse canonical analysis unless every model in scope ran every item.

    A run file can look healthy while a condition is short; the paired tests
    would then silently use a subset.  Numbers are only reportable when each
    model in scope has direct and normalize runs over the whole frozen dataset
    and an English-normalisation control over the frozen control ids.  Scope is
    the models in FREEZE.json unless `models` declares an API-served set.
    """
    if allow or not freeze:
        return
    expected, control_ids = expected_ids(freeze)
    registered = freeze.get("models") or {}
    scope = sorted(models) if models else sorted(registered)
    problems: list[str] = []
    for model_id in scope:
        for mode in ("direct", "normalize"):
            run = main_runs.get((model_id, mode))
            if run is None:
                problems.append("{}: no {} run".format(model_id, mode))
                continue
            counts = Counter(row.get("condition") for row in run["rows"])
            for condition in sorted(expected):
                want = len(expected[condition])
                have = counts.get(condition, 0)
                if have != want:
                    problems.append(
                        "{}/{}: {} has {} rows, frozen set has {}".format(
                            model_id, mode, condition, have, want
                        )
                    )
            seen = {row.get("base_id") for row in run["rows"]}
            extra = seen - set().union(*expected.values())
            if extra:
                problems.append(
                    "{}/{}: {} rows outside the frozen set ({})".format(
                        model_id, mode, len(extra), ", ".join(sorted(extra)[:3])
                    )
                )
        control = controls.get(model_id)
        if control is None:
            problems.append("{}: no English-normalisation control run".format(model_id))
        elif {row.get("base_id") for row in control["rows"]} != control_ids:
            problems.append("{}: English-control rows differ from the frozen control ids".format(model_id))
    for model_id in sorted({key[0] for key in main_runs} | set(controls)):
        if model_id not in scope:
            problems.append(
                "{}: run found but the model is outside the analysis scope ({})".format(
                    model_id, ", ".join(scope)
                )
            )
    if problems:
        raise SystemExit(
            "coverage check failed; do not report these numbers:\n  "
            + "\n  ".join(sorted(set(problems)))
            + "\nrerun the affected model to resume (run_eval retries failed rows)."
        )


def check_freeze(
    runs: list[dict], freeze_path: Path, plan_path: Path, allow: bool, provisional: bool = False
) -> dict:
    freeze = read_json(freeze_path)
    if allow:
        return freeze or {}
    if not freeze:
        raise SystemExit(
            "no {}; run scripts/10_freeze.py first or pass --allow-unfrozen for a dry analysis"
            .format(freeze_path)
        )
    if freeze.get("synthetic"):
        raise SystemExit("FREEZE.json is synthetic; refusing to analyse synthetic runs")
    if freeze.get("provisional") and not provisional:
        raise SystemExit(
            "{} is a provisional (pre-audit) freeze; rerun with --provisional and "
            "--out-dir analysis/provisional".format(freeze_path)
        )
    if provisional and not freeze.get("provisional"):
        raise SystemExit(
            "--provisional was given but {} is a canonical freeze; drop the flag".format(freeze_path)
        )
    problems = []
    dataset_sha = freeze.get("dataset", {}).get("sha256")
    for run in runs:
        if not all(bool(row.get("frozen_dataset")) for row in run["rows"] if row.get("failure_status") == "ok"):
            problems.append("{} is not marked frozen".format(run["path"]))
        log = read_json(ROOT / "runs/logs" / "{}.json".format(run["run_id"]))
        if log:
            if log.get("frozen") is False:
                problems.append("run log {} says frozen=false".format(run["run_id"]))
            if dataset_sha and log.get("data_sha256") != dataset_sha:
                problems.append(
                    "{} used a different dataset ({})".format(
                        run["run_id"], str(log.get("data_sha256"))[:12]
                    )
                )
    if plan_path.exists() and freeze.get("files"):
        expected = {entry["path"]: entry["sha256"] for entry in freeze["files"]}
        try:
            rel = plan_path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel = plan_path.resolve().as_posix()
        if rel in expected and expected[rel] != sha256_file(plan_path):
            problems.append("{} changed since freeze".format(rel))
    if problems:
        raise SystemExit("integrity check failed:\n  " + "\n  ".join(sorted(set(problems))))
    return freeze


def condition_maps(rows: list[dict]) -> dict[str, dict[str, bool]]:
    maps: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in rows:
        if row.get("failure_status") != "ok":
            continue
        base_id = row.get("base_id")
        condition = row.get("condition")
        if base_id in maps[condition]:
            raise SystemExit("duplicate ok row for {}:{}".format(base_id, condition))
        maps[condition][base_id] = bool(row.get("correct"))
    return maps


def condition_stats(rows: list[dict]) -> dict:
    ok = [row for row in rows if row.get("failure_status") == "ok"]
    correct = sum(1 for row in ok if row.get("correct"))
    failures = Counter(row.get("failure_status") for row in rows)
    taxonomy = Counter(row.get("taxonomy") for row in ok)
    normalizer = Counter(
        row.get("normalizer_status") for row in ok if row.get("normalizer_status")
    )
    return {
        "n_rows": len(rows),
        "n_ok": len(ok),
        "correct": correct,
        "accuracy": correct / len(ok) if ok else float("nan"),
        "failures": dict(failures),
        "truncated": sum(1 for row in ok if row.get("truncated")),
        "parse_failures": sum(1 for row in ok if row.get("parse_ok") is False),
        "taxonomy": dict(taxonomy),
        "normalizer_status": dict(normalizer),
        "mean_input_tokens": mean([row.get("input_tokens") or 0 for row in ok]),
        "mean_output_tokens": mean([row.get("output_tokens") or 0 for row in ok]),
        "mean_latency": mean([row.get("latency") or 0.0 for row in ok]),
    }


# --------------------------------------------------------------------------- #
# per-model analysis
# --------------------------------------------------------------------------- #
def analyze_model_mode(
    run: dict,
    source: dict,
    resamples: int,
    seed: int,
    alpha: float,
) -> dict:
    rows = run["rows"]
    maps = condition_maps(rows)
    categories = {
        row["base_id"]: row.get("source_category") or source[row["base_id"]]["source_category"]
        for row in rows
        if row.get("base_id") in source
    }
    by_condition = {}
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row.get("condition") == condition]
        if condition_rows:
            by_condition[condition] = condition_stats(condition_rows)

    primary = []
    english = maps.get("english")
    if english:
        for variant in PRIMARY_COMPARISONS:
            other = maps.get(variant)
            if not other:
                continue
            ids = sorted(set(english) & set(other))
            stats = paired_stats(
                ids,
                english,
                other,
                categories,
                resamples,
                seed,
                "{}:{}:{}:{}".format(run["model_id"], run["mode"], variant, "vs_english"),
            )
            primary.append({"model_id": run["model_id"], "mode": run["mode"], "variant": variant, **stats})
        adjusted = holm([(entry["variant"], entry["mcnemar_p"]) for entry in primary])
        for entry in primary:
            entry["holm_p"] = adjusted[entry["variant"]]
            entry["significant"] = adjusted[entry["variant"]] < alpha

    secondary = []
    if maps.get("darija_ar") and maps.get("arabizi"):
        ids = sorted(set(maps["darija_ar"]) & set(maps["arabizi"]))
        stats = paired_stats(
            ids,
            maps["darija_ar"],
            maps["arabizi"],
            categories,
            resamples,
            seed,
            "{}:{}:{}".format(run["model_id"], run["mode"], "arabizi_vs_darija"),
        )
        secondary.append(
            {
                "model_id": run["model_id"],
                "mode": run["mode"],
                "comparison": "arabizi_vs_darija_ar",
                "first": "darija_ar",
                "second": "arabizi",
                **stats,
            }
        )

    return {
        "run_id": run["run_id"],
        "path": run["path"],
        "model_id": run["model_id"],
        "mode": run["mode"],
        "conditions": sorted(maps),
        "condition_stats": by_condition,
        "primary_comparisons": primary,
        "secondary_comparisons": secondary,
        "n_base_ids": len({row["base_id"] for row in rows}),
        "rows": len(rows),
        "ok_rows": sum(1 for row in rows if row.get("failure_status") == "ok"),
    }


def normalize_vs_direct(
    direct: dict,
    normalize: dict,
    categories: dict[str, str],
    resamples: int,
    seed: int,
) -> list[dict]:
    out = []
    direct_maps = condition_maps(direct["rows"])
    norm_maps = condition_maps(normalize["rows"])
    for condition in CONDITIONS:
        first = direct_maps.get(condition)
        second = norm_maps.get(condition)
        if not first or not second:
            continue
        ids = sorted(set(first) & set(second))
        stats = paired_stats(
            ids,
            first,
            second,
            categories,
            resamples,
            seed,
            "{}:{}:{}".format(direct["model_id"], condition, "normalize_vs_direct"),
        )
        out.append(
            {
                "model_id": direct["model_id"],
                "condition": condition,
                **stats,
            }
        )
    return out


def analyze_english_control(
    control: dict,
    direct: dict | None,
    normalize: dict | None,
    categories: dict[str, str],
    resamples: int,
    seed: int,
) -> dict:
    control_map = condition_maps(control["rows"]).get("english") or {}
    result = {
        "model_id": control["model_id"],
        "run_id": control["run_id"],
        "n_control": len(control_map),
        "vs_direct": None,
        "reproducibility_vs_main_normalize": None,
    }
    if direct:
        direct_map = condition_maps(direct["rows"]).get("english") or {}
        ids = sorted(set(control_map) & set(direct_map))
        result["vs_direct"] = paired_stats(
            ids,
            direct_map,
            control_map,
            categories,
            resamples,
            seed,
            "{}:{}".format(control["model_id"], "english_control_vs_direct"),
        )
    if normalize:
        norm_map = condition_maps(normalize["rows"]).get("english") or {}
        ids = sorted(set(control_map) & set(norm_map))
        result["reproducibility_vs_main_normalize"] = paired_stats(
            ids,
            norm_map,
            control_map,
            categories,
            resamples,
            seed,
            "{}:{}".format(control["model_id"], "english_control_reproducibility"),
        )
    return result


# --------------------------------------------------------------------------- #
# sensitivity subsets
# --------------------------------------------------------------------------- #
def load_subsets(data_path: Path, labels_path: Path) -> dict[str, set[str]]:
    subsets: dict[str, set[str]] = {}
    aligned = read_jsonl(data_path)
    if aligned:
        flagged = set()
        for row in aligned:
            flags = row.get("qa_flags") or []
            if flags:
                flagged.add(row["base_id"])
        subsets["exclude_any_flagged_item"] = set(
            row["base_id"] for row in aligned
        ) - flagged
        by_base: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in aligned:
            by_base[row["base_id"]][row["condition"]] = row
        human_valid = set()
        for base_id, conditions in by_base.items():
            if all(
                (conditions.get(condition) or {}).get("review_status") == "audited_valid"
                for condition in VARIANTS
            ):
                human_valid.add(base_id)
        subsets["human_validated_subset_only"] = human_valid
    labels = read_jsonl(labels_path)
    if labels:
        needs_edit = {row["base_id"] for row in labels if "needs_edit" in (row.get("reviewer_1"), row.get("reviewer_2"))}
        all_ids = subsets.get("exclude_any_flagged_item")
        if all_ids is not None:
            subsets["exclude_any_flagged_item"] = all_ids - needs_edit
    return subsets


def subset_comparisons(
    run: dict,
    ids: set[str],
    categories: dict[str, str],
) -> list[dict]:
    maps = condition_maps(run["rows"])
    english = maps.get("english") or {}
    out = []
    for variant in PRIMARY_COMPARISONS:
        other = maps.get(variant) or {}
        common = sorted(set(english) & set(other) & ids)
        if not common:
            continue
        first_correct = sum(1 for base_id in common if english[base_id])
        second_correct = sum(1 for base_id in common if other[base_id])
        b = sum(1 for base_id in common if english[base_id] and not other[base_id])
        c = sum(1 for base_id in common if not english[base_id] and other[base_id])
        out.append(
            {
                "model_id": run["model_id"],
                "mode": run["mode"],
                "variant": variant,
                "n": len(common),
                "accuracy_english": first_correct / len(common),
                "accuracy_variant": second_correct / len(common),
                "diff": (second_correct - first_correct) / len(common),
                "mcnemar_p": mcnemar_exact(b, c),
            }
        )
    return out


def strata_comparisons(
    run: dict,
    source: dict,
    key_fn,
    label: str,
) -> list[dict]:
    maps = condition_maps(run["rows"])
    english = maps.get("english") or {}
    strata: dict[str, list[str]] = defaultdict(list)
    for base_id in english:
        if base_id in source:
            strata[key_fn(source[base_id])].append(base_id)
    out = []
    for stratum, base_ids in sorted(strata.items()):
        if len(base_ids) < MIN_STRATUM:
            continue
        for variant in PRIMARY_COMPARISONS:
            other = maps.get(variant) or {}
            common = sorted(set(base_ids) & set(other))
            if len(common) < MIN_STRATUM:
                continue
            first_correct = sum(1 for base_id in common if english[base_id])
            second_correct = sum(1 for base_id in common if other[base_id])
            b = sum(1 for base_id in common if english[base_id] and not other[base_id])
            c = sum(1 for base_id in common if not english[base_id] and other[base_id])
            out.append(
                {
                    "model_id": run["model_id"],
                    "mode": run["mode"],
                    "stratum_type": label,
                    "stratum": stratum,
                    "variant": variant,
                    "n": len(common),
                    "diff": (second_correct - first_correct) / len(common),
                    "mcnemar_p": mcnemar_exact(b, c),
                }
            )
    return out


# --------------------------------------------------------------------------- #
# error taxonomy companion file
# --------------------------------------------------------------------------- #
def error_split_summary(out_dir: Path) -> dict:
    summary = {}
    for path in sorted(out_dir.glob("error_taxonomy_*.csv")):
        counts: Counter = Counter()
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                counts[row.get("split") or "unknown"] += 1
        summary[path.stem.replace("error_taxonomy_", "")] = dict(counts)
    return summary


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def pct(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return "{:.1f}%".format(100.0 * value)


def report_markdown(results: dict) -> str:
    lines = [
        "# Darija tool-calling experiment — generated analysis",
        "",
        "Generated by `scripts/20_analyze.py` at {} from saved run files.".format(
            results["generated_utc"]
        ),
        "Every value below is computed from the files listed in the provenance section.",
        "",
    ]
    if results.get("provisional"):
        lines += [
            "> **PROVISIONAL — the human audit has not run. Do not report these numbers.**",
            "",
        ]
    lines += [
        "## Provenance",
        "",
    ]
    freeze = results.get("freeze") or {}
    if freeze:
        lines += [
            "- dataset: `{}` sha256 `{}`".format(
                freeze.get("dataset", {}).get("path"),
                str(freeze.get("dataset", {}).get("sha256"))[:16],
            ),
            "- frozen at: {}".format(freeze.get("created_utc")),
            "- frozen models: {}".format(", ".join(sorted((freeze.get("models") or {}).keys())) or "NA"),
            "- analysis scope: {}".format(", ".join(results.get("analysis_scope") or []) or "NA"),
        ]
    else:
        lines.append("- **no verified freeze** (analysis run with --allow-unfrozen)")
    lines += ["- analysis plan: `{}` sha256 `{}`".format(results["plan_path"], results["plan_sha256"][:16]), ""]
    lines += ["| run | model | mode | rows | ok | failures | sha256 |", "|---|---|---|---|---|---|---|"]
    for run in results["runs"]:
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | `{}` |".format(
                run["run_id"],
                run["model_id"],
                run["mode"],
                run["rows"],
                run["ok_rows"],
                run.get("failure_summary") or "{}",
                run["sha256"][:16],
            )
        )

    lines += ["", "## Accuracy by condition", ""]
    for model, modes in sorted(results["models"].items()):
        for mode, block in sorted(modes.items()):
            if not isinstance(block, dict) or "condition_stats" not in block:
                continue
            lines += ["### {} — {}".format(model, mode), ""]
            lines += [
                "| condition | n ok | correct | accuracy | infra failures | truncated | parse failures |",
                "|---|---|---|---|---|---|---|",
            ]
            for condition in CONDITIONS:
                stats = block["condition_stats"].get(condition)
                if not stats:
                    continue
                failures = sum(
                    count
                    for status, count in stats["failures"].items()
                    if status != "ok"
                )
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} |".format(
                        condition,
                        stats["n_ok"],
                        stats["correct"],
                        pct(stats["accuracy"]),
                        failures,
                        stats["truncated"],
                        stats["parse_failures"],
                    )
                )
            lines.append("")

    if results["primary_comparisons"]:
        lines += ["## Primary paired comparisons (English vs variant)", ""]
        lines += [
            "| model | mode | variant | n | English | variant | diff | 95% CI | b | c | McNemar p | Holm p | sig |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for entry in results["primary_comparisons"]:
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {} | {} | {} | {} | {} |".format(
                    entry["model_id"],
                    entry["mode"],
                    entry["variant"],
                    entry["n"],
                    pct(entry["accuracy_first"]),
                    pct(entry["accuracy_second"]),
                    entry["diff"],
                    entry["ci_low"],
                    entry["ci_high"],
                    entry["b_first_correct_second_wrong"],
                    entry["c_first_wrong_second_correct"],
                    fmt_float(entry["mcnemar_p"], 4),
                    fmt_float(entry["holm_p"], 4),
                    "yes" if entry["significant"] else "no",
                )
            )
        lines.append("")

    if results["secondary_comparisons"]:
        lines += ["## Secondary: darija_ar vs arabizi (own Holm correction)", ""]
        lines += ["| model | mode | diff (arabizi - darija) | 95% CI | b | c | McNemar p | Holm p | sig |", "|---|---|---|---|---|---|---|---|---|"]
        for entry in results["secondary_comparisons"]:
            lines.append(
                "| {} | {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {} | {} | {} | {} | {} |".format(
                    entry["model_id"],
                    entry["mode"],
                    entry["diff"],
                    entry["ci_low"],
                    entry["ci_high"],
                    entry["b_first_correct_second_wrong"],
                    entry["c_first_wrong_second_correct"],
                    fmt_float(entry["mcnemar_p"], 4),
                    fmt_float(entry.get("holm_p"), 4),
                    "yes" if entry.get("significant") else "no",
                )
            )
        lines.append("")

    if results["normalize_vs_direct"]:
        lines += ["## Normalize-then-call vs direct calling", ""]
        lines += ["| model | condition | n | direct | normalize | diff | 95% CI | McNemar p | Holm p | sig |", "|---|---|---|---|---|---|---|---|---|---|"]
        for entry in results["normalize_vs_direct"]:
            lines.append(
                "| {} | {} | {} | {} | {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {} | {} | {} |".format(
                    entry["model_id"],
                    entry["condition"],
                    entry["n"],
                    pct(entry["accuracy_first"]),
                    pct(entry["accuracy_second"]),
                    entry["diff"],
                    entry["ci_low"],
                    entry["ci_high"],
                    fmt_float(entry["mcnemar_p"], 4),
                    fmt_float(entry.get("holm_p"), 4),
                    "yes" if entry.get("significant") else "no",
                )
            )
        lines.append("")

    if results["english_control"]:
        lines += ["## English normalisation control", ""]
        lines += ["| model | n | direct English | normalised English | diff | 95% CI | McNemar p |", "|---|---|---|---|---|---|---|"]
        for entry in results["english_control"]:
            stats = entry.get("vs_direct") or {}
            lines.append(
                "| {} | {} | {} | {} | {:+.3f} | [{:+.3f}, {:+.3f}] | {} |".format(
                    entry["model_id"],
                    stats.get("n", 0),
                    pct(stats.get("accuracy_first")),
                    pct(stats.get("accuracy_second")),
                    stats.get("diff", float("nan")),
                    stats.get("ci_low", float("nan")),
                    stats.get("ci_high", float("nan")),
                    fmt_float(stats.get("mcnemar_p"), 4),
                )
            )
        lines.append("")

    lines += ["## Hypotheses", ""]
    for name, hypothesis in sorted(results["hypotheses"].items()):
        lines += ["### {}".format(name), "", hypothesis["text"], "", "**Status: {}**".format(hypothesis["status"]), ""]
        if hypothesis.get("evidence"):
            lines += ["- {}".format(item) for item in hypothesis["evidence"]]
            lines.append("")
        if hypothesis.get("note"):
            lines += [hypothesis["note"], ""]

    if results["sensitivity"]:
        lines += ["## Sensitivity analyses", ""]
        for name, block in results["sensitivity"].items():
            lines.append("### {}".format(name))
            lines.append("")
            if block.get("note"):
                lines += [block["note"], ""]
            rows = block.get("comparisons") or []
            if rows:
                lines += ["| model | mode | stratum | variant | n | diff | McNemar p |", "|---|---|---|---|---|---|---|"]
                for entry in rows[:60]:
                    lines.append(
                        "| {} | {} | {} | {} | {} | {:+.3f} | {} |".format(
                            entry["model_id"],
                            entry["mode"],
                            entry.get("stratum", ""),
                            entry["variant"],
                            entry["n"],
                            entry["diff"],
                            fmt_float(entry["mcnemar_p"], 4),
                        )
                    )
                if len(rows) > 60:
                    lines.append("| … | | | | | | |")
            lines.append("")

    if results["error_taxonomy"]:
        lines += ["## Error taxonomy", ""]
        lines += ["| model | mode | condition | taxonomy | count |", "|---|---|---|---|---|"]
        for entry in results["error_taxonomy"]["counts"]:
            lines.append(
                "| {} | {} | {} | {} | {} |".format(
                    entry["model_id"], entry["mode"], entry["condition"], entry["taxonomy"], entry["count"]
                )
            )
        lines.append("")
        if results["error_taxonomy"].get("wrong_value_split"):
            lines += ["### wrong_value: surface-form vs semantic", ""]
            lines += ["| run | split | count |", "|---|---|---|"]
            for run, splits in sorted(results["error_taxonomy"]["wrong_value_split"].items()):
                for split, count in sorted(splits.items()):
                    lines.append("| {} | {} | {} |".format(run, split, count))
            lines.append("")

    lines += [
        "## Reading notes",
        "",
        "- Accuracy is computed on `failure_status == ok` rows only; infrastructure failures are reported separately.",
        "- Paired tests use only base IDs present for both conditions in that run.",
        "- `diff` is the variant minus the reference (English, direct, or darija_ar as labelled).",
        "- Bootstrap intervals are stratified by `source_category` and resample base IDs, not requests.",
        "- Holm correction is applied within the preregistered family described in the headings.",
        "- Human audit covers a stratified sample; sensitivity analyses that restrict to audited items are exploratory.",
        "",
    ]
    return "\n".join(lines)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "model_id",
        "mode",
        "condition",
        "n_ok",
        "correct",
        "accuracy",
        "n_paired_vs_english",
        "diff_vs_english",
        "ci_low",
        "ci_high",
        "mcnemar_p",
        "holm_p",
        "significant",
        "infra_failures",
        "truncated",
        "parse_failures",
        "mean_input_tokens",
        "mean_output_tokens",
        "mean_latency",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_paired_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "family",
        "model_id",
        "mode",
        "condition_or_variant",
        "n",
        "accuracy_reference",
        "accuracy_condition",
        "diff",
        "ci_low",
        "ci_high",
        "b_reference_correct_condition_wrong",
        "c_reference_wrong_condition_correct",
        "mcnemar_p",
        "holm_p",
        "significant",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=None, help="raw or evaluated JSONL files")
    parser.add_argument("--evaluated-dir", default=str(ROOT / "runs/evaluated"))
    parser.add_argument("--out-dir", default=str(ROOT / "analysis"))
    parser.add_argument("--plan", default=str(ROOT / "configs/analysis_plan_frozen.yaml"))
    parser.add_argument("--freeze", default=str(ROOT / "data/validated/FREEZE.json"))
    parser.add_argument("--data", default=str(ROOT / "data/validated/aligned_final.jsonl"))
    parser.add_argument("--audit-labels", default=str(ROOT / "data/manifests/audit_labels.jsonl"))
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated analysis scope for API-served models; each must have "
        "complete direct, normalize and English-control runs (default: FREEZE.json models)",
    )
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="analyse a provisional (pre-audit) run; refuses to mix it with canonical runs",
    )
    args = parser.parse_args(argv)

    plan_path = Path(args.plan)
    if not plan_path.exists():
        plan_path = ROOT / "configs/analysis_plan.yaml"
    plan = load_yaml(plan_path) if plan_path.exists() else {}
    alpha = float(plan.get("alpha", DEFAULT_ALPHA))
    resamples = int(args.resamples)

    if args.runs:
        paths = [Path(path) for path in args.runs]
    elif args.provisional:
        paths = sorted((ROOT / "runs/raw").glob("*_provisional.jsonl"))
    else:
        paths = [
            path
            for path in sorted((ROOT / "runs/raw").glob("*.jsonl"))
            if not path.stem.endswith("_provisional")
        ]
    if not paths:
        raise SystemExit(
            "no run files found under runs/raw. Run the experiment first, or pass --runs."
        )
    runs = collect_runs(paths, Path(args.evaluated_dir))
    if not runs:
        raise SystemExit("all selected run files are empty")

    freeze = check_freeze(
        runs, Path(args.freeze), plan_path, args.allow_unfrozen, args.provisional
    )
    source = load_source()
    main_runs, controls = assign_roles(runs)
    scope = [model_id.strip() for model_id in args.models.split(",") if model_id.strip()] if args.models else None
    check_coverage(main_runs, controls, freeze, args.allow_unfrozen, scope)

    models: dict[str, dict] = defaultdict(dict)
    primary_all = []
    secondary_all = []
    normalize_entries = []
    categories_by_run: dict[tuple[str, str], dict[str, str]] = {}
    run_summaries = []

    for (model_id, mode), run in sorted(main_runs.items()):
        block = analyze_model_mode(run, source, resamples, args.seed, alpha)
        models[model_id][mode] = block
        primary_all.extend(block["primary_comparisons"])
        for entry in block["secondary_comparisons"]:
            secondary_all.append(entry)
        categories_by_run[(model_id, mode)] = {
            row["base_id"]: row.get("source_category") or source[row["base_id"]]["source_category"]
            for row in run["rows"]
            if row.get("base_id") in source
        }
        failures = Counter(row.get("failure_status") for row in run["rows"])
        run_summaries.append(
            {
                "run_id": run["run_id"],
                "path": run["path"],
                "model_id": run["model_id"],
                "mode": run["mode"],
                "rows": len(run["rows"]),
                "ok_rows": sum(1 for row in run["rows"] if row.get("failure_status") == "ok"),
                "failure_summary": dict(failures),
                "sha256": run["sha256"],
            }
        )

    for model_id in sorted(controls):
        control = controls[model_id]
        direct = main_runs.get((model_id, "direct"))
        normalize = main_runs.get((model_id, "normalize"))
        categories = categories_by_run.get((model_id, "direct")) or categories_by_run.get(
            (model_id, "normalize")
        ) or {}
        entry = analyze_english_control(control, direct, normalize, categories, resamples, args.seed)
        entry["run_id"] = control["run_id"]
        models[model_id].setdefault("english_control", {
            "run_id": control["run_id"],
            "path": control["path"],
            "rows": len(control["rows"]),
            "ok_rows": sum(1 for row in control["rows"] if row.get("failure_status") == "ok"),
        })
        models[model_id]["english_control"]["comparison"] = entry
        run_summaries.append(
            {
                "run_id": control["run_id"],
                "path": control["path"],
                "model_id": model_id,
                "mode": "english_normalize",
                "rows": len(control["rows"]),
                "ok_rows": sum(1 for row in control["rows"] if row.get("failure_status") == "ok"),
                "failure_summary": dict(Counter(row.get("failure_status") for row in control["rows"])),
                "sha256": control["sha256"],
            }
        )

    # H2 gets its own Holm correction across models, per mode.
    for mode in ("direct", "normalize"):
        family = [entry for entry in secondary_all if entry["mode"] == mode]
        adjusted = holm(
            [
                ("{}:{}".format(entry["model_id"], entry["mode"]), entry["mcnemar_p"])
                for entry in family
            ]
        )
        for entry in family:
            entry["holm_p"] = adjusted["{}:{}".format(entry["model_id"], entry["mode"])]
            entry["significant"] = entry["holm_p"] < alpha

    # Direct vs normalize, paired per condition, with Holm across all variant tests.
    for model_id in sorted(models):
        direct = main_runs.get((model_id, "direct"))
        normalize = main_runs.get((model_id, "normalize"))
        if not direct or not normalize:
            continue
        categories = categories_by_run.get((model_id, "direct")) or {}
        normalize_entries.extend(
            normalize_vs_direct(direct, normalize, categories, resamples, args.seed)
        )

    variant_entries = [entry for entry in normalize_entries if entry["condition"] in PRIMARY_COMPARISONS]
    normalize_adjusted = holm(
        [
            (
                "{}:{}".format(entry["model_id"], entry["condition"]),
                entry["mcnemar_p"],
            )
            for entry in variant_entries
        ]
    )
    for entry in variant_entries:
        key = "{}:{}".format(entry["model_id"], entry["condition"])
        entry["holm_p"] = normalize_adjusted[key]
        entry["significant"] = entry["holm_p"] < alpha
    for entry in normalize_entries:
        if "holm_p" not in entry:
            entry["holm_p"] = float("nan")
            entry["significant"] = False

    # English control family: Holm across models.
    control_entries = [
        models[model_id]["english_control"]["comparison"]
        for model_id in sorted(controls)
        if models[model_id]["english_control"]["comparison"].get("vs_direct")
    ]
    control_adjusted = holm(
        [
            ("{}:english_control".format(entry["model_id"]), entry["vs_direct"]["mcnemar_p"])
            for entry in control_entries
        ]
    )
    for entry in control_entries:
        key = "{}:english_control".format(entry["model_id"])
        entry["vs_direct"]["holm_p"] = control_adjusted[key]
        entry["vs_direct"]["significant"] = control_adjusted[key] < alpha

    # Normalisation-corruption audit, if scripts/24_normalization_audit.py has run.
    audit = read_json(Path(args.out_dir) / "normalization_audit.json") or {}
    corruption_available = bool(audit.get("runs"))
    corruption_by_run: dict[str, dict] = {}
    for run_id, block in (audit.get("runs") or {}).items():
        corruption_by_run[run_id] = block.get("by_condition") or {}

    hypotheses = {}
    evidence_h1 = []
    for entry in primary_all:
        if entry["mode"] != "direct":
            continue
        if entry["variant"] in ALGERIAN and entry.get("holm_p", 1.0) < alpha and entry["diff"] < 0:
            evidence_h1.append(
                "{}: {} is {:.1f} points below English (Holm p={:.4f}, 95% CI [{:+.3f}, {:+.3f}])".format(
                    entry["model_id"],
                    entry["variant"],
                    100 * (-entry["diff"]),
                    entry["holm_p"],
                    entry["ci_low"],
                    entry["ci_high"],
                )
            )
    hypotheses["H1"] = {
        "text": "For at least one evaluated model, at least one Algerian condition has lower paired accuracy than English.",
        "status": "supported" if evidence_h1 else "not supported",
        "evidence": evidence_h1,
    }

    evidence_h2 = []
    for entry in secondary_all:
        if entry["mode"] != "direct":
            continue
        if entry.get("holm_p", 1.0) < alpha:
            direction = "arabizi higher" if entry["diff"] > 0 else "darija_ar higher"
            evidence_h2.append(
                "{}: {} ({:+.3f}, Holm p={:.4f})".format(
                    entry["model_id"], direction, entry["diff"], entry["holm_p"]
                )
            )
    hypotheses["H2"] = {
        "text": "darija_ar and arabizi differ in accuracy (two-sided).",
        "status": "supported" if evidence_h2 else "not supported",
        "evidence": evidence_h2,
    }

    normalize_run_ids = {
        model_id: run["run_id"]
        for (model_id, mode), run in main_runs.items()
        if mode == "normalize"
    }
    h3_accuracy = [
        entry
        for entry in variant_entries
        if entry.get("holm_p", 1.0) < alpha and entry["diff"] > 0
    ]
    corruption_rates = []
    for entry in h3_accuracy:
        normalize_run_id = normalize_run_ids.get(entry["model_id"], "")
        by_condition = corruption_by_run.get(normalize_run_id) or {}
        stats = by_condition.get(entry["condition"]) or {}
        if "rate" in stats:
            corruption_rates.append(stats["rate"])
    if not h3_accuracy:
        h3_status = "not supported (no significant normalisation gain)"
        h3_note = ""
    elif not corruption_available:
        h3_status = "partially evaluated (accuracy gain found; corruption audit missing)"
        h3_note = "Run scripts/24_normalization_audit.py to measure argument corruption."
    elif not corruption_rates or max(corruption_rates) <= 0:
        h3_status = "not supported (accuracy gain without measurable corruption)"
        h3_note = "The audit found no protected-span/digit/negation corruption on the improving conditions."
    else:
        h3_status = "supported"
        h3_note = ""
    hypotheses["H3"] = {
        "text": "Normalize-then-call improves accuracy in at least one prespecified condition for at least one model, but introduces measurable argument corruption.",
        "status": h3_status,
        "evidence": [
            "{}: {} {:+.3f} (Holm p={:.4f})".format(
                entry["model_id"], entry["condition"], entry["diff"], entry["holm_p"]
            )
            for entry in h3_accuracy
        ]
        + [
            "corruption rate on improving conditions: {}".format(
                ", ".join("{:.3f}".format(rate) for rate in corruption_rates)
            )
            if corruption_rates
            else ""
        ],
        "note": h3_note,
        "corruption_available": corruption_available,
    }

    # Sensitivity analyses.
    subsets = load_subsets(Path(args.data), Path(args.audit_labels))
    sensitivity = {}
    for name, ids in subsets.items():
        if not ids:
            sensitivity[name] = {"note": "no items available (missing or empty subset)", "comparisons": []}
            continue
        comparisons = []
        for (model_id, mode), run in sorted(main_runs.items()):
            if mode != "direct":
                continue
            categories = categories_by_run.get((model_id, mode)) or {}
            comparisons.extend(subset_comparisons(run, ids, categories))
        sensitivity[name] = {
            "note": "Restricted to {} base items; exploratory, lower power.".format(len(ids)),
            "comparisons": comparisons,
        }

    strata_rows = []
    for (model_id, mode), run in sorted(main_runs.items()):
        if mode != "direct":
            continue
        strata_rows.extend(
            strata_comparisons(
                run,
                source,
                lambda item: item["source_category"],
                "source_category",
            )
        )
        strata_rows.extend(
            strata_comparisons(
                run,
                source,
                lambda item: "tools={}".format(len(item["tools"])),
                "num_tools",
            )
        )
        strata_rows.extend(
            strata_comparisons(
                run,
                source,
                lambda item: "gold_calls={}".format(
                    min(len(item["original_gold"]), 3)
                ),
                "num_gold_calls",
            )
        )
    sensitivity["by_source_category"] = {"comparisons": [row for row in strata_rows if row["stratum_type"] == "source_category"]}
    sensitivity["by_num_tools_and_num_gold_calls"] = {
        "comparisons": [row for row in strata_rows if row["stratum_type"] != "source_category"]
    }

    taxonomy_counts = []
    for model_id, modes in sorted(models.items()):
        for mode, block in sorted(modes.items()):
            if not isinstance(block, dict) or "condition_stats" not in block:
                continue
            for condition, stats in sorted((block.get("condition_stats") or {}).items()):
                for tax, count in sorted(stats["taxonomy"].items()):
                    taxonomy_counts.append(
                        {"model_id": model_id, "mode": mode, "condition": condition, "taxonomy": tax, "count": count}
                    )
    error_taxonomy = {
        "counts": taxonomy_counts,
        "wrong_value_split": error_split_summary(Path(args.out_dir)),
    }

    try:
        plan_ref = plan_path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        plan_ref = plan_path.resolve().as_posix()

    results = {
        "generated_utc": utc_now(),
        "script": "scripts/20_analyze.py",
        "plan_path": plan_ref,
        "plan_sha256": sha256_file(plan_path) if plan_path.exists() else "",
        "freeze": freeze,
        "provisional": bool((freeze or {}).get("provisional")),
        "analysis_scope": scope or sorted((freeze or {}).get("models") or {}),
        "runs": run_summaries,
        "models": models,
        "primary_comparisons": primary_all,
        "secondary_comparisons": secondary_all,
        "normalize_vs_direct": normalize_entries,
        "english_control": control_entries,
        "hypotheses": hypotheses,
        "sensitivity": sensitivity,
        "error_taxonomy": error_taxonomy,
        "settings": {
            "resamples": resamples,
            "seed": args.seed,
            "alpha": alpha,
            "bootstrap_unit": "base_id, stratified by source_category",
            "interval": "95% percentile",
            "mcnemar": "exact two-sided",
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "main_results.json", results)

    summary_rows = []
    for model_id, modes in sorted(models.items()):
        for mode, block in sorted(modes.items()):
            if not isinstance(block, dict) or "condition_stats" not in block:
                continue
            comparison_by_variant = {entry["variant"]: entry for entry in block["primary_comparisons"]}
            for condition, stats in sorted(block["condition_stats"].items()):
                comparison = comparison_by_variant.get(condition)
                failures = sum(count for status, count in stats["failures"].items() if status != "ok")
                summary_rows.append(
                    {
                        "model_id": model_id,
                        "mode": mode,
                        "condition": condition,
                        "n_ok": stats["n_ok"],
                        "correct": stats["correct"],
                        "accuracy": round(stats["accuracy"], 6) if stats["n_ok"] else "",
                        "n_paired_vs_english": (comparison or {}).get("n", ""),
                        "diff_vs_english": round(comparison["diff"], 6) if comparison else "",
                        "ci_low": round(comparison["ci_low"], 6) if comparison else "",
                        "ci_high": round(comparison["ci_high"], 6) if comparison else "",
                        "mcnemar_p": round(comparison["mcnemar_p"], 6) if comparison else "",
                        "holm_p": round(comparison["holm_p"], 6) if comparison else "",
                        "significant": ("yes" if comparison["significant"] else "no") if comparison else "",
                        "infra_failures": failures,
                        "truncated": stats["truncated"],
                        "parse_failures": stats["parse_failures"],
                        "mean_input_tokens": round(stats["mean_input_tokens"], 1) if stats["n_ok"] else "",
                        "mean_output_tokens": round(stats["mean_output_tokens"], 1) if stats["n_ok"] else "",
                        "mean_latency": round(stats["mean_latency"], 3) if stats["n_ok"] else "",
                    }
                )
    write_summary_csv(out_dir / "summary_all.csv", summary_rows)

    paired_rows = []
    for entry in primary_all:
        paired_rows.append(
            {
                "family": "vs_english",
                "model_id": entry["model_id"],
                "mode": entry["mode"],
                "condition_or_variant": entry["variant"],
                "n": entry["n"],
                "accuracy_reference": round(entry["accuracy_first"], 6),
                "accuracy_condition": round(entry["accuracy_second"], 6),
                "diff": round(entry["diff"], 6),
                "ci_low": round(entry["ci_low"], 6),
                "ci_high": round(entry["ci_high"], 6),
                "b_reference_correct_condition_wrong": entry["b_first_correct_second_wrong"],
                "c_reference_wrong_condition_correct": entry["c_first_wrong_second_correct"],
                "mcnemar_p": round(entry["mcnemar_p"], 6),
                "holm_p": round(entry["holm_p"], 6),
                "significant": "yes" if entry["significant"] else "no",
            }
        )
    for entry in secondary_all:
        paired_rows.append(
            {
                "family": "arabizi_vs_darija",
                "model_id": entry["model_id"],
                "mode": entry["mode"],
                "condition_or_variant": "arabizi|darija_ar",
                "n": entry["n"],
                "accuracy_reference": round(entry["accuracy_first"], 6),
                "accuracy_condition": round(entry["accuracy_second"], 6),
                "diff": round(entry["diff"], 6),
                "ci_low": round(entry["ci_low"], 6),
                "ci_high": round(entry["ci_high"], 6),
                "b_reference_correct_condition_wrong": entry["b_first_correct_second_wrong"],
                "c_reference_wrong_condition_correct": entry["c_first_wrong_second_correct"],
                "mcnemar_p": round(entry["mcnemar_p"], 6),
                "holm_p": round(entry["holm_p"], 6),
                "significant": "yes" if entry["significant"] else "no",
            }
        )
    for entry in normalize_entries:
        paired_rows.append(
            {
                "family": "normalize_vs_direct",
                "model_id": entry["model_id"],
                "mode": "normalize",
                "condition_or_variant": entry["condition"],
                "n": entry["n"],
                "accuracy_reference": round(entry["accuracy_first"], 6),
                "accuracy_condition": round(entry["accuracy_second"], 6),
                "diff": round(entry["diff"], 6),
                "ci_low": round(entry["ci_low"], 6),
                "ci_high": round(entry["ci_high"], 6),
                "b_reference_correct_condition_wrong": entry["b_first_correct_second_wrong"],
                "c_reference_wrong_condition_correct": entry["c_first_wrong_second_correct"],
                "mcnemar_p": round(entry["mcnemar_p"], 6),
                "holm_p": round(entry["holm_p"], 6) if not math.isnan(entry["holm_p"]) else "",
                "significant": "yes" if entry["significant"] else "no",
            }
        )
    write_paired_csv(out_dir / "paired_comparisons.csv", paired_rows)

    report = report_markdown(results)
    (out_dir / "report.md").write_text(report, encoding="utf-8")

    print("analysed {} run(s): {}".format(len(run_summaries), ", ".join(run["run_id"] for run in run_summaries)))
    for name, hypothesis in sorted(hypotheses.items()):
        print("{}: {}".format(name, hypothesis["status"]))
    print("wrote {} , {} , {}".format(
        out_dir / "main_results.json", out_dir / "summary_all.csv", out_dir / "report.md"
    ))
    if results["provisional"]:
        print("!! PROVISIONAL analysis: human audit not run; do not report these numbers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
