#!/usr/bin/env python3
"""Measure argument corruption introduced by normalize-then-call.

Compares each saved `normalized_text` with the original `user_text`:

  * protected spans from data/manifests/protected_spans.jsonl,
  * numeric multiset (Arabizi digit-letters are not quantities),
  * negation presence (cross-lingual cue lists),
  * URLs, dates and currency amounts,
  * empty / truncated / unchanged normalizer output.

    python scripts/24_normalization_audit.py --runs runs/raw/*.jsonl

Writes analysis/normalization_audit.json, .csv and .md.  Flags are diagnostics;
they never delete rows.  Columns named `rate` are flagged rows / ok rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import (  # noqa: E402
    CURRENCY_RE,
    DATE_RE,
    ROOT,
    URL_RE,
    arabic_indic_digits,
    numeric_tokens,
    read_jsonl,
    sha256_file,
    utc_now,
    write_json,
)

LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+(?:'[A-Za-zÀ-ÿ]+)?")
ARABIC_WORD_RE = re.compile(r"[\u0600-\u06FF]+")

NEGATION_CUES = {
    "en": {
        "not", "no", "never", "without", "except", "cannot", "none", "neither",
        "nor", "nothing", "nobody", "nowhere", "isn't", "aren't", "don't",
        "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't",
        "shouldn't",
    },
    "fr": {
        "ne", "n", "pas", "jamais", "sans", "aucun", "aucune", "rien",
        "personne", "ni", "non",
    },
    "ar": {
        "ما", "مش", "ماشي", "لا", "غير", "بلا", "بدون", "ولا", "مازال",
        "حتى", "والو", "ماكاش", "ماكانش", "مانيش", "ماعنديش",
    },
    "arabizi": {
        "ma", "machi", "mashi", "la", "bla", "bila", "ghir", "walou",
        "makach", "makaynch", "manich", "ma3ndich", "mazal", "walo",
    },
}
ALL_ORIGINAL_CUES = set().union(*NEGATION_CUES.values())

ASCII_DIGIT_TABLE = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)


def to_ascii_digits(text: str) -> str:
    return (text or "").translate(ASCII_DIGIT_TABLE)


def latin_tokens(text: str) -> set[str]:
    return {token.lower() for token in LATIN_WORD_RE.findall(text or "")}


def arabic_tokens(text: str) -> set[str]:
    return set(ARABIC_WORD_RE.findall(text or ""))


def has_negation(text: str, english_only: bool = False) -> bool:
    latin = latin_tokens(text)
    arabic = arabic_tokens(text)
    if english_only:
        return bool(latin & NEGATION_CUES["en"])
    if arabic:
        # Arabic script text may also contain French or Arabizi in Latin script.
        if arabic & NEGATION_CUES["ar"]:
            return True
    return bool(latin & ALL_ORIGINAL_CUES)


def load_protected_spans(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        spans = [span for span in (row.get("protected_spans") or []) if str(span).strip()]
        out[row["base_id"]] = [str(span) for span in spans]
    return out


def span_present(span: str, text: str) -> bool:
    if span in text:
        return True
    # A Latin word may change case in English prose; identifiers and numbers may not.
    if (
        span.isascii()
        and any(character.isalpha() for character in span)
        and not any(character.isdigit() for character in span)
    ):
        return span.lower() in text.lower()
    return False


def corruption_flags(
    original: str,
    normalized: str,
    protected_spans: list[str],
    condition: str,
    finish_reason: str | None,
) -> list[dict]:
    flags: list[dict] = []
    text = (normalized or "").strip()
    if not text:
        return [{"code": "empty_normalizer_output", "detail": ""}]
    if finish_reason == "length":
        flags.append({"code": "normalizer_truncated", "detail": ""})

    for span in protected_spans:
        if span and not span_present(span, text):
            flags.append({"code": "missing_protected_span", "detail": span[:80]})

    original_numbers = Counter(numeric_tokens(to_ascii_digits(original)))
    normalized_numbers = Counter(numeric_tokens(to_ascii_digits(text)))
    for number, count in original_numbers.items():
        if normalized_numbers.get(number, 0) < count:
            flags.append({"code": "number_missing", "detail": number})
    for number, count in normalized_numbers.items():
        if original_numbers.get(number, 0) < count:
            flags.append({"code": "number_added", "detail": number})

    if condition != "english":
        if has_negation(original) and not has_negation(text, english_only=True):
            flags.append({"code": "negation_dropped", "detail": ""})
        elif not has_negation(original) and has_negation(text, english_only=True):
            flags.append({"code": "negation_added", "detail": ""})
    else:
        original_negation = has_negation(original, english_only=True)
        normalized_negation = has_negation(text, english_only=True)
        if original_negation != normalized_negation:
            flags.append(
                {
                    "code": "negation_dropped" if original_negation else "negation_added",
                    "detail": "english control",
                }
            )

    for url in URL_RE.findall(original):
        if url not in text:
            flags.append({"code": "missing_url", "detail": url[:80]})
    for date in DATE_RE.findall(original):
        if date not in text:
            flags.append({"code": "missing_date", "detail": date})
    for currency in CURRENCY_RE.findall(original):
        if currency not in text:
            flags.append({"code": "missing_currency", "detail": currency[:40]})
    if arabic_indic_digits(text):
        flags.append(
            {"code": "non_ascii_digits", "detail": ",".join(arabic_indic_digits(text)[:3])}
        )
    return flags


def summarize(rows: list[dict]) -> dict:
    flagged = sum(1 for row in rows if row["flags"])
    flags = Counter()
    for row in rows:
        for flag in row["flags"]:
            flags[flag["code"]] += 1
    return {
        "rows": len(rows),
        "flagged": flagged,
        "rate": flagged / len(rows) if rows else 0.0,
        "flags": dict(sorted(flags.items())),
        "empty": sum(1 for row in rows if not (row.get("normalized_text") or "").strip()),
        "unchanged": sum(1 for row in rows if row.get("normalizer_status") == "unchanged"),
        "verbose": sum(1 for row in rows if row.get("normalizer_status") == "verbose"),
        "truncated": sum(1 for row in rows if row.get("finish_reason") == "length"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--protected-spans", default=str(ROOT / "data/manifests/protected_spans.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "analysis"))
    parser.add_argument("--min-rows", type=int, default=1)
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="audit provisional (pre-audit) runs; refuses to mix them with canonical runs",
    )
    args = parser.parse_args(argv)

    if args.runs:
        paths = [Path(path) for path in args.runs]
    else:
        paths = [
            path
            for path in sorted((ROOT / "runs/raw").glob("*.jsonl"))
            if path.stem.endswith("_provisional") == args.provisional
        ]
    if not paths:
        raise SystemExit("no run files found; pass --runs")

    protected = load_protected_spans(Path(args.protected_spans))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_runs = {}
    csv_rows = []
    for path in paths:
        rows = [row for row in read_jsonl(path) if row.get("mode") == "normalize"]
        if not rows:
            continue
        mixed = {bool(row.get("provisional")) for row in rows}
        if mixed != {args.provisional}:
            raise SystemExit(
                "{}: provisional={} rows in a provisional={} audit; "
                "pass --provisional for pre-audit runs".format(path, sorted(mixed), args.provisional)
            )
        ok = [row for row in rows if row.get("failure_status") == "ok"]
        skipped_failures = len(rows) - len(ok)
        audited = []
        for row in ok:
            original = row.get("user_text") or ""
            normalized = row.get("normalized_text")
            if normalized is None:
                continue
            flags = corruption_flags(
                original,
                normalized,
                protected.get(row.get("base_id"), []),
                row.get("condition"),
                row.get("normalizer_finish_reason"),
            )
            audited.append(
                {
                    "run_id": row.get("run_id"),
                    "model_id": row.get("model_id"),
                    "base_id": row.get("base_id"),
                    "condition": row.get("condition"),
                    "normalizer_status": row.get("normalizer_status"),
                    "finish_reason": row.get("normalizer_finish_reason"),
                    "normalized_text": normalized,
                    "flags": flags,
                }
            )
        if not audited:
            continue
        by_condition: dict[str, list[dict]] = defaultdict(list)
        for row in audited:
            by_condition[row["condition"]].append(row)
        run_id = audited[0]["run_id"] or path.stem
        report_runs[run_id] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "model_id": audited[0]["model_id"],
            "mode": "normalize",
            "skipped_failure_rows": skipped_failures,
            "by_condition": {condition: summarize(rows) for condition, rows in sorted(by_condition.items())},
            "overall": summarize(audited),
        }
        for row in audited:
            csv_rows.append(
                {
                    "run_id": row["run_id"],
                    "model_id": row["model_id"],
                    "base_id": row["base_id"],
                    "condition": row["condition"],
                    "normalizer_status": row["normalizer_status"],
                    "finish_reason": row["finish_reason"],
                    "n_flags": len(row["flags"]),
                    "flags": json.dumps(row["flags"], ensure_ascii=False),
                    "normalized_text": row["normalized_text"],
                }
            )
        if len(audited) < args.min_rows:
            print("!! {}: only {} audited rows".format(run_id, len(audited)))

    if not report_runs:
        raise SystemExit("no normalize-mode rows with a normalized_text were found")

    max_rate = max(
        (
            stats["rate"]
            for block in report_runs.values()
            for stats in block["by_condition"].values()
        ),
        default=0.0,
    )
    report = {
        "generated_utc": utc_now(),
        "runs": report_runs,
        "max_condition_rate": max_rate,
        "definitions": {
            "denominator": "ok rows with a normalized_text",
            "flagged": "at least one corruption flag",
            "flags": [
                "empty_normalizer_output",
                "normalizer_truncated",
                "missing_protected_span",
                "number_missing",
                "number_added",
                "negation_dropped",
                "negation_added",
                "missing_url",
                "missing_date",
                "missing_currency",
                "non_ascii_digits",
            ],
        },
    }
    write_json(out_dir / "normalization_audit.json", report)

    with (out_dir / "normalization_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "run_id", "model_id", "base_id", "condition", "normalizer_status",
            "finish_reason", "n_flags", "flags", "normalized_text",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = [
        "# Normalisation corruption audit",
        "",
        "Generated by `scripts/24_normalization_audit.py` at {}.".format(report["generated_utc"]),
        "Flags are heuristics; they route rows for inspection and never delete data.",
        "",
        "| run | condition | rows | flagged | rate | empty | truncated | flags |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run_id, block in sorted(report_runs.items()):
        for condition, stats in sorted(block["by_condition"].items()):
            lines.append(
                "| {} | {} | {} | {} | {:.1%} | {} | {} | {} |".format(
                    run_id,
                    condition,
                    stats["rows"],
                    stats["flagged"],
                    stats["rate"],
                    stats["empty"],
                    stats["truncated"],
                    ", ".join(
                        "{}={}".format(code, count) for code, count in stats["flags"].items()
                    )
                    or "—",
                )
            )
    lines += [
        "",
        "## Definitions",
        "",
        "- denominator: ok normalize rows with a non-null `normalized_text`.",
        "- flagged: at least one corruption flag.",
        "- numeric multiset ignores Arabizi digit-letters (`ta3`, `9ar3at`) but keeps quantities.",
        "- negation compares presence across Arabic/French/Arabizi cues and English output.",
        "",
        "Maximum condition-level corruption rate: {:.1%}".format(max_rate),
        "",
    ]
    (out_dir / "normalization_audit.md").write_text("\n".join(lines), encoding="utf-8")

    print("audited {} normalize run(s)".format(len(report_runs)))
    for run_id, block in sorted(report_runs.items()):
        print(
            "  {}: {} rows, {:.1%} flagged".format(
                run_id, block["overall"]["rows"], block["overall"]["rate"]
            )
        )
    print("max condition rate: {:.1%}".format(max_rate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
