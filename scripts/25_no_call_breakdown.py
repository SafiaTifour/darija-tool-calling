#!/usr/bin/env python3
"""Classify zero-tool-call responses (taxonomy `no_call_refusal`).

`no_call_refusal` is what `scripts/official_checker.py` returns when the parsed
call list is empty; it records *that* no call was emitted, never *why*.  This
script buckets the saved response text of every such direct-mode row so a claim
about the bucket's contents can be checked against an artifact:

  empty response, apology / cannot-comply, clarifying question, plan narration,
  question (ends with '?'), other prose.

The classification is a heuristic applied in that fixed order; first match wins.
It is exploratory and post hoc, not a preregistered outcome.

    python scripts/25_no_call_breakdown.py --out-dir analysis/api
    python scripts/25_no_call_breakdown.py --runs runs/evaluated/*.jsonl

Writes no_call_breakdown.json and .md.  Delete nothing; rows are only counted.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import ROOT, read_jsonl, sha256_file, utc_now, write_json  # noqa: E402

# Order matters: the first matching class is assigned.
RULES = [
    (
        "apology",
        re.compile(r"\b(sorry|cannot|can't|can not|unable|not able)\b", re.IGNORECASE),
        "regret or inability phrasing",
    ),
    (
        "clarifying_question",
        re.compile(
            r"(please provide"
            r"|could you (please )?(provide|specify|tell|confirm)"
            r"|need (the|more|additional) (information|details)"
            r"|what is the)",
            re.IGNORECASE,
        ),
        "explicit request for missing input",
    ),
    (
        "plan_narration",
        re.compile(
            r"(i will use|i'll use|i will call|i'll call|we will use"
            r"|to (find|get|retrieve|calculate).{0,60}i will"
            r"|here('s| is) (the|my) plan|following steps)",
            re.IGNORECASE,
        ),
        "describes the call it would make instead of making it",
    ),
]


def response_text(row: dict) -> str:
    raw = row.get("raw_response")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str):
            return content
    return ""


def classify(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return "empty_response"
    for name, pattern, _ in RULES:
        if pattern.search(stripped):
            return name
    if stripped.endswith("?"):
        return "question"
    return "other_prose"


CLASS_ORDER = ["empty_response", "apology", "clarifying_question", "plan_narration", "question", "other_prose"]

ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--out-dir", default=str(ROOT / "analysis"))
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="include provisional runs; refuses to mix them with canonical runs",
    )
    args = parser.parse_args(argv)

    if args.runs:
        paths = [Path(path) for path in args.runs]
    else:
        paths = [
            path
            for path in sorted((ROOT / "runs/evaluated").glob("*.jsonl"))
            if path.stem.endswith("_provisional") == args.provisional
        ]
    if not paths:
        raise SystemExit("no evaluated run files found; pass --runs")

    run_files: dict[str, dict] = {}
    # model_id -> condition -> Counter of classes; plus denominators
    counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    totals: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    arabic_script: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen: dict[tuple, str] = {}

    for path in paths:
        rows = [row for row in read_jsonl(path) if row.get("mode") == "direct"]
        if not rows:
            continue
        mixed = {bool(row.get("provisional")) for row in rows}
        if mixed != {args.provisional}:
            raise SystemExit(
                "{}: provisional={} rows in a provisional={} breakdown; "
                "pass --provisional for pre-audit runs".format(
                    path, sorted(mixed), args.provisional
                )
            )
        run_id = rows[0].get("run_id") or path.stem
        run_files[run_id] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "model_id": rows[0].get("model_id"),
        }
        for row in rows:
            key = (row.get("model_id"), row.get("base_id"), row.get("condition"))
            if key in seen:
                raise SystemExit(
                    "duplicate row {} in {} (already seen in {})".format(
                        key, path, seen[key]
                    )
                )
            seen[key] = str(path)
            model_id = row.get("model_id")
            condition = row.get("condition")
            if row.get("failure_status") != "ok":
                continue
            family = totals[model_id][condition]
            family["ok_rows"] += 1
            if row.get("taxonomy") != "no_call_refusal":
                continue
            text = response_text(row)
            cls = classify(text)
            counts[model_id][condition][cls] += 1
            if ARABIC_SCRIPT_RE.search(text):
                arabic_script[model_id][condition] += 1
            totals[model_id][condition]["no_call_rows"] += 1

    if not totals:
        raise SystemExit("no direct-mode ok rows found in the given runs")

    by_model: dict[str, dict] = {}
    for model_id in sorted(totals):
        by_model[model_id] = {}
        for condition in sorted(totals[model_id]):
            family = totals[model_id][condition]
            no_call = family["no_call_rows"]
            classes = {name: counts[model_id][condition].get(name, 0) for name in CLASS_ORDER}
            by_model[model_id][condition] = {
                "ok_rows": family["ok_rows"],
                "no_call_rows": no_call,
                "no_call_share": (no_call / family["ok_rows"]) if family["ok_rows"] else 0.0,
                "classes": classes,
                "arabic_script_rows": arabic_script[model_id].get(condition, 0),
            }

    report = {
        "generated_utc": utc_now(),
        "label": "exploratory_post_hoc",
        "mode": "direct",
        "definition": {
            "no_call_refusal": "parsed call list is empty (official checker taxonomy)",
            "classes": [
                {"name": name, "rule": pattern.pattern, "description": description}
                for name, pattern, description in RULES
            ]
            + [
                {"name": "question", "rule": "stripped response ends with '?'", "description": ""},
                {"name": "other_prose", "rule": "none of the above", "description": ""},
                {"name": "empty_response", "rule": "no response text saved", "description": ""},
            ],
            "order": "first matching class wins; empty_response is checked first",
            "arabic_script_rows": "no-call rows whose saved response contains Arabic-script characters; the class rules match English cues only",
        },
        "run_files": run_files,
        "by_model": by_model,
        "notes": [
            "Counts describe response text, not model intent or safety behaviour.",
            "Heuristic classes can overlap in meaning; the rules above are the exact definition.",
            "The class rules match English cues; an Arabic-script reply that matches none of them falls into other_prose and is counted in arabic_script_rows.",
        ],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "no_call_breakdown.json", report)

    lines = [
        "# No-call breakdown (exploratory, post hoc)",
        "",
        "Generated by `scripts/25_no_call_breakdown.py` at {}.".format(report["generated_utc"]),
        "Direct mode only. `no_call_refusal` means the parsed call list was empty;",
        "the classes below describe the saved response text, not model intent.",
        "",
        "| model | condition | ok rows | no-call | share | apology | clarifying | plan | question | other | empty | arabic |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model_id, conditions in by_model.items():
        for condition, stats in conditions.items():
            classes = stats["classes"]
            lines.append(
                "| {} | {} | {} | {} | {:.1%} | {} | {} | {} | {} | {} | {} | {} |".format(
                    model_id,
                    condition,
                    stats["ok_rows"],
                    stats["no_call_rows"],
                    stats["no_call_share"],
                    classes["apology"],
                    classes["clarifying_question"],
                    classes["plan_narration"],
                    classes["question"],
                    classes["other_prose"],
                    classes["empty_response"],
                    stats["arabic_script_rows"],
                )
            )
    lines += [
        "",
        "## Rules",
        "",
        "First matching class wins; empty response is checked first.",
        "",
    ]
    for name, pattern, description in RULES:
        lines.append("- `{}`: `{}` ({})".format(name, pattern.pattern, description))
    lines += [
        "- `question`: stripped response ends with `?`.",
        "- `other_prose`: none of the above.",
        "",
    ]
    (out_dir / "no_call_breakdown.md").write_text("\n".join(lines), encoding="utf-8")

    for model_id, conditions in by_model.items():
        for condition, stats in conditions.items():
            if stats["no_call_rows"]:
                print(
                    "  {} / {}: {} of {} ok rows, {}".format(
                        model_id,
                        condition,
                        stats["no_call_rows"],
                        stats["ok_rows"],
                        ", ".join(
                            "{}={}".format(name, count)
                            for name, count in stats["classes"].items()
                            if count
                        ),
                    )
                )
    print("wrote {}".format(out_dir / "no_call_breakdown.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())