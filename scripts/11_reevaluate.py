#!/usr/bin/env python3
"""Re-score saved raw runs with the official BFCL checker.

    python scripts/11_reevaluate.py --runs runs/raw/qwen3-coder-30b-a3b_direct.jsonl

Writes runs/evaluated/<run>.jsonl and a verdict-change report.  The raw files are
never modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import ROOT, load_source, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from official_checker import checker_metadata, evaluate_calls  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "runs/evaluated"))
    parser.add_argument("--report-dir", default=str(ROOT / "analysis"))
    args = parser.parse_args(argv)

    source = load_source()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for run_path in args.runs:
        rows = read_jsonl(run_path)
        changed = 0
        evaluated = []
        for row in rows:
            row = dict(row)
            if row.get("failure_status") == "ok" and row.get("base_id") in source:
                item = source[row["base_id"]]
                verdict = evaluate_calls(
                    item["tools"],
                    item["original_gold"],
                    row.get("parsed_calls") or [],
                    item["bfcl_category"],
                    parse_ok=bool(row.get("parse_ok", True)),
                )
                old = row.get("correct")
                row.update(
                    {
                        "correct": verdict["official_valid"],
                        "official_valid": verdict["official_valid"],
                        "official_error": verdict["official_error"],
                        "official_error_type": verdict["official_error_type"],
                        "taxonomy": verdict["taxonomy"],
                    }
                )
                if old != row["correct"]:
                    changed += 1
            row["reevaluated_utc"] = utc_now()
            evaluated.append(row)
        name = Path(run_path).stem
        write_jsonl(out_dir / f"{name}.jsonl", evaluated)
        ok_rows = [row for row in evaluated if row.get("failure_status") == "ok"]
        summary.append(
            {
                "run": name,
                "rows": len(evaluated),
                "ok_rows": len(ok_rows),
                "correct": sum(1 for row in ok_rows if row.get("correct")),
                "verdict_changes": changed,
                "failure_status": dict(Counter(row.get("failure_status") for row in evaluated)),
                "checker": checker_metadata(),
            }
        )
        print(f"{name}: {len(evaluated)} rows, {changed} verdict changes")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "reevaluation.json", {"generated_utc": utc_now(), "runs": summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
