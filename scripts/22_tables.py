#!/usr/bin/env python3
"""LaTeX tables for the paper, generated from saved analysis files.

    python scripts/22_tables.py

Inputs: analysis/main_results.json (required), data/validated/FREEZE.json and
analysis/normalization_audit.json (optional).  Writes analysis/tables/*.tex.
No number in a table is typed by hand.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import CONDITIONS, ROOT, display_model, read_json  # noqa: E402

MODE_ORDER = ["direct", "normalize"]

# "paper" is the single-column layout of paper/main.tex.  "acl" is the
# two-column *ACL layout used by the VarDial submission: wide tables span both
# columns and are set in \scriptsize.
LAYOUT = "paper"


def esc(value) -> str:
    text = str(value)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def pct(value) -> str:
    if value is None:
        return "--"
    if isinstance(value, float) and math.isnan(value):
        return "--"
    return "{:.1f}".format(100.0 * value)


def num(value, digits: int = 3) -> str:
    if value is None:
        return "--"
    if isinstance(value, float) and math.isnan(value):
        return "--"
    return "{:.{}f}".format(value, digits)


def pval(value) -> str:
    if value is None:
        return "--"
    if isinstance(value, float) and math.isnan(value):
        return "--"
    if value < 0.0005:
        return "$<0.001$"
    return "{:.3f}".format(value)


def wrap(caption: str, label: str, body: str, note: str = "", wide: bool = False) -> str:
    acl_wide = LAYOUT == "acl" and wide
    lines = [
        r"\begin{table*}[t]" if acl_wide else r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize" if acl_wide else r"\small",
    ]
    if acl_wide:
        lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines += [
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        body.rstrip(),
    ]
    if note:
        lines += [r"\par\vspace{2pt}\footnotesize " + note]
    lines += [r"\end{table*}" if acl_wide else r"\end{table}", ""]
    return "\n".join(lines)


def model_blocks(results: dict, mode: str) -> dict:
    out = {}
    for model_id, modes in (results.get("models") or {}).items():
        block = modes.get(mode)
        if isinstance(block, dict) and "condition_stats" in block:
            out[model_id] = block
    return out


def table_dataset(freeze: dict | None, results: dict | None = None) -> str | None:
    if not freeze:
        return None
    dataset = freeze.get("dataset") or {}
    by_category = dataset.get("by_category") or {}
    scope = (results or {}).get("analysis_scope") or []
    rows = [
        ("Base items", str(dataset.get("n_items", "--"))),
        ("Requests (items $\\times$ 5 conditions)", str(dataset.get("n_rows", "--"))),
        ("Excluded items", str((freeze.get("exclusions") or {}).get("n", "--"))),
        ("Human-audited items", str((freeze.get("audit") or {}).get("items_audited", "--"))),
        ("Audit Cohen's $\\kappa$", num((freeze.get("audit") or {}).get("kappa"), 3)),
        ("English control items", str((freeze.get("english_control") or {}).get("n", "--"))),
        ("Models (analysis scope)", str(len(scope)) if scope else str(len(freeze.get("models") or {}))),
    ]
    for category in ["simple", "multiple", "parallel", "parallel_multiple"]:
        if category in by_category:
            rows.append(("\\quad " + esc(category), str(by_category[category])))
    body = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Item & Value \\",
        r"\midrule",
    ]
    for name, value in rows:
        body.append("{} & {} \\\\".format(name, value))
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "Frozen dataset composition.",
        "tab:dataset",
        "\n".join(body),
        "English requests are verbatim BFCL items; the four variants are machine translations. A stratified sample of 360 items was human-audited and 10 items were excluded before any model ran.",
    )


def table_accuracy(results: dict, mode: str) -> str | None:
    blocks = model_blocks(results, mode)
    if not blocks:
        return None
    conditions = [condition for condition in CONDITIONS if any(condition in blocks[model]["condition_stats"] for model in blocks)]
    header = " & ".join(["Model"] + [esc(condition) for condition in conditions]) + r" \\"
    body = [
        r"\begin{tabular}{l" + "c" * len(conditions) + "}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for model_id in sorted(blocks):
        values = []
        for condition in conditions:
            stats = blocks[model_id]["condition_stats"].get(condition)
            values.append(pct(stats.get("accuracy")) if stats else "--")
        body.append("{} & {} \\\\".format(esc(display_model(model_id)), " & ".join(values)))
    body += [r"\bottomrule", r"\end{tabular}"]
    label = "tab:accuracy_" + mode
    caption = "{} accuracy by condition (percent of ok requests).".format(
        "Direct-call" if mode == "direct" else "Normalize-then-call"
    )
    return wrap(caption, label, "\n".join(body), wide=True)


def table_paired(results: dict) -> str | None:
    entries = results.get("primary_comparisons") or []
    if not entries:
        return None
    body = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Mode & Variant & $\Delta$ (pp) & 95\% CI & $b$ & $c$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for entry in entries:
        body.append(
            "{} & {} & {} & {:+.1f} & [{:+.1f}, {:+.1f}] & {} & {} & {} \\\\".format(
                esc(display_model(entry["model_id"])),
                esc(entry["mode"]),
                esc(entry["variant"]),
                100 * entry["diff"],
                100 * entry["ci_low"],
                100 * entry["ci_high"],
                entry["b_first_correct_second_wrong"],
                entry["c_first_wrong_second_correct"],
                pval(entry["holm_p"]),
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "Paired accuracy difference against English, with category-stratified bootstrap intervals and exact McNemar tests.",
        "tab:paired",
        "\n".join(body),
        "$\\Delta$ is variant minus English in percentage points; $b$ = English correct and variant wrong, $c$ = English wrong and variant correct. Holm correction is within each model/mode over the four variants.",
        wide=True,
    )


def table_normalize(results: dict) -> str | None:
    entries = results.get("normalize_vs_direct") or []
    if not entries:
        return None
    body = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Condition & $n$ & Direct & Normalize & $\Delta$ (pp) & 95\% CI & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for entry in entries:
        holm = entry.get("holm_p")
        holm_text = pval(holm) if holm is not None and not (isinstance(holm, float) and math.isnan(holm)) else "--"
        body.append(
            "{} & {} & {} & {} & {} & {:+.1f} & [{:+.1f}, {:+.1f}] & {} \\\\".format(
                esc(display_model(entry["model_id"])),
                esc(entry["condition"]),
                entry["n"],
                pct(entry["accuracy_first"]),
                pct(entry["accuracy_second"]),
                100 * entry["diff"],
                100 * entry["ci_low"],
                100 * entry["ci_high"],
                holm_text,
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "Normalize-then-call versus direct calling, paired within model and condition.",
        "tab:normalize",
        "\n".join(body),
        "Holm correction covers the twelve non-English model--condition cells; English is reported descriptively.",
        wide=True,
    )


def table_english_control(results: dict) -> str | None:
    entries = [entry for entry in results.get("english_control") or [] if entry.get("vs_direct")]
    if not entries:
        return None
    body = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & $n$ & Direct & Normalized & $\Delta$ (pp) & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for entry in entries:
        stats = entry["vs_direct"]
        body.append(
            "{} & {} & {} & {} & {:+.1f} & {} \\\\".format(
                esc(display_model(entry["model_id"])),
                stats["n"],
                pct(stats["accuracy_first"]),
                pct(stats["accuracy_second"]),
                100 * stats["diff"],
                pval(stats.get("holm_p")),
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "English normalization control: the same fixed English requests called directly and after normalization.",
        "tab:english_control",
        "\n".join(body),
        wide=True,
    )


def table_taxonomy(results: dict) -> str | None:
    counts = (results.get("error_taxonomy") or {}).get("counts") or []
    rows = [row for row in counts if row.get("mode") == "direct"]
    if not rows:
        return None
    by_condition: dict[str, dict[str, int]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], {})
        by_condition[row["condition"]][row["taxonomy"]] = (
            by_condition[row["condition"]].get(row["taxonomy"], 0) + row["count"]
        )
    conditions = [condition for condition in CONDITIONS if condition in by_condition]
    taxonomy = sorted({row["taxonomy"] for row in rows})
    body = [
        r"\begin{tabular}{l" + "c" * len(conditions) + "}",
        r"\toprule",
        "Taxonomy & " + " & ".join(esc(condition) for condition in conditions) + r" \\",
        r"\midrule",
    ]
    for name in taxonomy:
        values = []
        for condition in conditions:
            total = sum(by_condition[condition].values())
            count = by_condition[condition].get(name, 0)
            values.append(pct(count / total) if total else "--")
        body.append("{} & {} \\\\".format(esc(name), " & ".join(values)))
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "Official-checker outcome distribution in direct mode, pooled over models (percent within condition).",
        "tab:taxonomy",
        "\n".join(body),
        wide=True,
    )


def run_label(run_id: str) -> str:
    """Short run name; the condition column already identifies which request set ran."""
    if run_id.endswith("_english_normalize"):
        return display_model(run_id[: -len("_english_normalize")]) + " (control)"
    if run_id.endswith("_normalize"):
        return display_model(run_id[: -len("_normalize")])
    return run_id


def _run_sort_key(run_id: str) -> tuple[str, int]:
    for suffix, rank in (("_english_normalize", 1), ("_normalize", 0)):
        if run_id.endswith(suffix):
            return run_id[: -len(suffix)], rank
    return run_id, 0


def table_corruption(audit: dict | None) -> str | None:
    if not audit or not audit.get("runs"):
        return None
    rows = []
    for run_id in sorted(audit["runs"], key=_run_sort_key):
        block = audit["runs"][run_id]
        by_condition = block.get("by_condition") or {}
        ordered = [condition for condition in CONDITIONS if condition in by_condition]
        for condition in ordered:
            rows.append((run_id, condition, by_condition[condition]))
    if not rows:
        return None
    body = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Run & Condition & Rows & Flagged & Rate \\",
        r"\midrule",
    ]
    for run_id, condition, stats in rows:
        body.append(
            "{} & {} & {} & {} & {} \\\\".format(
                esc(run_label(run_id)), esc(condition), stats.get("rows", "--"), stats.get("flagged", "--"), pct(stats.get("rate"))
            )
        )
    body += [r"\bottomrule", r"\end{tabular}"]
    return wrap(
        "Normalizer-induced argument corruption: rows with at least one of the eleven audit flags.",
        "tab:corruption",
        "\n".join(body),
        wide=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "analysis/main_results.json"))
    parser.add_argument("--freeze", default=str(ROOT / "data/validated/FREEZE.json"))
    parser.add_argument("--audit", default=str(ROOT / "analysis/normalization_audit.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "analysis/tables"))
    parser.add_argument(
        "--layout",
        choices=["paper", "acl"],
        default="paper",
        help="paper: single-column layout of paper/main.tex; acl: two-column *ACL layout for the VarDial submission",
    )
    args = parser.parse_args(argv)

    global LAYOUT
    LAYOUT = args.layout

    results = read_json(Path(args.results))
    if not results:
        raise SystemExit("missing {}; run scripts/20_analyze.py first".format(args.results))
    freeze = read_json(Path(args.freeze))
    audit = read_json(Path(args.audit))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    candidates = [
        ("table1_dataset.tex", table_dataset(freeze, results)),
        ("table2_accuracy_direct.tex", table_accuracy(results, "direct")),
        ("table2b_accuracy_normalize.tex", table_accuracy(results, "normalize")),
        ("table3_paired.tex", table_paired(results)),
        ("table4_normalize.tex", table_normalize(results)),
        ("table5_english_control.tex", table_english_control(results)),
        ("table6_taxonomy.tex", table_taxonomy(results)),
        ("table7_corruption.tex", table_corruption(audit)),
    ]
    for name, content in candidates:
        if not content:
            continue
        (out_dir / name).write_text(content, encoding="utf-8")
        written.append(name)
        print("wrote {}".format(out_dir / name))

    if not written:
        print("!! no tables generated (empty analysis?)")
        return 1

    readme = [
        "# Generated tables",
        "",
        "Produced by `scripts/22_tables.py` from `analysis/main_results.json`,",
        "`data/validated/FREEZE.json` and `analysis/normalization_audit.json`.",
        "Do not edit the `.tex` files by hand; rerun the script instead.",
        "",
        "| file | contents |",
        "|---|---|",
    ]
    descriptions = {
        "table1_dataset.tex": "frozen dataset composition",
        "table2_accuracy_direct.tex": "direct-call accuracy by model and condition",
        "table2b_accuracy_normalize.tex": "normalize-then-call accuracy by model and condition",
        "table3_paired.tex": "paired variant-vs-English tests",
        "table4_normalize.tex": "direct vs normalize, paired",
        "table5_english_control.tex": "English normalization control",
        "table6_taxonomy.tex": "official-checker taxonomy shares",
        "table7_corruption.tex": "normalizer argument-corruption audit",
    }
    for name in written:
        readme.append("| `{}` | {} |".format(name, descriptions.get(name, "")))
    readme.append("")
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print("wrote {} tables".format(len(written)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
